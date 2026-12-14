"""Each registered pass keeps the function of a gated MLP and refuses graphs it cannot rewrite safely."""

import copy
import importlib.util
import unittest

from hetero_runtime.conversion import passes as passes_module
from hetero_runtime.conversion.passes import PASSES, apply_passes, describe, register

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch


class RegistrationTests(unittest.TestCase):
    def test_every_pass_has_a_name_and_a_description(self):
        self.assertEqual(set(PASSES), {"decompose-silu", "fuse-gate-up"})
        self.assertTrue(all(describe().values()))

    def test_a_name_cannot_be_registered_twice(self):
        before = dict(PASSES)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            register("decompose-silu", description="again")(lambda graph, torch: 0)
        self.assertEqual(passes_module.PASSES, before)

    def test_an_unknown_pass_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unknown pass"):
            apply_passes(None, ["no-such-pass"], None)


def gated_mlp(bias=False, dtype=None):
    class GatedMLP(torch.nn.Module):
        """The layer names Hugging Face uses in Llama, Qwen2 and Qwen3."""

        def __init__(self):
            super().__init__()
            self.gate_proj = torch.nn.Linear(8, 24, bias=bias)
            self.up_proj = torch.nn.Linear(8, 24, bias=bias)
            self.down_proj = torch.nn.Linear(24, 8, bias=bias)
            self.act_fn = torch.nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    torch.manual_seed(2026)
    return GatedMLP().to(dtype or torch.float32).eval()


@unittest.skipUnless(HAS_TORCH, "CPU torch is not installed")
class RewriteTests(unittest.TestCase):
    def rewrite(self, mlp, names):
        traced = torch.fx.symbolic_trace(copy.deepcopy(mlp))
        return traced, apply_passes(traced, names, torch)

    def test_rewrites_keep_the_function(self):
        for bias in (False, True):
            mlp = gated_mlp(bias)
            x = torch.randn(2, 5, 8)
            for names in (["decompose-silu"], ["fuse-gate-up"], ["fuse-gate-up", "decompose-silu"]):
                with self.subTest(bias=bias, passes=names):
                    traced, counts = self.rewrite(mlp, names)
                    self.assertEqual(counts, dict.fromkeys(names, 1))
                    torch.testing.assert_close(traced(x), mlp(x), atol=1e-5, rtol=1e-5)

    def test_bfloat16_keeps_the_float32_intermediate_of_the_cpu_kernel(self):
        mlp = gated_mlp(dtype=torch.bfloat16)
        x = torch.randn(4, 8).to(torch.bfloat16)
        traced, _ = self.rewrite(mlp, ["decompose-silu"])
        # Rounding sigmoid to bfloat16 before the multiplication would change the function.
        methods = [node.target for node in traced.graph.nodes if node.op == "call_method"]
        self.assertEqual(methods, ["float", "type_as"])
        self.assertEqual(traced(x).dtype, torch.bfloat16)
        torch.testing.assert_close(traced(x), mlp(x), atol=1e-2, rtol=1e-2)

    def test_fusion_replaces_both_projections_with_one(self):
        mlp = gated_mlp(bias=True)
        traced, _ = self.rewrite(mlp, ["fuse-gate-up"])
        self.assertEqual({name for name, _ in traced.named_children()}, {"gate_up_proj", "down_proj", "act_fn"})
        self.assertTrue(torch.equal(traced.gate_up_proj.weight, torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight])))
        self.assertTrue(torch.equal(traced.gate_up_proj.bias, torch.cat([mlp.gate_proj.bias, mlp.up_proj.bias])))

    def test_shared_projection_and_inplace_activation_are_rejected(self):
        class Reused(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = torch.nn.Linear(2, 2)
                self.up_proj = torch.nn.Linear(2, 2)

            def forward(self, x):
                return self.gate_proj(x) * self.up_proj(x) + self.gate_proj(x)

        with self.assertRaisesRegex(ValueError, "one call"):
            apply_passes(torch.fx.symbolic_trace(Reused()), ["fuse-gate-up"], torch)
        traced = torch.fx.symbolic_trace(torch.nn.Sequential(torch.nn.SiLU(inplace=True)))
        with self.assertRaisesRegex(ValueError, "in-place"):
            apply_passes(traced, ["decompose-silu"], torch)


if __name__ == "__main__":
    unittest.main()
