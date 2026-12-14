"""Registered graph passes over a real HF architecture (Qwen3), checked on the CPU."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from hetero_runtime.conversion.passes import PASSES, apply_passes
from hetero_runtime.conversion.spec import ConversionError, validate_spec

HAVE_HF = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None

SPEC = {"schema_version": 1, "kind": "model-graph", "backend": "torch-hf", "model": "builtin:qwen3-tiny",
        "revision": "1", "target": "cpu", "dtype": "float32", "shapes": {"max_seq_len": 128},
        "passes": ["fuse-gate-up", "decompose-silu"], "options": {"max_new_tokens": 4, "prompt_lengths": [5, 9]}}


class SpecTests(unittest.TestCase):
    def test_registered_passes_are_accepted(self):
        self.assertEqual(validate_spec(SPEC)["passes"], ["fuse-gate-up", "decompose-silu"])
        self.assertIn("fuse-gate-up", PASSES)

    def test_unknown_or_duplicate_pass_is_rejected(self):
        for passes in (["no-such-pass"], ["decompose-silu", "decompose-silu"], []):
            with self.assertRaises(ConversionError):
                validate_spec({**SPEC, "passes": passes})

    def test_hub_model_needs_a_commit(self):
        with self.assertRaises(ConversionError):
            validate_spec({**SPEC, "model": "Qwen/Qwen3-0.6B", "revision": "main"})
        validate_spec({**SPEC, "model": "Qwen/Qwen3-0.6B", "revision": "a" * 40})

    def test_whole_llm_adapter_still_rejects_passes(self):
        with self.assertRaises(ConversionError):
            validate_spec({**SPEC, "kind": "llm", "backend": "rbln-optimum", "target": "CA22",
                           "shapes": {"batch_size": 1, "max_seq_len": 128}})

    def test_local_checkpoint_cannot_claim_a_hub_revision(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ConversionError):
            validate_spec({**SPEC, "model": directory, "revision": "a" * 40})


@unittest.skipUnless(HAVE_HF, "torch and transformers are required")
class PassTests(unittest.TestCase):
    def setUp(self):
        import torch
        from hetero_runtime.conversion import hf_graph
        self.torch, self.hf_graph = torch, hf_graph
        import transformers
        spec = validate_spec(SPEC)
        self.model, _ = hf_graph._load(spec, torch, transformers)

    def test_each_pass_rewrites_every_mlp_and_keeps_the_function(self):
        torch = self.torch
        mlp = self.model.model.layers[0].mlp
        x = torch.randn(2, 7, mlp.gate_proj.in_features)
        for passes in (["decompose-silu"], ["fuse-gate-up"], ["fuse-gate-up", "decompose-silu"]):
            traced = torch.fx.symbolic_trace(copy.deepcopy(mlp))
            counts = apply_passes(traced, passes, torch)
            self.assertTrue(all(value == 1 for value in counts.values()), counts)
            torch.testing.assert_close(traced(x), mlp(x), atol=1e-5, rtol=1e-5)
        fused = torch.fx.symbolic_trace(copy.deepcopy(mlp))
        apply_passes(fused, ["fuse-gate-up"], torch)
        self.assertTrue(hasattr(fused, "gate_up_proj"))
        self.assertFalse(hasattr(fused, "gate_proj"))

    def test_whole_model_run_writes_a_passed_report(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.hf_graph.run_hf_graph(validate_spec(SPEC), Path(directory))
            self.assertEqual(result["validation"]["status"], "passed")
            self.assertEqual(result["details"]["pass_counts"], {"fuse-gate-up": 2, "decompose-silu": 2})
            self.assertIn("gate_up_proj", (Path(directory) / "graph_after.txt").read_text())
            self.assertTrue(json.loads((Path(directory) / "pass_report.json").read_text())["whole_model"])

    def test_comparison_detects_a_wrong_rewrite(self):
        torch = self.torch
        broken = copy.deepcopy(self.model)
        with torch.no_grad():
            broken.model.layers[0].mlp.up_proj.weight.mul_(1.5)
        prompts = self.hf_graph._prompts(torch, broken.config.vocab_size, [9], 1)
        cases = self.hf_graph._compare(torch, self.model, broken, prompts,
                                       {"atol": 1e-4, "rtol": 1e-4, "max_new_tokens": 4})
        self.assertFalse(cases[0]["passed"])

    def test_bfloat16_with_both_passes_preserves_original_tolerances_on_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.hf_graph.run_hf_graph({**SPEC, "dtype": "bfloat16"}, directory)
            self.assertTrue(all(case["passed"] for case in result["validation"]["serialized_roundtrip"]))
            self.assertEqual(result["validation"]["atol"], 1e-4)


if __name__ == "__main__":
    unittest.main()
