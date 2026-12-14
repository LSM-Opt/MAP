"""Registered graph passes over a real HF architecture (Qwen3), checked on the CPU."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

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

    def test_mlp_handoff_checks_both_programs_on_selected_device(self):
        from hetero_runtime.conversion.ca22_mlp import compile_pair, make_spec
        from hetero_runtime.conversion.registry import Registry
        import types

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source_spec = validate_spec(SPEC)
            result = self.hf_graph.run_hf_graph(source_spec, root / "cpu")
            store = Registry(root / "registry")
            manifest = store.publish(root / "cpu", source_spec, result)
            derived = make_spec(store.root, manifest["artifact_id"], 1)
            self.assertEqual(derived["shapes"]["input"], [1, 8, 64])
            programs = {}
            offsets = {"original": 0.0, "transformed": 0.0}
            def compile_script(module, npu):
                self.assertEqual(npu, "RBLN-CA22")
                def save(path):
                    programs[path] = module
                    Path(path).write_bytes(b"mock")
                return types.SimpleNamespace(save=save)
            def runtime(path, device, tensor_type):
                self.assertEqual((device, tensor_type), (1, "pt"))
                return types.SimpleNamespace(run=lambda x: (programs[path](x) + offsets[Path(path).stem],))
            sdk = types.SimpleNamespace(npu_is_available=lambda device_id: device_id == 1,
                                        get_npu_name=lambda device: "RBLN-CA22",
                                        compile_from_torchscript=compile_script, Runtime=runtime)
            with patch.dict("sys.modules", rebel=sdk):
                with self.assertRaisesRegex(ValueError, "differs from"):
                    compile_pair({**derived, "shapes": {"input": [1, 8, 65]}}, root / "wrong", store.root)
                compiled = compile_pair(derived, root / "npu", store.root)
            self.assertEqual(compiled["entrypoint"], "transformed.rbln")
            self.assertEqual(compiled["validation"]["device"], 1)
            self.assertEqual(set(compiled["validation"]["checks"]),
                             {"original_npu", "transformed_npu", "transformed_cpu", "rewrite_on_npu"})
            self.assertTrue(all(check["status"] == "passed" for check in compiled["validation"]["checks"].values()))
            self.assertEqual(compiled["details"]["metrics"]["iterations"], 40)
            self.assertEqual(len(programs), 2)
            self.assertFalse(compiled["details"]["compiler_placement"]["transformed"]["available"])

            for transformed_offset, rewrite_status in ((1.0, "passed"), (2.0, "failed")):
                with self.subTest(transformed_offset=transformed_offset):
                    offsets.update(original=1.0, transformed=transformed_offset)
                    out = root / f"offset-{int(transformed_offset)}"
                    with patch.dict("sys.modules", rebel=sdk), \
                         patch("hetero_runtime.conversion.ca22_mlp._timings") as timings:
                        failed = compile_pair(derived, out, store.root)
                    timings.assert_not_called()
                    self.assertEqual(json.loads((out / "mlp_result.json").read_text()), failed)
                    self.assertEqual(failed["validation"]["status"], "failed")
                    self.assertIsNone(failed["details"]["metrics"])
                    checks = failed["validation"]["checks"]
                    self.assertEqual({key: check["status"] for key, check in checks.items()},
                                     {"transformed_cpu": "passed", "original_npu": "failed",
                                      "transformed_npu": "failed", "rewrite_on_npu": rewrite_status})
                    cpu_zeros = next(case for case in checks["original_npu"]["cases"] if case["case"] == "zeros")
                    self.assertEqual(cpu_zeros["max_abs_reference"], 0.0)
                    self.assertIsNone(cpu_zeros["relative_l2_error"])
                    zeros = next(case for case in checks["rewrite_on_npu"]["cases"] if case["case"] == "zeros")
                    self.assertEqual(zeros["max_abs_reference"], 1.0)
                    self.assertEqual(zeros["max_abs_error"], transformed_offset - 1.0)
                    self.assertEqual(zeros["relative_l2_error"], transformed_offset - 1.0)
                    self.assertEqual(zeros["violating_elements"], 0 if rewrite_status == "passed" else zeros["elements"])

    def test_mobilint_mlp_compiles_archived_torchscript_without_marking_device_validated(self):
        from hetero_runtime.conversion.mobilint_mlp import make_spec, compile_probe
        from hetero_runtime.conversion.registry import Registry
        import types

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = validate_spec(SPEC)
            result = self.hf_graph.run_hf_graph(source, root / "cpu")
            registry = Registry(root / "registry")
            manifest = registry.publish(root / "cpu", source, result)
            spec = make_spec(registry.root, manifest["artifact_id"])
            def compile_mock(**kwargs):
                self.assertEqual(Path(kwargs["model"]).name, "transformed.pt")
                self.assertEqual((kwargs["target_device"], kwargs["backend"]), ("aries-rb", "torchscript"))
                self.assertTrue(kwargs["use_random_calib"])
                self.assertFalse(kwargs["cpu_offload"])
                example, = kwargs["feed_dict"].values()
                self.assertEqual(list(example.shape), [1, 8, 64])
                Path(kwargs["save_path"]).write_bytes(b"mock-mxq")
            qb = types.SimpleNamespace(__version__="1.3.0", mxq_compile=compile_mock)
            with patch.dict("sys.modules", qbcompiler=qb):
                with self.assertRaisesRegex(ValueError, "1.4.x"):
                    compile_probe(spec, root / "mxq", registry.root)
                qb.__version__ = "1.4.0"
                result = compile_probe(spec, root / "mxq", registry.root)
            self.assertEqual(result["entrypoint"], "transformed.mxq")
            self.assertEqual(result["validation"], {"status": "unverified", "scope": "none"})


if __name__ == "__main__":
    unittest.main()
