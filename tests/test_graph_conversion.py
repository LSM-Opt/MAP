"""Tests of real FX rewriting and serialized numerical evidence, with no vLLM."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
GRAPH_PATH = ROOT / "unified_vLLM" / "hetero-runtime" / "conversion" / "graph.py"
SPEC = importlib.util.spec_from_file_location("testable_conversion_graph", GRAPH_PATH)
graph = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(graph)
HAS_TORCH = importlib.util.find_spec("torch") is not None


def spec(**updates):
    value = {"schema_version": 1, "kind": "subgraph", "backend": "torch-silu",
             "model": "builtin:silu-and-mul", "revision": "1", "target": "cpu",
             "dtype": "float32", "shapes": {"input": [2, 4, 16]},
             "passes": ["decompose-silu-mul"],
             "options": {"validation_samples": 3, "warmup": 0, "iterations": 2}}
    value.update(updates)
    return value


class SpecTests(unittest.TestCase):
    def test_invalid_shapes_and_types_rejected_before_sdk_import(self):
        for shape in ([2, 0, 16], [2, 3], [], [True, 16], [2, -2, 16], [2, 3.0, 16],
                      [16_777_216, 2], [1, 1, 1, 1, 1, 1, 2]):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                graph._validate_spec(spec(shapes={"input": shape}))

    def test_invalid_options_and_passes_rejected(self):
        for key, value in (("iterations", True), ("iterations", 0), ("warmup", -1),
                           ("validation_samples", 1), ("seed", -1), ("atol", float("nan")),
                           ("rtol", float("inf")), ("atol", -0.1), ("rtol", True),
                           ("unknown", 1), ("validate_device", 1), ("device", 0)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                graph._validate_spec(spec(options={key: value}))
        for passes in (["unknown"], ["decompose-silu-mul"] * 2, "decompose-silu-mul"):
            with self.subTest(passes=passes), self.assertRaises(ValueError):
                graph._validate_spec(spec(passes=passes))

    def test_wrong_identity_and_target_rejected(self):
        for update in ({"schema_version": True}, {"kind": "whole_model"}, {"target": "CA22"},
                       {"model": "Qwen/Qwen3-0.6B"}, {"revision": "main"},
                       {"backend": "untrusted"}, {"dtype": "int8"}, {"dtype": []},
                       {"shapes": {"x": [2, 4]}}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                graph._validate_spec(spec(**update))

    def test_import_does_not_import_torch_or_rebel(self):
        code = ("import runpy,sys;runpy.run_path(sys.argv[1]);"
                "assert 'torch' not in sys.modules;assert 'rebel' not in sys.modules")
        subprocess.run([sys.executable, "-c", code, str(GRAPH_PATH)], check=True,
                       capture_output=True, text=True)


@unittest.skipUnless(HAS_TORCH, "CPU torch is not installed")
class GraphTests(unittest.TestCase):
    def run_conversion(self, value):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        out = Path(directory.name)
        return graph.run_graph(value, out), out

    def test_real_rewrite_and_portable_roundtrip(self):
        result, out = self.run_conversion(spec())
        before = (out / "graph_before.txt").read_text()
        after = (out / "graph_after.txt").read_text()
        self.assertIn("torch.nn.functional.silu", before)
        self.assertNotIn("torch.nn.functional.silu", after)
        self.assertIn("torch.sigmoid", after)
        self.assertEqual(result["details"]["pass_counts"]["decompose-silu-mul"], 1)
        self.assertEqual(result["validation"]["status"], "passed")
        self.assertEqual(result["validation"]["scope"], "cpu-numerical")
        self.assertEqual(result["validation"]["sample_count"], 6)
        self.assertEqual(result["validation"]["checks"]["serialized_roundtrip"]["status"], "passed")
        self.assertTrue((out / result["entrypoint"]).is_file())
        self.assertEqual(result["details"]["metrics"]["scope"], "cpu-python-module-wall-time")
        self.assertFalse(result["details"]["whole_model"])
        self.assertEqual(json.loads((out / "graph_result.json").read_text()), result)

    def test_baseline_has_no_transform(self):
        result, out = self.run_conversion(spec(passes=[]))
        self.assertEqual((out / "graph_before.txt").read_text(),
                         (out / "graph_after.txt").read_text())
        self.assertEqual(result["details"]["pass_counts"]["decompose-silu-mul"], 0)

    def test_low_precision_roundtrips(self):
        for dtype in ("float16", "bfloat16"):
            with self.subTest(dtype=dtype):
                result, _ = self.run_conversion(spec(dtype=dtype))
                self.assertEqual(result["validation"]["status"], "passed")

    def test_nan_and_wrong_results_are_rejected(self):
        import torch
        reference, _ = graph._capture(torch)
        shape, dtype, _, options = graph._validate_spec(spec())
        for candidate in (lambda x: reference(x) * float("nan"), lambda x: reference(x) + 1):
            result = graph._validate_candidate(torch, reference, candidate, shape,
                                               getattr(torch, dtype), options)
            self.assertEqual(result["status"], "failed")
            self.assertTrue(any(not case["passed"] for case in result["cases"]))
            json.dumps(result, allow_nan=False)

    def test_diagnostic_counts_use_each_reference_element(self):
        import torch
        reference = torch.tensor([0, 10, -10, 1000], dtype=torch.float64)
        error = torch.tensor([0.0005, 0.02, -0.02, 0.5], dtype=torch.float64)
        options = {"seed": 2026, "validation_samples": 2, "atol": 1e-3, "rtol": 1e-3}
        check = graph._validate_candidate(torch, lambda x: reference, lambda x: reference + error,
                                          [4], torch.float64, options)
        self.assertEqual(check["status"], "failed")
        for case in check["cases"]:
            self.assertEqual((case["violating_elements"], case["elements"]), (2, 4))
            self.assertEqual(case["max_abs_reference"], 1000.0)
            self.assertEqual(case["max_abs_error"], 0.5)
            self.assertAlmostEqual(case["relative_l2_error"], float(error.norm() / reference.norm()))

    def test_failed_rewrite_does_not_produce_success(self):
        with mock.patch.object(graph, "_decompose_silu", return_value=0):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                self.run_conversion(spec())

    def mock_rebel(self):
        sdk = types.ModuleType("rebel")
        sdk.__version__ = "test-only"
        capture = {}

        def compile_from_torch(module, input_info, **kwargs):
            capture.update(module=module, input_info=input_info, **kwargs)
            compiled = types.SimpleNamespace()
            compiled.save = lambda path: Path(path).write_bytes(b"MOCK-NOT-A-DEVICE-ARTIFACT")
            return compiled

        sdk.compile_from_torch = mock.Mock(side_effect=compile_from_torch)
        sdk.npu_is_available = mock.Mock(return_value=True)
        sdk.get_npu_name = mock.Mock(return_value="RBLN-CA22")
        sdk.Runtime = mock.Mock(side_effect=lambda *args, **kwargs:
                                types.SimpleNamespace(run=lambda x: capture["module"](x)))
        return sdk, capture

    def test_rbln_compiles_transformed_partial_graph_without_claiming_device_validation(self):
        sdk, capture = self.mock_rebel()
        with mock.patch.dict(sys.modules, {"rebel": sdk}):
            result, out = self.run_conversion(spec(backend="rbln-silu", target="CA22"))
        self.assertEqual(capture["npu"], "RBLN-CA22")
        self.assertEqual(capture["tensor_parallel_size"], 1)
        self.assertNotIn("torch.nn.functional.silu", str(capture["module"].graph))
        self.assertEqual(result["entrypoint"], "subgraph.rbln")
        self.assertEqual(result["kind"], "subgraph")
        self.assertEqual(result["validation"]["scope"], "cpu-numerical")
        self.assertFalse(result["details"]["npu_execution_verified"])
        sdk.Runtime.assert_not_called()

    def test_explicit_device_check_uses_runtime_and_stays_subgraph(self):
        sdk, _ = self.mock_rebel()
        options = spec()["options"] | {"validate_device": True, "device": 2}
        with mock.patch.dict(sys.modules, {"rebel": sdk}):
            result, _ = self.run_conversion(spec(backend="rbln-silu", target="CA22", options=options))
        self.assertEqual(result["validation"]["scope"], "npu-subgraph-numerical")
        self.assertTrue(result["details"]["npu_execution_verified"])
        self.assertFalse(result["details"]["whole_model"])
        self.assertEqual(sdk.Runtime.call_args.kwargs, {"device": 2, "tensor_type": "pt"})

    def test_wrong_device_is_rejected(self):
        sdk, _ = self.mock_rebel()
        sdk.get_npu_name.return_value = "RBLN-CA25"
        with mock.patch.dict(sys.modules, {"rebel": sdk}):
            with self.assertRaisesRegex(ValueError, "requires RBLN-CA22"):
                self.run_conversion(spec(backend="rbln-silu", target="CA22",
                                         options=spec()["options"] | {"validate_device": True}))
        sdk.Runtime.assert_not_called()


if __name__ == "__main__":
    unittest.main()
