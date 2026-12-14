"""SDK contract tests with explicit fakes: these do not execute an NPU or compiler."""

from __future__ import annotations

from contextlib import nullcontext
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "unified_vLLM" / "hetero-runtime"
MODULE = RUNTIME / "conversion" / "vendor.py"
specification = importlib.util.spec_from_file_location("vendor_under_test", MODULE)
vendor = importlib.util.module_from_spec(specification)
specification.loader.exec_module(vendor)
DEVICE_TARGET = vendor._device_target
COMMIT = "a" * 40
VERSIONS = {"rebel-compiler": "0.10.1", "optimum-rbln": "0.10.1", "torch": "2.9.0", "transformers": "4.57.3"}


def build_spec():
    return {"schema_version": 1, "kind": "llm", "backend": "rbln-optimum",
            "model": "test-org/test-model", "revision": "test-tag", "target": "CA22", "dtype": "float32",
            "shapes": {"batch_size": 1, "max_seq_len": 64}, "passes": [],
            "options": {"tensor_parallel_size": 1}}


class Tensor:
    """Only implements the tensor operations used by the orchestration contract."""

    def __init__(self, values):
        self.values = values
        self.shape = (len(values), len(values[0]))

    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def tolist(self): return self.values
    def numel(self): return sum(len(row) for row in self.values)
    def __getitem__(self, indices): return Tensor([row[indices[1]] for row in self.values[indices[0]]])
    def __sub__(self, other): return Tensor([[a - b for a, b in zip(arow, brow)] for arow, brow in zip(self.values, other.values)])
    def abs(self): return Tensor([[abs(a) for a in row] for row in self.values])
    def max(self): return SimpleNamespace(item=lambda: max(a for row in self.values for a in row))
    def all(self): return SimpleNamespace(item=lambda: all(a for row in self.values for a in row))


class Tokenizer:
    pad_token_id = None
    eos_token_id = 9
    bos_token_id = 1
    eos_token = "<eos>"

    @property
    def pad_token(self): return getattr(self, "_pad_token", None)

    @pad_token.setter
    def pad_token(self, token):
        self._pad_token = token
        self.pad_token_id = self.eos_token_id

    def __call__(self, prompt, **kwargs):
        return {"input_ids": Tensor([[1, 2]]), "attention_mask": Tensor([[1, 1]])}

    def save_pretrained(self, path):
        (Path(path) / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def sdk_fixture(*, tokens=None, scores=None, version="0.10.1", reference_scores=None):
    versions = dict(VERSIONS, **{"optimum-rbln": version, "rebel-compiler": version})
    if version.startswith("0.11"):
        versions["transformers"] = "5.8.1"
    torch = SimpleNamespace(
        float32="fake-float32", inference_mode=nullcontext,
        isfinite=lambda t: Tensor([[math.isfinite(v) for v in row] for row in t.values]),
        equal=lambda a, b: a.values == b.values,
        allclose=lambda a, b, atol, rtol: all(abs(x-y) <= atol + rtol * abs(y)
            for ar, br in zip(a.values, b.values) for x, y in zip(ar, br)))
    tokenizer = Tokenizer()
    reference = SimpleNamespace(sequences=Tensor([[1, 2, 3, 4]]), scores=(Tensor(reference_scores or [[0.2, 0.3]]),))
    actual = SimpleNamespace(sequences=Tensor([[1, 2] + (tokens if tokens is not None else [3, 4])]),
                             scores=(Tensor(scores if scores is not None else [[0.2, 0.3]]),))
    baseline = Mock()
    baseline.generate.return_value = reference
    model = Mock()
    model.generate.return_value = actual

    def save(path):
        (Path(path) / "rbln_config.json").write_text("{}", encoding="utf-8")
        (Path(path) / "compiled_model.rbln").write_bytes(b"FAKE-SDK-TEST-ONLY")

    model.save_pretrained.side_effect = save
    transformers = SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=Mock(return_value=SimpleNamespace(_commit_hash=COMMIT))),
        AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=baseline)),
        GenerationConfig=Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs)))
    optimum = SimpleNamespace(RBLNAutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=model)))
    return (versions, torch, transformers, optimum), baseline, model, tokenizer


class VendorContractTests(unittest.TestCase):
    def setUp(self):
        device_patch = patch.object(vendor, "_device_target", return_value="RBLN-CA22")
        self.device_query = device_patch.start()
        self.addCleanup(device_patch.stop)

    def test_compile_is_aot_only_pins_commit_and_saves_complete_model(self):
        sdk, _, model, _ = sdk_fixture()
        with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
            result = vendor.compile_model(build_spec(), Path(folder))
            provenance = json.loads((Path(folder) / "model" / vendor._SOURCE_FILE).read_text())
            self.assertEqual(provenance["resolved_revision"], COMMIT)
            self.assertEqual(provenance["versions"], VERSIONS)
            kwargs = sdk[3].RBLNAutoModelForCausalLM.from_pretrained.call_args.kwargs
            self.assertIs(kwargs["export"], True)
            self.assertIs(kwargs["rbln_create_runtimes"], False)
            self.assertIs(kwargs["trust_remote_code"], False)
            self.assertEqual(kwargs["rbln_npu"], "RBLN-CA22")
            self.assertEqual(kwargs["rbln_tensor_parallel_size"], 1)
            self.assertEqual(kwargs["revision"], COMMIT)
            self.assertEqual(kwargs["torch_dtype"], "fake-float32")
            self.assertEqual(result["entrypoint"], "model")
            self.assertEqual(result["validation"], {"status": "unverified", "scope": "none"})
            model.generate.assert_not_called()

    def test_newer_documented_api_uses_num_devices_without_upgrading(self):
        sdk, _, _, _ = sdk_fixture(version="0.11.2")
        with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
            vendor.compile_model(build_spec(), Path(folder))
        kwargs = sdk[3].RBLNAutoModelForCausalLM.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs["rbln_num_devices"], 1)
        self.assertNotIn("rbln_tensor_parallel_size", kwargs)
        self.assertIn("dtype", kwargs)

    def test_rejects_unsupported_passes_shape_options_and_local_paths(self):
        changes = [{"passes": ["silu-decompose"]}, {"revision": ""}, {"target": "REBEL100"},
                   {"dtype": "float16"}, {"shapes": {"batch_size": 2, "max_seq_len": 64}},
                   {"options": {"trust_remote_code": True}}, {"options": {"tensor_parallel_size": 2}},
                   {"options": {"kvcache_partition_len": 16}}, {"model": "C:/models/test"}]
        for change in changes:
            with self.subTest(change=change), patch.object(vendor, "_capabilities") as capabilities:
                spec = dict(build_spec(), **change)
                with self.assertRaises(ValueError): vendor.compile_model(spec, Path("unused"))
                capabilities.assert_not_called()

    def test_unknown_revision_resolution_fails_before_compilation(self):
        sdk, _, _, _ = sdk_fixture()
        sdk[2].AutoConfig.from_pretrained.return_value = SimpleNamespace(_commit_hash=None)
        with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, "immutable"):
                vendor.compile_model(build_spec(), Path(folder))
        sdk[3].RBLNAutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_incomplete_output_cannot_be_registered_as_compiled(self):
        sdk, _, model, _ = sdk_fixture()
        model.save_pretrained.side_effect = None
        with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
            with self.assertRaisesRegex(RuntimeError, "rbln_config"):
                vendor.compile_model(build_spec(), Path(folder))

    def test_success_requires_device_execution_scores_and_generated_tokens(self):
        sdk, baseline, model, tokenizer = sdk_fixture()
        with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
            vendor.compile_model(build_spec(), Path(folder))
            result = vendor.validate_model(build_spec(), Path(folder), {"prompts": ["Hello"], "device": 3})
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["scope"], "device-generation")
        self.assertEqual(result["versions"], VERSIONS)
        self.assertEqual(result["cases"][0]["max_abs_error"], 0.0)
        baseline.generate.assert_called_once()
        model.generate.assert_called_once()
        for model_call in (baseline.generate.call_args, model.generate.call_args):
            self.assertIs(model_call.kwargs["do_sample"], False)
            self.assertEqual(model_call.kwargs["num_beams"], 1)
        self.assertEqual(tokenizer.pad_token_id, tokenizer.eos_token_id)
        self.assertEqual(sdk[2].AutoModelForCausalLM.from_pretrained.call_args.kwargs["revision"], COMMIT)
        reload_kwargs = sdk[3].RBLNAutoModelForCausalLM.from_pretrained.call_args.kwargs
        self.assertEqual(reload_kwargs["rbln_device"], 3)
        self.assertIs(reload_kwargs["rbln_create_runtimes"], True)
        self.assertIs(reload_kwargs["export"], False)

    def test_tokens_scores_nonfinite_and_empty_output_each_fail(self):
        cases = [{"tokens": [3, 5]}, {"scores": [[100.0, 0.3]]},
                 {"scores": [[float("nan"), 0.3]]}, {"tokens": []}]
        for case in cases:
            with self.subTest(case=case):
                sdk, _, _, _ = sdk_fixture(**case)
                with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
                    vendor.compile_model(build_spec(), Path(folder))
                    result = vendor.validate_model(build_spec(), Path(folder), {"prompts": ["Hello"]})
                    self.assertEqual(result["status"], "failed")
                    json.dumps(result, allow_nan=False)

    def test_version_drift_prevents_device_validation(self):
        sdk, baseline, model, _ = sdk_fixture()
        with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
            vendor.compile_model(build_spec(), Path(folder))
            sdk[0]["torch"] = "2.9.1"
            with self.assertRaisesRegex(RuntimeError, "differs.*torch"):
                vendor.validate_model(build_spec(), Path(folder), {})
        baseline.generate.assert_not_called()
        model.generate.assert_not_called()

    def test_missing_scores_never_claims_validation(self):
        sdk, _, model, _ = sdk_fixture()
        model.generate.return_value = SimpleNamespace(sequences=Tensor([[1, 2, 3]]))
        with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
            vendor.compile_model(build_spec(), Path(folder))
            with self.assertRaisesRegex(RuntimeError, "output_scores"):
                vendor.validate_model(build_spec(), Path(folder), {"prompts": ["Hello"]})

    def test_context_overflow_and_invalid_tolerance_are_rejected(self):
        sdk, _, model, _ = sdk_fixture()
        with tempfile.TemporaryDirectory() as folder, patch.object(vendor, "_capabilities", return_value=sdk):
            vendor.compile_model(build_spec(), Path(folder))
            for request in ({"atol": float("inf")}, {"rtol": -1}, {"device": -1}, {"prompts": []},
                            {"max_new_tokens": 100}):
                with self.subTest(request=request), self.assertRaises(ValueError):
                    vendor.validate_model(build_spec(), Path(folder), request)
        model.generate.assert_not_called()

    def test_sdk_missing_or_mismatched_versions_fail_without_imports(self):
        for versions in ({}, dict(VERSIONS, **{"rebel-compiler": "0.11.0"}),
                         dict(VERSIONS, **{"optimum-rbln": "0.9.1"})):
            with self.subTest(versions=versions), patch.object(vendor, "installed_versions", return_value=versions), \
                    patch.object(vendor.importlib, "import_module") as imports:
                with self.assertRaises(RuntimeError): vendor._capabilities()
                imports.assert_not_called()

    def test_device_discovery_requires_available_ca22(self):
        for available, target in ((False, "RBLN-CA22"), (True, "RBLN-CA12")):
            rebel = SimpleNamespace(npu_is_available=Mock(return_value=available), get_npu_name=Mock(return_value=target))
            with self.subTest(available=available, target=target), patch.object(vendor.importlib, "import_module", return_value=rebel):
                with self.assertRaises(RuntimeError): DEVICE_TARGET(2)
        rebel = SimpleNamespace(npu_is_available=Mock(return_value=True), get_npu_name=Mock(return_value="RBLN-CA22"))
        with patch.object(vendor.importlib, "import_module", return_value=rebel):
            self.assertEqual(DEVICE_TARGET(2), "RBLN-CA22")
        rebel.get_npu_name.assert_called_once_with(2)

    def test_worker_writes_failure_protocol_and_nonzero_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            request, response = Path(folder) / "request.json", Path(folder) / "response.json"
            request.write_text(json.dumps({"spec": {"backend": "not-a-backend"}}), encoding="utf-8")
            process = subprocess.run([sys.executable, "-s", str(MODULE.with_name("worker.py")), "compile", str(request), str(response)],
                                     capture_output=True, text=True, timeout=15)
            self.assertNotEqual(process.returncode, 0)
            payload = json.loads(response.read_text(encoding="utf-8"))
            self.assertIs(payload["ok"], False)
            self.assertIn("Unsupported conversion backend", payload["error"])
            self.assertIn("Traceback", process.stderr)


if __name__ == "__main__":
    unittest.main()
