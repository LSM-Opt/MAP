"""Worker protocol and validation-state transitions without accelerator SDKs."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch

from hetero_runtime.conversion import service
from hetero_runtime.conversion.registry import Registry
from hetero_runtime.conversion.spec import ConversionError


SDK = {"optimum-rbln": "0.10.1", "rebel-compiler": "0.10.1",
       "torch": "2.8.0", "transformers": "4.57.1"}


class ConversionServiceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.job = self.root / "job"
        self.store = Registry(self.root / "registry")
        self.spec = {
            "schema_version": 1, "kind": "llm", "backend": "rbln-optimum",
            "model": "Qwen/Qwen3-0.6B", "revision": "test-commit", "target": "CA22",
            "dtype": "float32", "shapes": {"batch_size": 1, "max_seq_len": 128},
            "passes": [], "options": {},
        }

    def passed_artifact(self):
        stage = self.root / "stage"
        (stage / "model").mkdir(parents=True)
        (stage / "model" / "rbln_config.json").write_text(
            '{"batch_size":1,"max_seq_len":128}', encoding="utf-8")
        (stage / "model" / "weights.rbln").write_bytes(b"inert program")
        manifest = self.store.publish(stage, self.spec, {
            "entrypoint": "model", "versions": SDK, "details": {},
            "validation": {"status": "unverified", "scope": "none"},
        })
        artifact_id = manifest["artifact_id"]
        self.store.record_validation(artifact_id, {
            "status": "passed", "scope": "device-generation", "versions": SDK,
        })
        return artifact_id

    def worker(self, response, *, code=0):
        process = Mock()
        process.wait.return_value = code

        def launch(command, **kwargs):
            if response is not None:
                Path(command[-1]).write_text(json.dumps(response), encoding="utf-8")
            return process

        return patch.object(service.subprocess, "Popen", side_effect=launch), process

    def run_worker(self):
        return service.run_worker("compile", {"spec": self.spec}, python="vendor-python",
                                  directory=self.job, timeout=3)

    def test_successful_protocol_uses_selected_python_and_isolated_environment(self):
        launch, _ = self.worker({"ok": True, "result": {"entrypoint": "model"}})
        with patch.dict(os.environ, {"PYTHONPATH": "control-only"}), launch as popen:
            self.assertEqual(self.run_worker(), {"entrypoint": "model"})
        args, kwargs = popen.call_args
        self.assertEqual(args[0][:2], ["vendor-python", "-s"])
        self.assertEqual(args[0][-3], "compile")
        self.assertNotIn("PYTHONPATH", kwargs["env"])
        self.assertEqual(kwargs["env"]["PYTHONNOUSERSITE"], "1")
        self.assertEqual(json.loads((self.job / "request.json").read_text())["spec"], self.spec)

    def test_nonzero_exit_or_failed_response_is_rejected(self):
        for response, code in (({"ok": True, "result": {}}, 2),
                               ({"ok": False, "error": "compiler failed"}, 0),
                               ({"ok": 1, "result": {}}, 0),
                               ({"ok": True, "result": []}, 0)):
            with self.subTest(response=response, code=code):
                launch, _ = self.worker(response, code=code)
                with launch, self.assertRaises(ConversionError):
                    self.run_worker()

    def test_non_object_worker_response_is_a_conversion_error(self):
        for response in ([], "unexpected", 17):
            with self.subTest(response=response):
                launch, _ = self.worker(response)
                with launch, self.assertRaises(ConversionError):
                    self.run_worker()

    def test_missing_response_is_rejected(self):
        launch, _ = self.worker(None)
        with launch, self.assertRaises(ConversionError):
            self.run_worker()

    def test_timeout_terminates_and_reaps_worker(self):
        process = Mock(pid=4242)
        process.wait.side_effect = [subprocess.TimeoutExpired("worker", 3), 0]
        with patch.object(service.subprocess, "Popen", return_value=process), \
                patch.object(service.os, "killpg", create=True) as kill_group, \
                self.assertRaises(ConversionError):
            self.run_worker()
        if os.name == "nt":
            process.kill.assert_called_once_with()
        else:
            kill_group.assert_called_once()
        self.assertEqual(process.wait.call_count, 2)

    def test_compile_worker_failure_publishes_nothing_and_cleans_payload(self):
        with patch.object(service, "run_worker", side_effect=ConversionError("compile failure")):
            with self.assertRaises(ConversionError):
                service.compile_model(self.spec, registry=self.store.root)
        self.assertEqual(self.store.list(), [])
        self.assertEqual(list(self.store.root.glob("jobs/*/build-*")), [])

    def test_a_failed_numerical_check_keeps_its_report_but_not_the_payload(self):
        def failing_worker(operation, request, *, python, directory, timeout):
            Path(request["output_dir"], "validation.json").write_text('{"status": "failed"}', encoding="utf-8")
            Path(request["output_dir"], "model.pt2").write_bytes(b"rejected program")
            raise ConversionError("validation failed; see validation.json")

        with patch.object(service, "run_worker", side_effect=failing_worker), self.assertRaises(ConversionError):
            service.compile_model(self.spec, registry=self.store.root)
        self.assertEqual(self.store.list(), [])
        job, = (self.store.root / "jobs").iterdir()
        self.assertEqual([path.name for path in job.iterdir()], ["validation.json"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch is not installed")
    def test_a_real_worker_process_converts_and_publishes_a_subgraph(self):
        spec = {"schema_version": 1, "kind": "subgraph", "backend": "torch-silu", "model": "builtin:silu-and-mul",
                "revision": "1", "target": "cpu", "dtype": "float32", "shapes": {"input": [1, 4, 16]},
                "passes": ["decompose-silu-mul"], "options": {"validation_samples": 2, "warmup": 0, "iterations": 1}}
        manifest = service.compile_model(spec, registry=self.store.root, timeout=120)
        self.assertEqual(manifest["validation"]["status"], "passed")
        self.assertEqual(manifest["validation"]["scope"], "cpu-numerical")
        self.assertEqual(self.store.load(manifest["artifact_id"])["files"], manifest["files"])
        self.assertTrue((Path(manifest["job_dir"]) / "worker.log").is_file())

    def test_worker_exception_invalidates_previous_passed_validation(self):
        artifact_id = self.passed_artifact()
        with patch.object(service, "run_worker", side_effect=ConversionError("validation failure")):
            with self.assertRaises(ConversionError):
                service.validate_artifact(artifact_id, registry=self.store.root)
        self.assertEqual(self.store.load(artifact_id)["validation"]["status"], "failed")

    def test_invalid_timeout_leaves_existing_validation_unchanged(self):
        artifact_id = self.passed_artifact()
        before = self.store.load(artifact_id)["validation"]
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.subTest(timeout=timeout), patch.object(service.subprocess, "Popen") as popen:
                with self.assertRaises(ConversionError):
                    service.validate_artifact(artifact_id, registry=self.store.root, timeout=timeout)
                popen.assert_not_called()
                self.assertEqual(self.store.load(artifact_id)["validation"], before)

    def test_compilation_validation_sdk_mismatch_records_failed(self):
        artifact_id = self.passed_artifact()
        report = {"status": "passed", "scope": "device-generation",
                  "versions": {**SDK, "rebel-compiler": "0.10.2"}}
        with patch.object(service, "run_worker", return_value=report):
            result = service.validate_artifact(artifact_id, registry=self.store.root)
        self.assertEqual(result["validation"]["status"], "failed")
        self.assertIn("rebel-compiler", result["validation"]["reason"])

    def test_failed_numerical_validation_stays_failed(self):
        artifact_id = self.passed_artifact()
        report = {"status": "failed", "scope": "device-generation", "versions": SDK,
                  "reason": "output mismatch"}
        with patch.object(service, "run_worker", return_value=report):
            result = service.validate_artifact(artifact_id, registry=self.store.root)
        self.assertEqual(result["validation"]["status"], "failed")
        self.assertEqual(result["validation"]["reason"], "output mismatch")

    def test_successful_device_report_is_recorded_for_same_artifact(self):
        artifact_id = self.passed_artifact()
        report = {"status": "passed", "scope": "device-generation", "versions": SDK}
        with patch.object(service, "run_worker", return_value=report):
            result = service.validate_artifact(artifact_id, registry=self.store.root)
        self.assertEqual(result["artifact_id"], artifact_id)
        self.assertEqual(result["validation"]["artifact_id"], artifact_id)
        self.assertEqual(result["validation"]["status"], "passed")


if __name__ == "__main__":
    unittest.main()
