"""compile, validate-artifact and artifacts: arguments, output and exit status."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import unified_vLLM
from unified_vLLM import cli
from hetero_runtime.conversion.registry import Registry


class ConversionCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_cli(self, *argv):
        output = io.StringIO()
        with redirect_stdout(output):
            status = cli.main([str(value) for value in argv])
        return status, json.loads(output.getvalue()) if output.getvalue() else None

    def published(self):
        stage = self.root / "stage"
        stage.mkdir()
        (stage / "model.pt2").write_bytes(b"inert program")
        spec = {"schema_version": 1, "kind": "subgraph", "backend": "torch-silu", "model": "builtin:silu-and-mul",
                "revision": "1", "target": "cpu", "dtype": "float32", "shapes": {"input": [1, 4]}}
        return Registry(self.root / "registry").publish(stage, spec, {"entrypoint": "model.pt2", "versions": {"torch": "test"}})

    def test_compile_passes_its_arguments_and_prints_the_manifest(self):
        with patch.object(cli, "compile_model", return_value={"artifact_id": "a" * 64}) as compile_model:
            status, result = self.run_cli("compile", "--spec", "spec.json", "--registry", "store",
                                          "--python", "vendor-python", "--timeout", "30")
        self.assertEqual((status, result), (0, {"artifact_id": "a" * 64}))
        compile_model.assert_called_once_with("spec.json", registry="store", python="vendor-python", timeout=30.0)

    def test_validation_status_decides_the_exit_status(self):
        settings = self.root / "validation.json"
        settings.write_text('{"max_new_tokens": 4}', encoding="utf-8")
        for verdict, expected in (("passed", 0), ("failed", 1)):
            with self.subTest(verdict=verdict), \
                    patch.object(cli, "validate_artifact", return_value={"validation": {"status": verdict}}) as validate:
                status, _ = self.run_cli("validate-artifact", "--id", "a" * 64, "--registry", "store",
                                         "--validation", settings)
                self.assertEqual(status, expected)
                self.assertEqual(validate.call_args.kwargs["validation"], {"max_new_tokens": 4})

    def test_artifacts_lists_the_registry_and_checks_one_entry(self):
        store = self.root / "registry"
        self.assertEqual(self.run_cli("artifacts", "--registry", store), (0, []))
        artifact_id = self.published()["artifact_id"]
        self.assertEqual([item["artifact_id"] for item in self.run_cli("artifacts", "--registry", store)[1]], [artifact_id])
        self.assertEqual(self.run_cli("artifacts", "--registry", store, "--id", artifact_id)[1]["artifact_id"], artifact_id)
        (Registry(store).artifact_path(artifact_id) / "model.pt2").write_bytes(b"changed")
        with self.assertLogs(level="ERROR"):
            self.assertEqual(self.run_cli("artifacts", "--registry", store, "--id", artifact_id), (1, None))

    def test_an_unsupported_spec_is_reported_without_a_traceback(self):
        spec = self.root / "spec.json"
        spec.write_text('{"schema_version": 1}', encoding="utf-8")
        with self.assertLogs(level="ERROR") as logs:
            self.assertEqual(self.run_cli("compile", "--spec", spec, "--registry", self.root / "registry"), (1, None))
        self.assertIn("CONVERSION_ERROR", logs.output[0])

    def test_the_package_exports_the_same_operations(self):
        self.assertIs(unified_vLLM.compile_model, cli.compile_model)
        self.assertIs(unified_vLLM.validate_artifact, cli.validate_artifact)


if __name__ == "__main__":
    unittest.main()
