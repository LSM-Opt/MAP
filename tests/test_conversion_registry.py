"""Integrity and publication boundaries, using small inert payloads."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hetero_runtime.conversion import registry as registry_module
from hetero_runtime.conversion.registry import Registry, safe_path
from hetero_runtime.conversion.spec import ConversionError


class ConversionRegistryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.stage = self.root / "stage"
        (self.stage / "model").mkdir(parents=True)
        (self.stage / "model" / "weights.rbln").write_bytes(b"inert compiled program")
        (self.stage / "model" / "rbln_config.json").write_text(
            '{"batch_size":1,"max_seq_len":128}', encoding="utf-8")
        self.store = Registry(self.root / "registry")
        self.spec = {
            "schema_version": 1, "kind": "llm", "backend": "rbln-optimum",
            "model": "Qwen/Qwen3-0.6B", "revision": "test-commit", "target": "CA22",
            "dtype": "float32", "shapes": {"batch_size": 1, "max_seq_len": 128},
            "passes": [], "options": {},
        }
        self.result = {"entrypoint": "model", "versions": {"rebel-compiler": "0.10.1"},
                       "validation": {"status": "unverified", "scope": "none"}, "details": {}}

    def publish(self):
        return self.store.publish(self.stage, self.spec, self.result)

    def test_unsafe_entrypoint_paths_are_rejected_without_publication(self):
        for entrypoint in (None, "", "../stage/model", "model/../../outside", "/absolute",
                           "C:relative", "C:/absolute", "model\\weights.rbln"):
            with self.subTest(entrypoint=entrypoint), self.assertRaises(ConversionError):
                self.store.publish(self.stage, self.spec, {**self.result, "entrypoint": entrypoint})
        self.assertEqual(self.store.list(), [])

    def test_missing_entrypoint_is_rejected_without_publication(self):
        with self.assertRaises(ConversionError):
            self.store.publish(self.stage, self.spec, {**self.result, "entrypoint": "missing"})
        self.assertEqual(self.store.list(), [])

    def test_safe_paths_stay_under_the_artifact_directory(self):
        self.assertEqual(safe_path(self.stage, "model/weights.rbln"),
                         self.stage.resolve() / "model" / "weights.rbln")
        for relative in ("../outside", "model/../../outside", "//server/share", "a:b"):
            with self.subTest(relative=relative), self.assertRaises(ConversionError):
                safe_path(self.stage, relative)

    def test_modified_missing_or_extra_payload_file_fails_integrity_check(self):
        manifest = self.publish()
        artifact_id = manifest["artifact_id"]
        folder = self.store.artifact_path(artifact_id)
        weights = folder / "model" / "weights.rbln"
        original = weights.read_bytes()
        weights.write_bytes(b"modified")
        with self.assertRaises(ConversionError):
            self.store.load(artifact_id)
        weights.write_bytes(original)
        weights.unlink()
        with self.assertRaises(ConversionError):
            self.store.load(artifact_id)
        weights.write_bytes(original)
        extra = folder / "unrecorded.bin"
        extra.write_bytes(b"extra")
        with self.assertRaises(ConversionError):
            self.store.load(artifact_id)
        extra.unlink()
        self.assertEqual(self.store.load(artifact_id)["artifact_id"], artifact_id)

    def test_missing_or_malformed_manifest_produces_conversion_error(self):
        manifest = self.publish()
        artifact_id = manifest["artifact_id"]
        path = self.store.artifact_path(artifact_id) / "manifest.json"
        original = path.read_text(encoding="utf-8")
        path.unlink()
        with self.assertRaises(ConversionError):
            self.store.load(artifact_id)
        for bad in ("{", "[]", "null", "{}", '{"schema_version":1,"schema_version":2}'):
            with self.subTest(manifest=bad):
                path.write_text(bad, encoding="utf-8")
                with self.assertRaises(ConversionError):
                    self.store.load(artifact_id)
        path.write_text(original, encoding="utf-8")
        self.assertEqual(self.store.load(artifact_id)["artifact_id"], artifact_id)

    def test_duplicate_payload_hash_key_is_not_silently_overwritten(self):
        manifest = self.publish()
        path = self.store.artifact_path(manifest["artifact_id"]) / "manifest.json"
        key = "model/weights.rbln"
        digest = manifest["files"][key]
        encoded = json.dumps(manifest)
        needle = json.dumps(key) + ": " + json.dumps(digest)
        path.write_text(encoded.replace(needle, needle + ", " + needle), encoding="utf-8")
        with self.assertRaises(ConversionError):
            self.store.load(manifest["artifact_id"])

    def test_copy_failure_does_not_expose_or_retain_partial_publication(self):
        def partially_copy(source, destination):
            destination = Path(destination)
            destination.mkdir()
            (destination / "partial.bin").write_bytes(b"incomplete")
            raise OSError("simulated disk write failure")

        with patch.object(registry_module.shutil, "copytree", side_effect=partially_copy):
            with self.assertRaises(OSError):
                self.publish()
        self.assertEqual(self.store.list(), [])
        self.assertEqual(list((self.store.root / "artifacts").iterdir()), [])
        self.assertTrue((self.stage / "model" / "weights.rbln").is_file())

    def test_repeat_publication_preserves_existing_validation(self):
        first = self.publish()
        self.store.record_validation(first["artifact_id"], {
            "status": "passed", "scope": "device-generation", "versions": self.result["versions"],
        })
        second = self.publish()
        self.assertEqual(second["artifact_id"], first["artifact_id"])
        self.assertEqual(second["validation"]["status"], "passed")
        self.assertEqual(len(self.store.list()), 1)

    def test_validation_changes_preserve_identity_and_payload_hashes(self):
        first = self.publish()
        changed = self.store.record_validation(first["artifact_id"], {
            "status": "failed", "scope": "device-generation", "reason": "output mismatch",
        })
        self.assertEqual(changed["artifact_id"], first["artifact_id"])
        self.assertEqual(changed["files"], first["files"])
        self.assertEqual(self.store.load(first["artifact_id"])["validation"]["status"], "failed")

    def test_reader_during_validation_update_sees_valid_previous_manifest(self):
        """Pause at atomic replacement while the new metadata temp file exists."""
        manifest = self.publish()
        artifact_id = manifest["artifact_id"]
        destination = self.store.artifact_path(artifact_id) / "manifest.json"
        replace = registry_module.os.replace
        observations = []

        def observe_before_replace(source, target):
            if Path(target) == destination:
                # A planner may load the artifact at this point. Metadata staging
                # must not make its immutable payload inventory appear corrupt.
                observations.append(self.store.load(artifact_id)["validation"]["status"])
            return replace(source, target)

        with patch.object(registry_module.os, "replace", side_effect=observe_before_replace):
            self.store.record_validation(artifact_id, {
                "status": "passed", "scope": "device-generation", "versions": self.result["versions"],
            })
        self.assertEqual(observations, ["unverified"])
        self.assertEqual(self.store.load(artifact_id)["validation"]["status"], "passed")


if __name__ == "__main__":
    unittest.main()
