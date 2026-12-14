"""Planner integration contracts for pinned, validated conversion artifacts.

These tests use a real temporary registry and YAML files. Only hardware discovery
and the selected Python environment's package inspection are mocked; no model is
downloaded, compiled, or loaded on an accelerator.
"""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from hetero_runtime import plan as planner
from hetero_runtime.conversion.registry import Registry
from hetero_runtime.devices import Device, Inventory
from hetero_runtime.errors import ConfigurationError, UnifiedVLLMError


MODEL = "Qwen/Qwen3-0.6B"
VERSIONS = {
    "vllm": "0.13.0",
    "vllm-rbln": "0.10.1",
    "optimum-rbln": "0.10.1",
    "rebel-compiler": "0.10.1",
    "torch": "2.8.0",
    "transformers": "4.57.1",
}


def ca22(index=0, name="CA22"):
    return Device("rebellions", "NPU", str(index), f"/dev/rbln{index}", name)


def h100():
    return Device("nvidia", "GPU", "0", "GPU-test-h100", "H100")


class ConversionPlanTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.registry_root = self.root / "registry"
        self.registry = Registry(self.registry_root)
        self.fixture_count = 0
        discovery = patch.object(planner, "discover_devices", return_value=Inventory([ca22()]))
        self.discovery = discovery.start()
        self.addCleanup(discovery.stop)
        runtime = patch.object(planner, "inspect_runtime", side_effect=self.package_versions)
        self.runtime = runtime.start()
        self.addCleanup(runtime.stop)

    @staticmethod
    def package_versions(python, vendor, pd):
        if vendor == "nvidia":
            # Avoid the legacy CUDA UUID subprocess; this is a planner-only test.
            return {"vllm": "0.28.0"}
        return dict(VERSIONS)

    @staticmethod
    def spec(*, model=MODEL, revision="test-commit", batch_size=1, max_seq_len=4096):
        return {
            "schema_version": 1,
            "kind": "llm",
            "backend": "rbln-optimum",
            "model": model,
            "revision": revision,
            "target": "CA22",
            "dtype": "float32",
            "shapes": {"batch_size": batch_size, "max_seq_len": max_seq_len},
            "passes": [],
            "options": {},
        }

    def artifact(self, *, spec=None, verified=True, compiled_shapes=None):
        """Publish inert compiler outputs using the same public API as conversion."""
        self.fixture_count += 1
        stage = self.root / f"stage-{self.fixture_count}"
        model_dir = stage / "model"
        model_dir.mkdir(parents=True)
        spec = deepcopy(spec if spec is not None else self.spec())
        shapes = dict(compiled_shapes if compiled_shapes is not None else spec["shapes"])
        (model_dir / "rbln_config.json").write_text(json.dumps({
            **shapes,
            "kvcache_block_size": 16,
            "_compile_cfgs": [{"tensor_parallel_size": 1}],
        }), encoding="utf-8")
        (model_dir / "model.rbln").write_bytes(b"inert unit-test compiler output")
        manifest = self.registry.publish(stage, spec, {
            "entrypoint": "model",
            "versions": dict(VERSIONS),
            "details": {},
            "validation": {"status": "unverified"},
        })
        artifact_id = manifest["artifact_id"]
        if verified:
            self.registry.record_validation(artifact_id, {
                "status": "passed",
                "scope": "device-generation",
                "versions": dict(VERSIONS),
            })
        return artifact_id, self.registry.artifact_path(artifact_id) / "model"

    def write_config(self, artifact_id=None, *, runtime=None, explicit=False, extra=None):
        if runtime is None:
            runtime = {"artifacts": {MODEL: {
                "registry": str(self.registry_root), "id": artifact_id,
            }}}
        data = {"RUNTIMES": {"rebellions": runtime}}
        if explicit:
            data["PROFILES"] = [{"IDX": 7, "PD_DISAGGREGATION": False, "NPU0": "CA22"}]
        if extra:
            data.update(extra)
        path = self.root / "runtime.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    def test_auto_resolves_verified_artifact_without_legacy_model_mapping(self):
        artifact_id, model_dir = self.artifact()
        plan = planner.prepare_plan(MODEL, self.write_config(artifact_id))
        self.assertEqual(plan.model, MODEL)
        self.assertEqual(len(plan.engines), 1)
        engine = plan.engines[0]
        self.assertEqual(Path(engine.model).resolve(), model_dir.resolve())
        self.assertEqual(engine.artifact_id, artifact_id)
        self.assertEqual(engine.device.identifier, ca22().identifier)
        self.assertEqual(engine.engine_args["max_num_seqs"], 1)
        self.assertEqual(engine.engine_args["max_model_len"], 4096)
        self.assertIn("rbln", engine.env["VLLM_PLUGINS"])
        self.assertEqual(plan.to_dict()["engines"][0]["artifact_id"], artifact_id)

    def test_explicit_profile_keeps_exact_pin_when_another_revision_exists(self):
        artifact_id, model_dir = self.artifact()
        other_id, _ = self.artifact(spec=self.spec(revision="newer-commit", max_seq_len=8192))
        self.assertNotEqual(artifact_id, other_id)
        plan = planner.prepare_plan(MODEL, self.write_config(artifact_id, explicit=True), idx=7)
        self.assertEqual(plan.engines[0].artifact_id, artifact_id)
        self.assertEqual(Path(plan.engines[0].model).resolve(), model_dir.resolve())
        self.assertEqual(plan.engines[0].engine_args["max_model_len"], 4096)

    def test_unverified_pin_does_not_silently_fall_back_to_gpu(self):
        artifact_id, _ = self.artifact(verified=False)
        self.discovery.return_value = Inventory([h100(), ca22()])
        with self.assertRaises(UnifiedVLLMError):
            planner.prepare_plan(MODEL, self.write_config(artifact_id))

    def test_missing_pin_does_not_silently_fall_back_to_gpu(self):
        self.discovery.return_value = Inventory([h100(), ca22()])
        with self.assertRaises(UnifiedVLLMError):
            planner.prepare_plan(MODEL, self.write_config("f" * 64))

    def test_corrupted_payload_does_not_silently_fall_back_to_gpu(self):
        artifact_id, model_dir = self.artifact()
        (model_dir / "model.rbln").write_bytes(b"changed after validation")
        self.discovery.return_value = Inventory([h100(), ca22()])
        with self.assertRaises(UnifiedVLLMError):
            planner.prepare_plan(MODEL, self.write_config(artifact_id))

    def test_pin_for_a_different_source_model_is_rejected(self):
        artifact_id, _ = self.artifact(spec=self.spec(model="Qwen/Qwen3-8B"))
        with self.assertRaises(UnifiedVLLMError):
            planner.prepare_plan(MODEL, self.write_config(artifact_id))

    def test_artifact_target_must_match_actual_device(self):
        artifact_id, _ = self.artifact()
        self.discovery.return_value = Inventory([ca22(name="CA12")])
        with self.assertRaises(UnifiedVLLMError):
            planner.prepare_plan(MODEL, self.write_config(artifact_id))

    def test_equivalent_vendor_product_name_is_accepted(self):
        artifact_id, _ = self.artifact()
        self.discovery.return_value = Inventory([ca22(name="Rebellions RBLN-CA22")])
        plan = planner.prepare_plan(MODEL, self.write_config(artifact_id))
        self.assertEqual(plan.engines[0].artifact_id, artifact_id)

    def test_selected_sdk_must_match_validated_artifact(self):
        artifact_id, _ = self.artifact()
        config = self.write_config(artifact_id)
        for package in ("optimum-rbln", "rebel-compiler", "torch", "transformers"):
            with self.subTest(package=package):
                mismatched = {**VERSIONS, package: "0.10.2"}
                self.runtime.side_effect = None
                self.runtime.return_value = mismatched
                with self.assertRaises(UnifiedVLLMError):
                    planner.prepare_plan(MODEL, config)

    def test_missing_required_sdk_version_is_rejected(self):
        artifact_id, _ = self.artifact()
        self.runtime.side_effect = None
        self.runtime.return_value = {key: value for key, value in VERSIONS.items() if key != "rebel-compiler"}
        with self.assertRaises(UnifiedVLLMError):
            planner.prepare_plan(MODEL, self.write_config(artifact_id))

    def test_runtime_limits_cannot_exceed_compiled_shape(self):
        artifact_id, _ = self.artifact()
        config = self.write_config(artifact_id)
        for options in ({"max_num_seqs": 2}, {"max_model_len": 4097}):
            with self.subTest(options=options), self.assertRaises(UnifiedVLLMError):
                planner.prepare_plan(MODEL, config, engine_options=options)

    def test_modern_and_legacy_multiboard_artifacts_do_not_start_as_single_board_engines(self):
        self.discovery.return_value = Inventory([ca22(0), ca22(1)])
        _, path = self.artifact()
        config = self.write_config(runtime={"models": {MODEL: str(path)}})
        variants = ({"num_devices": 2}, {"tensor_parallel_size": 2},
                    {"_compile_cfgs": [{"num_devices": 1}, {"num_devices": 2}]},
                    {"num_devices": 1, "_compile_cfgs": [{"tensor_parallel_size": 2}]},
                    {"num_devices": False}, {"tensor_parallel_size": 0}, {"_compile_cfgs": ["invalid"]})
        for variant in variants:
            with self.subTest(variant=variant):
                (path / "rbln_config.json").write_text(json.dumps(variant), encoding="utf-8")
                with self.assertRaises(UnifiedVLLMError):
                    planner.prepare_plan(MODEL, config)

    def test_smaller_runtime_limits_remain_valid(self):
        artifact_id, _ = self.artifact()
        plan = planner.prepare_plan(MODEL, self.write_config(artifact_id),
                                    engine_options={"max_num_seqs": 1, "max_model_len": 2048})
        self.assertEqual(plan.engines[0].engine_args["max_num_seqs"], 1)
        self.assertEqual(plan.engines[0].engine_args["max_model_len"], 2048)

    def test_manifest_shape_and_compiler_config_must_agree(self):
        artifact_id, _ = self.artifact(compiled_shapes={"batch_size": 2, "max_seq_len": 4096})
        with self.assertRaises(UnifiedVLLMError):
            planner.prepare_plan(MODEL, self.write_config(artifact_id))

    def test_legacy_model_mapping_still_loads_without_artifact_pin(self):
        _, model_dir = self.artifact(verified=False)
        config = self.write_config(runtime={"models": {MODEL: str(model_dir)}})
        plan = planner.prepare_plan(MODEL, config)
        self.assertEqual(Path(plan.engines[0].model).resolve(), model_dir.resolve())
        self.assertIsNone(plan.engines[0].artifact_id)
        self.assertEqual(plan.engines[0].engine_args["max_num_seqs"], 1)

    def test_models_and_artifacts_for_same_source_are_rejected_before_discovery(self):
        artifact_id, model_dir = self.artifact()
        runtime = {
            "models": {MODEL: str(model_dir)},
            "artifacts": {MODEL: {"registry": str(self.registry_root), "id": artifact_id}},
        }
        with self.assertRaises(ConfigurationError):
            planner.prepare_plan(MODEL, self.write_config(runtime=runtime))
        self.discovery.assert_not_called()

    def test_cross_layer_models_artifacts_collision_is_rejected(self):
        artifact_id, model_dir = self.artifact()
        base = self.root / "base.yaml"
        base.write_text(yaml.safe_dump({"RUNTIMES": {"rebellions": {
            "models": {MODEL: str(model_dir)},
        }}}), encoding="utf-8")
        config = self.write_config(artifact_id, extra={"BASE": "base.yaml"})
        with self.assertRaises(ConfigurationError):
            planner.prepare_plan(MODEL, config)
        self.discovery.assert_not_called()


if __name__ == "__main__":
    unittest.main()
