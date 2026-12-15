"""Accuracy from the validation of an artifact, and cost profiles stored with it. The registry is a
real one on a temporary directory; devices, packages and measurements are made up.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
import logging
import os
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from hetero_runtime import cost
from hetero_runtime import plan as planner
from hetero_runtime.conversion import registry as registry_module
from hetero_runtime.conversion.registry import Registry
from hetero_runtime.devices import Inventory
from hetero_runtime.errors import DeviceNotFoundError, UnifiedVLLMError
from unified_vLLM import cli

from test_cost_model import MODEL, make_profile, npu

VERSIONS = {"vllm": "0.13.0", "vllm-rbln": "0.10.1", "optimum-rbln": "0.10.1", "rebel-compiler": "0.10.1",
            "torch": "2.9.0", "transformers": "4.57.6"}


def board(index=0):
    return {"source": "driver-uuid", "vendor": "rebellions", "identifier": npu(index).identifier}


def validation(expected, actual, *, index=0, status="passed"):
    """A device-generation report with one case per pair of token rows."""
    return {"status": status, "scope": "device-generation", "versions": dict(VERSIONS), "validation_board": board(index),
            "cases": [{"reference_token_ids": left, "device_token_ids": right, "max_abs_error": 0.25}
                      for left, right in zip(expected, actual)]}


class AccuracyTests(unittest.TestCase):
    def accuracy(self, report, **options):
        return cost.accuracy_from_artifact({"artifact_id": "a" * 64, "validation": report}, **options)

    def test_tokens_are_compared_position_by_position(self):
        result = self.accuracy(validation([[[1, 2, 3, 4]], [[5, 6]]], [[[1, 2, 9, 4]], [[5, 6, 7, 8]]]))
        self.assertEqual(result["source"], "artifact-validation")
        self.assertEqual((result["matched_tokens"], result["compared_tokens"]), (5, 8))  # extra tokens count against it
        self.assertEqual((result["token_match_rate"], result["max_abs_score_error"]), (5 / 8, 0.25))
        self.assertEqual(self.accuracy(validation([[1, 2]], [[1, 2]]))["token_match_rate"], 1.0)  # one flat row

    def test_another_board_is_evidence_but_not_the_accuracy_of_this_one(self):
        report = validation([[[1, 2]]], [[[1, 2]]])
        self.assertEqual(self.accuracy(report, device=npu(0))["token_match_rate"], 1.0)
        other = self.accuracy(report, device=npu(1))
        self.assertEqual((other["source"], other["token_match_rate"]), ("unmeasured", None))
        self.assertEqual(other["artifact_validation"]["token_match_rate"], 1.0)

    def test_missing_or_unusable_evidence_is_unmeasured(self):
        good = validation([[[1]]], [[[1]]])
        for report in ({}, {"status": "unverified"}, {**good, "scope": "subgraph"}, {**good, "cases": []},
                       validation([[[1]]], [[]]), validation([[[1], [2]]], [[[1]]]), validation([[["a"]]], [[["a"]]])):
            with self.subTest(report=report):
                self.assertEqual(self.accuracy(report)["source"], "unmeasured")
        self.assertEqual(cost.accuracy_from_artifact(None)["source"], "unmeasured")

    def test_a_profile_cannot_claim_the_validation_of_another_board(self):
        for index, expected in ((0, 1.0), (1, None)):
            accuracy = {"source": "artifact-validation", "token_match_rate": 1.0, "validation_board": board(index)}
            profile = make_profile(npu(0), ttft=0.1, tpot=0.02, idle=30, active=50, accuracy=accuracy)
            self.assertEqual(cost.estimate(profile, 128, 128)["accuracy"], expected)


class StoredCostTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = Registry(self.root / "registry")
        model = self.root / "stage" / "model"
        model.mkdir(parents=True)
        (model / "rbln_config.json").write_text(json.dumps({"batch_size": 1, "max_seq_len": 4096}))
        (model / "prefill.rbln").write_bytes(b"inert program")
        spec = {"schema_version": 1, "kind": "llm", "backend": "rbln-optimum", "model": MODEL, "revision": "test-commit",
                "target": "CA22", "dtype": "float32", "shapes": {"batch_size": 1, "max_seq_len": 4096},
                "passes": [], "options": {}}
        self.artifact_id = self.store.publish(self.root / "stage", spec, {
            "entrypoint": "model", "versions": dict(VERSIONS), "details": {},
            "validation": {"status": "unverified"}})["artifact_id"]
        self.store.record_validation(self.artifact_id, validation([[[1, 2, 3, 4]]], [[[1, 2, 3, 9]]]))
        self.config = self.root / "runtime.yaml"
        self.config.write_text(yaml.safe_dump({"RUNTIMES": {"rebellions": {"artifacts": {MODEL: {
            "registry": str(self.store.root), "id": self.artifact_id}}}}}))
        for target, options in (("discover_devices", {"return_value": Inventory([npu(0), npu(1)])}),
                                ("inspect_runtime", {"return_value": dict(VERSIONS)})):
            patcher = patch.object(planner, target, **options)
            patcher.start()
            self.addCleanup(patcher.stop)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in cost.PERFORMANCE_ENV:
            os.environ.pop(name, None)
        logging.disable(logging.ERROR)
        self.addCleanup(logging.disable, logging.NOTSET)

    def measured(self, index=0, artifact_id=None):
        engine = planner.prepare_plan(MODEL, self.config).engines[index]
        profile = make_profile(engine.device, ttft=0.1, tpot=0.02, idle=30, active=50,
                               artifact_id=artifact_id or self.artifact_id)
        profile.update(engine_args=engine.engine_args, resolved_model=engine.model,
                       runtime_versions=engine.runtime_versions, launch_env=cost.launch_environment(engine.env))
        return profile

    def choose(self, *profiles, **selection):
        return planner.prepare_plan(MODEL, self.config, selection={"objective": "energy", "profiles": list(profiles), **selection})

    def test_a_stored_profile_keeps_the_artifact_and_replaces_the_one_of_the_same_board(self):
        for index in (0, 0, 1):
            manifest = self.store.record_cost(self.artifact_id, self.measured(index))
        self.assertEqual(manifest["artifact_id"], self.artifact_id)
        self.assertEqual(sorted(self.store.load(self.artifact_id)["cost_profiles"]), ["CA22(/dev/rbln0)", "CA22(/dev/rbln1)"])
        with self.assertRaises(UnifiedVLLMError):
            self.store.record_cost(self.artifact_id, self.measured(artifact_id="d" * 64))

    def test_the_planner_uses_stored_profiles_without_a_file(self):
        self.store.record_cost(self.artifact_id, self.measured(1))
        plan = self.choose()
        self.assertEqual([engine.logical for engine in plan.engines], ["NPU1"])

    def test_the_accuracy_is_that_of_the_present_validation(self):
        self.store.record_cost(self.artifact_id, self.measured(0))  # recorded without an accuracy
        self.assertEqual(self.choose(min_accuracy=0.7).selection["rows"][0]["accuracy"], 0.75)
        with self.assertRaises(DeviceNotFoundError):
            self.choose(min_accuracy=0.8)
        self.store.record_validation(self.artifact_id, validation([[[1, 2]]], [[[1, 2]]]))
        self.assertEqual(self.choose(min_accuracy=0.8).selection["rows"][0]["accuracy"], 1.0)
        # The other board has a measurement but was never validated.
        validated, other = self.choose(self.measured(1), min_accuracy=0.8).selection["rows"]
        self.assertEqual((validated["excluded"], other["accuracy"]), ([], None))
        self.assertTrue(other["excluded"])

    def test_a_cost_update_cannot_restore_a_replaced_validation(self):
        profile = self.measured()
        at_write, replaced = Event(), Event()
        write = registry_module.write_json

        def interleave(path, data, **options):
            if data.get("cost_profiles") and data["validation"]["status"] == "passed":
                at_write.set()
                replaced.wait(0.25)
            return write(path, data, **options)
        with patch.object(registry_module, "write_json", interleave), ThreadPoolExecutor(max_workers=1) as pool:
            update = pool.submit(self.store.record_cost, self.artifact_id, profile)
            self.assertTrue(at_write.wait(5))
            Registry(self.store.root).record_validation(self.artifact_id, {"status": "failed"})
            replaced.set()
            update.result(timeout=5)
        final = self.store.load(self.artifact_id)
        self.assertEqual((final["validation"]["status"], len(final["cost_profiles"])), ("failed", 1))

    def test_the_profile_command_stores_its_result_with_a_pinned_artifact(self):
        profile = self.measured()

        def runtime(plan, timeout):
            return SimpleNamespace(engines=[SimpleNamespace(spec=plan.engines[0])], start=lambda: None, close=lambda: None)
        with patch.object(cli, "OnlineRuntime", side_effect=runtime), \
                patch.object(cli, "profile_engine", return_value=profile) as measure, redirect_stdout(io.StringIO()):
            status = cli.main(["profile", "--model", MODEL, "--config", str(self.config), "--output", str(self.root / "out")])
        self.assertEqual(status, 0)
        self.assertEqual(measure.call_args.kwargs["artifact"]["artifact_id"], self.artifact_id)
        self.assertIn("CA22(/dev/rbln0)", self.store.load(self.artifact_id)["cost_profiles"])


if __name__ == "__main__":
    unittest.main()
