"""Choosing the device of the automatic configuration by objective. Discovery and the package check
are mocked and the profiles are made up; no engine is started.
"""

from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import logging
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from hetero_runtime import cost
from hetero_runtime import plan as planner
from hetero_runtime.devices import Inventory
from hetero_runtime.errors import ConfigurationError, DeviceNotFoundError
from unified_vLLM import cli

from test_cost_model import MODEL, gpu, make_profile, npu

VERSIONS = {"nvidia": {"vllm": "0.28.0"}, "rebellions": {"vllm": "0.13.0", "vllm-rbln": "0.10.1"}}


class CostSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        compiled = self.root / "compiled"
        compiled.mkdir()
        (compiled / "rbln_config.json").write_text(json.dumps({"batch_size": 1, "max_seq_len": 4096}))
        self.config = self.root / "runtime.yaml"
        self.config.write_text(yaml.safe_dump({"RUNTIMES": {"rebellions": {"models": {MODEL: str(compiled)}}}}))
        for target, options in (("discover_devices", {"return_value": Inventory([gpu(), npu(0), npu(1)])}),
                                ("inspect_runtime", {"side_effect": lambda python, vendor, pd: dict(VERSIONS[vendor])})):
            patcher = patch.object(planner, target, **options)
            setattr(self, target, patcher.start())
            self.addCleanup(patcher.stop)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in cost.PERFORMANCE_ENV:
            os.environ.pop(name, None)
        # A measurement records the settings of the engine that the plan would start.
        self.engines = {engine.logical: engine for engine in planner.prepare_plan(MODEL, self.config).engines}
        logging.disable(logging.ERROR)
        self.addCleanup(logging.disable, logging.NOTSET)

    def measured(self, logical, **speed):
        engine = self.engines[logical]
        speed = speed or ({"ttft": 0.02, "tpot": 0.005, "idle": 50, "active": 250} if logical == "GPU0"
                          else {"ttft": 0.10, "tpot": 0.020, "idle": 30, "active": 50})
        profile = make_profile(engine.device, **speed)
        profile.update(engine_args=deepcopy(engine.engine_args), resolved_model=engine.model,
                       runtime_versions=dict(engine.runtime_versions), launch_env=cost.launch_environment(engine.env),
                       measured_at="2026-01-01T00:00:00+00:00")
        return profile

    def choose(self, *profiles, objective="energy", engine_options=None, **selection):
        return planner.prepare_plan(MODEL, self.config, engine_options=engine_options, selection={
            "objective": objective, "profiles": list(profiles), **selection})

    def names(self, plan):
        return [engine.logical for engine in plan.engines]

    def test_the_objective_and_the_slo_choose_the_started_device(self):
        profiles = self.measured("GPU0"), self.measured("NPU0")
        loose = self.choose(*profiles, slo={"tpot_s": 0.05})
        self.assertEqual((self.names(loose), list(loose.profile.devices)), (["NPU0"], ["NPU0"]))
        self.assertEqual(loose.to_dict()["selection"]["reason"], "selected")
        self.assertEqual(self.names(self.choose(*profiles, slo={"tpot_s": 0.01})), ["GPU0"])
        self.assertEqual(self.names(self.choose(*profiles, objective="latency")), ["GPU0"])

    def test_equal_boards_do_not_share_a_measurement(self):
        plan = self.choose(self.measured("NPU1"))
        self.assertEqual(plan.engines[0].device.identifier, "/dev/rbln1")
        self.assertEqual(plan.selection["selected_logical"], ["NPU1"])
        self.assertEqual(len(plan.selection["excluded_without_profile"]), 2)  # the GPU and the other board

    def test_a_measurement_with_other_settings_is_not_used(self):
        changes = {
            "engine options": lambda p: p["engine_args"].update(dtype="float16"),
            "SDK versions": lambda p: p["runtime_versions"].update(vllm="0.27.1"),
            "model path": lambda p: p.update(resolved_model="/other"),
            "environment": lambda p: p.update(launch_env={"OMP_NUM_THREADS": "2"}),
            "model": lambda p: p.update(model="other/model"),
            "artifact": lambda p: p.update(artifact_id="a" * 64),
        }
        for name, change in changes.items():
            profile = self.measured("GPU0")
            change(profile)
            with self.subTest(name), self.assertRaises(ConfigurationError):
                self.choose(profile)
        os.environ["OMP_NUM_THREADS"] = "2"  # the engine would inherit it from the shell
        with self.assertRaises(ConfigurationError):
            self.choose(self.measured("GPU0"))

    def test_the_latest_matching_measurement_counts(self):
        old = self.measured("NPU0")
        new = self.measured("NPU0", ttft=9.0, tpot=0.02, idle=30, active=50)
        new["measured_at"] = "2026-02-01T00:00:00+00:00"
        for order in ((old, new), (new, old)):
            self.assertEqual(self.choose(*order).selection["rows"][0]["ttft_s"], 9.0)

    def test_the_engine_limit_applies_to_the_workload(self):
        profile = self.measured("GPU0")
        profile["engine_args"]["max_model_len"] = 200  # the profile claims 4096 tokens
        with self.assertRaises(DeviceNotFoundError):
            self.choose(profile, engine_options={"max_model_len": 200})

    def test_without_an_objective_every_device_is_kept(self):
        for selection in (None, {"objective": "all"}):
            plan = planner.prepare_plan(MODEL, self.config, selection=selection)
            self.assertEqual(self.names(plan), ["GPU0", "NPU0", "NPU1"])
            self.assertIsNone(plan.selection)

    def test_invalid_requests_fail_before_discovery(self):
        self.discover_devices.reset_mock()
        for idx, selection in ((0, {"objective": "energy"}), ("auto", {"objective": "cheapest"}),
                               ("auto", {"objective": "energy", "wrokload": (1, 1)}), ("auto", "energy")):
            with self.subTest(idx=idx, selection=selection), self.assertRaises(ConfigurationError):
                planner.prepare_plan(MODEL, self.config, idx=idx, selection=selection)
        self.discover_devices.assert_not_called()

    def test_the_plan_command_shows_the_choice_without_starting_an_engine(self):
        profiles = self.root / "profiles.json"
        profiles.write_text(json.dumps([self.measured("GPU0"), self.measured("NPU0")]))
        with redirect_stdout(io.StringIO()) as printed, \
                patch.object(cli, "OnlineRuntime", side_effect=AssertionError("no engine may start")):
            status = cli.main(["plan", "--model", MODEL, "--config", str(self.config), "--objective", "energy",
                               "--cost-profiles", str(profiles), "--slo-tpot-ms", "50"])
        plan = json.loads(printed.getvalue())
        self.assertEqual((status, [engine["logical"] for engine in plan["engines"]]), (0, ["NPU0"]))
        self.assertEqual(plan["selection"]["slo"], {"tpot_s": 0.05})


if __name__ == "__main__":
    unittest.main()
