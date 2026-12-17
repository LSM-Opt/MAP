"""Settings the planner gives to an engine. Discovery and the package check are mocked and the
compiled model is only its configuration file; no engine is started.
"""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from hetero_runtime import cost, plan as planner
from hetero_runtime.devices import Device, Inventory

MODEL = "Qwen/Qwen3-0.6B"
COMPILED = {"batch_size": 4, "max_seq_len": 8192, "kvcache_block_size": 4096, "decoder_batch_sizes": [4, 2, 1],
            "prefill_chunk_size": 128}
VERSIONS = {"nvidia": {"vllm": "0.28.0"}, "rebellions": {"vllm": "0.13.0", "vllm-rbln": "0.10.1"}}


class EngineConfigTests(unittest.TestCase):
    """One GPU and two CA22 boards with a model compiled for four sequences."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        compiled = self.root / "compiled"
        compiled.mkdir()
        (compiled / "rbln_config.json").write_text(json.dumps(COMPILED))
        self.config = self.root / "runtime.yaml"
        self.config.write_text(yaml.safe_dump({"RUNTIMES": {"rebellions": {"models": {MODEL: str(compiled)}}}}))
        devices = [Device("nvidia", "GPU", "0", "GPU-0", "RTX5090"),
                   *(Device("rebellions", "NPU", str(index), f"/dev/rbln{index}", "CA22") for index in (0, 1))]
        for target, options in (("discover_devices", {"return_value": Inventory(devices)}),
                                ("inspect_runtime", {"side_effect": lambda python, vendor, pd: dict(VERSIONS[vendor])})):
            patcher = patch.object(planner, target, **options)
            patcher.start()
            self.addCleanup(patcher.stop)
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        for name in cost.PERFORMANCE_ENV:
            os.environ.pop(name, None)

    def engines(self, **engine_options):
        plan = planner.prepare_plan(MODEL, self.config, engine_options=engine_options)
        return {engine.logical: engine for engine in plan.engines}

    def test_each_ca22_engine_gets_a_limited_number_of_host_threads(self):
        engines = self.engines()
        self.assertEqual([engines[name].env["OMP_NUM_THREADS"] for name in ("NPU0", "NPU1")], ["4", "4"])
        self.assertNotIn("OMP_NUM_THREADS", engines["GPU0"].env)
        # A cost profile records the limit, so a measurement without it is not used for this engine.
        self.assertEqual(cost.launch_environment(engines["NPU0"].env)["OMP_NUM_THREADS"], "4")

    def test_a_thread_limit_from_the_shell_is_kept(self):
        os.environ["OMP_NUM_THREADS"] = "2"
        self.assertEqual(self.engines()["NPU0"].env["OMP_NUM_THREADS"], "2")


if __name__ == "__main__":
    unittest.main()
