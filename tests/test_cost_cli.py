"""unified_vllm cost: ranking measured devices from profile files."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import logging
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hetero_runtime import cost
from unified_vLLM import cli

from test_cost_model import GPU, MODEL, NPU, gpu, make_profile


class CostCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "gpu.json").write_text(json.dumps(GPU))
        (self.root / "npu.json").write_text(json.dumps(NPU))
        logging.disable(logging.ERROR)
        self.addCleanup(logging.disable, logging.NOTSET)

    def run_cost(self, *arguments):
        with redirect_stdout(io.StringIO()) as printed, \
                patch.object(cli, "discover_devices", side_effect=AssertionError("no device may be touched")):
            status = cli.main(["cost", "--profiles", str(self.root), *arguments])
        return status, json.loads(printed.getvalue()) if printed.getvalue() else None

    def test_energy_is_the_default_and_targets_are_in_milliseconds(self):
        status, result = self.run_cost()
        self.assertEqual((status, result["objective"], result["selected"]), (0, "energy", [cost.device_key(NPU)]))
        _, strict = self.run_cost("--slo-tpot-ms", "10", "--slo-ttft-ms", "50")
        self.assertEqual((strict["slo"], strict["selected"]), ({"ttft_s": 0.05, "tpot_s": 0.01}, [cost.device_key(GPU)]))
        _, longer = self.run_cost("--workload", "512:64")
        self.assertTrue(all(row["extrapolated"] for row in longer["rows"]))

    def test_no_capable_device_is_a_failure_with_the_reasons(self):
        status, result = self.run_cost("--min-accuracy", "0.9")  # neither profile has an accuracy
        self.assertEqual((status, result["reason"]), (1, "no_capable_device"))
        self.assertTrue(all(row["excluded"] for row in result["rows"]))

    def test_models_are_not_mixed(self):
        other = make_profile(gpu(), ttft=0.01, tpot=0.001, idle=50, active=60, model="other/model")
        (self.root / "other.json").write_text(json.dumps(other))
        self.assertEqual(self.run_cost(), (1, None))
        self.assertEqual(self.run_cost("--model", "missing/model"), (1, None))
        status, result = self.run_cost("--model", MODEL)
        self.assertEqual((status, len(result["rows"])), (0, 2))

    def test_invalid_numbers_are_usage_errors(self):
        for arguments in (("--slo-ttft-ms", "0"), ("--slo-tpot-ms", "nan"), ("--min-accuracy", "2"), ("--min-accuracy", "nan")):
            with self.subTest(arguments=arguments), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_cost(*arguments)
        self.assertEqual(self.run_cost("--workload", "128"), (1, None))


if __name__ == "__main__":
    unittest.main()
