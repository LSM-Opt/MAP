"""The routing options of ``serve``. The plan is mocked and the web server does not run."""

import io
import logging
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from unified_vLLM import cli

from unified_vLLM.policy import GpuFirstPolicy, ProfilePolicy

from gateway_fakes import MODEL, Engine, measured, runtime_of


class ServeCommandTests(unittest.TestCase):
    def setUp(self):
        self.runtime = runtime_of(Engine("GPU0", 8), Engine("NPU0", 4))
        self.applications = []
        server = SimpleNamespace(started=True, run=lambda sockets: None)
        for target, options in (("prepare_plan", {"return_value": self.runtime.plan}),
                                ("OnlineRuntime", {"return_value": self.runtime}),
                                ("bind_listener", {"return_value": SimpleNamespace(close=lambda: None)}),
                                ("ManagedServer", {"side_effect": lambda config, runtime: self.applications.append(config.app) or server})):
            patcher = patch.object(cli, target, **options)
            setattr(self, target, patcher.start())
            self.addCleanup(patcher.stop)
        logging.disable(logging.ERROR)
        self.addCleanup(logging.disable, logging.NOTSET)

    def serve(self, *arguments):
        status = cli.main(["serve", "--model", MODEL, *arguments])
        return self.applications[-1].state.dispatcher if status == 0 else status

    def refused(self, *arguments):
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit) as error:
            self.serve(*arguments)
        self.assertEqual(error.exception.code, 2)
        self.bind_listener.assert_not_called()  # before the port is taken or a model is loaded

    def test_the_queue_follows_the_options(self):
        queue = self.serve()
        self.assertEqual((queue.policy, queue.freeze_depth, queue.max_queue), ("round_robin", 0, 1024))
        self.assertEqual(queue.slots, {"GPU0": 8, "NPU0": 4})
        queue = self.serve("--policy", "least_load", "--freeze-depth", "2", "--max-queue", "5")
        self.assertEqual((queue.policy, queue.freeze_depth, queue.max_queue), ("least_load", 2, 5))
        self.assertIsNone(self.serve("--freeze-depth", "-1").freeze_depth)

    def test_invalid_options_stop_before_anything_starts(self):
        for arguments in (("--policy", "unknown"), ("--freeze-depth", "-2"), ("--max-queue", "-1"), ("--default-max-tokens", "0"),
                          ("--slo-class", "chat=500:30"), ("--calibrate",),
                          ("--policy", "slo_energy", "--slo-class", "chat=500")):
            with self.subTest(arguments=arguments):
                self.refused(*arguments)

    def test_a_policy_that_predicts_gets_the_profiles_and_targets(self):
        profiles = [measured(engine) for engine in self.runtime.engines]
        with patch.object(cli, "load_profiles", return_value=profiles):
            queue = self.serve("--policy", "slo_energy", "--cost-profiles", "measured", "--slo-ttft-ms", "400", "--calibrate",
                               "--slo-class", "chat=500:30", "--slo-class", "batch=-:-", "--default-max-tokens", "64")
        self.assertIsInstance(queue.predictor, ProfilePolicy)
        self.assertEqual(queue.policy, "slo_energy")
        described = queue.predictor.describe()
        self.assertEqual((described["slo"], described["classes"]),
                         ({"ttft_s": 0.4}, {"chat": {"ttft_s": 0.5, "tpot_s": 0.03}, "batch": {}}))
        self.assertEqual((described["default_max_tokens"], described["calibrate"]), (64, True))
        self.assertEqual({name: profile["slots"] for name, profile in queue.predictor.profiles.items()}, {"GPU0": 8, "NPU0": 4})

    def test_a_policy_that_predicts_needs_a_profile_of_every_engine(self):
        with patch.object(cli, "load_profiles", return_value=[measured(self.runtime.engines[0])]):
            self.assertEqual(self.serve("--policy", "earliest_finish", "--cost-profiles", "measured"), 1)
        self.assertEqual(self.serve("--policy", "earliest_finish"), 1)
        self.assertEqual(self.applications, [])

    def test_gpu_first_predicts_only_if_asked_to(self):
        self.assertIsNone(self.serve("--policy", "gpu_first").predictor)
        self.assertEqual(self.serve("--policy", "gpu_first", "--slo-ttft-ms", "400"), 1)  # a target needs profiles
        with patch.object(cli, "load_profiles", return_value=[measured(engine) for engine in self.runtime.engines]):
            queue = self.serve("--policy", "gpu_first", "--cost-profiles", "measured")
        self.assertIsInstance(queue.predictor, GpuFirstPolicy)
        self.assertEqual(queue.policy, "gpu_first")

    def test_a_decision_log_that_cannot_be_written_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.serve("--decision-log", f"{folder}/log.jsonl").decision_log, f"{folder}/log.jsonl")
            self.assertEqual(self.serve("--decision-log", f"{folder}/missing/log.jsonl"), 1)


if __name__ == "__main__":
    unittest.main()
