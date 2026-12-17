"""Measuring a cost profile on a running engine. The engine is a mocked OpenAI stream and the board
power is a made-up constant; no accelerator is used.
"""

from contextlib import redirect_stdout
import io
import json
import logging
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from hetero_runtime import cost, profiler
from hetero_runtime.devices import Device
from hetero_runtime.errors import InferenceError
from unified_vLLM import cli

MODEL = "Qwen/Qwen3-0.6B"
CA22 = Device("rebellions", "NPU", "0", "/dev/rbln0", "CA22")


def completion(body, *, tokens=None, usage=True, finish="length", done=True):
    """The streamed response of one request: one token per chunk, then the usage."""
    count = body["max_tokens"] if tokens is None else tokens
    chunks = [{"choices": [{"text": "x", "token_ids": [76]}]} for _ in range(count)]
    chunks[-1]["choices"][0]["finish_reason"] = finish
    if usage:
        chunks.append({"choices": [], "usage": {"prompt_tokens": len(body["prompt"]), "completion_tokens": count}})
    text = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + ("data: [DONE]\n\n" if done else "")
    return httpx.Response(200, content=text.encode())


def engine_spec(**changes):
    values = {"logical": "NPU0", "device": CA22, "engine_args": {"max_model_len": 4096}, "model": "/compiled",
              "runtime_versions": {"vllm": "0.13.0"}, "effective": {},
              "env": {"VLLM_RBLN_SAMPLER": "0", "RBLN_DEVICES": "0"}}
    return SimpleNamespace(**{**values, **changes})


class ConstantPower:
    """A board that always draws 40 W, sampled densely enough for a request of a few milliseconds."""
    sensor, error = "test", None

    def __enter__(self):
        self.samples = []
        self.start = time.perf_counter()
        return self

    def __exit__(self, *_):
        end = time.perf_counter()
        self.samples = [(self.start + (end - self.start) * i / 20000, 40.0) for i in range(20001)]

    def mean(self):
        return 30.0


class ProfileEngineTests(unittest.TestCase):
    def run_profile(self, handler, grid=((16, 4),), sampler=None, **options):
        self.requests = []

        def record(request):
            body = json.loads(request.content)
            self.requests.append(body)
            return handler(body)
        engine = SimpleNamespace(url="http://engine", headers={}, spec=engine_spec())
        with httpx.Client(transport=httpx.MockTransport(record)) as client:
            return profiler.profile_engine(engine, MODEL, grid, idle_seconds=0, client=client,
                                           sampler=sampler or ConstantPower(), **options)

    def test_a_measurement_is_a_valid_profile(self):
        with patch.dict(os.environ, OMP_NUM_THREADS="4"):
            result = self.run_profile(completion, grid=[(16, 4), (32, 8)], repeats=2)
        self.assertIs(cost.validate_profile(result), result)
        # One request warms the engine up and is not counted.
        self.assertEqual([(len(body["prompt"]), body["max_tokens"]) for body in self.requests],
                         [(16, 4), (16, 4), (16, 4), (32, 8), (32, 8)])
        self.assertEqual(result["performance"]["grid"]["16:4"]["samples"], 2)
        self.assertTrue(all(body["ignore_eos"] and body["min_tokens"] == body["max_tokens"] for body in self.requests))
        self.assertNotEqual(self.requests[0]["prompt"], self.requests[1]["prompt"])  # no prefix cache hit
        self.assertEqual((result["model"], result["resolved_model"]), (MODEL, "/compiled"))
        self.assertEqual(result["runtime_versions"], {"vllm": "0.13.0"})
        # Only what changes the speed, including what the engine inherits from the shell.
        self.assertEqual(result["launch_env"], {"OMP_NUM_THREADS": "4", "VLLM_RBLN_SAMPLER": "0"})
        self.assertEqual(result["accuracy"]["source"], "unmeasured")
        self.assertEqual(result["performance"]["max_model_len"], 4096)

    def test_energy_is_board_power_over_the_request(self):
        result = self.run_profile(completion)
        point = result["performance"]["grid"]["16:4"]
        self.assertEqual(result["power"]["idle_w"], 30.0)
        self.assertAlmostEqual(point["active_w"], 40.0)
        for run in point["runs"]:
            self.assertAlmostEqual(run["energy_j"], 40.0 * run["e2e_s"])
        self.assertAlmostEqual(point["energy_j"], 40.0 * point["e2e_s"])
        self.assertAlmostEqual(point["incremental_energy_j"], 10.0 * point["e2e_s"])

    def test_without_a_sensor_the_speed_is_still_measured(self):
        mobilint = Device("mobilint", "NPU", "0", "/dev/aries0", "MLA100")
        result = self.run_profile(completion, sampler=profiler.PowerSampler(mobilint))
        self.assertEqual((result["power"]["sensor"], result["power"]["idle_w"]), ("unavailable", None))
        self.assertIsNone(result["performance"]["grid"]["16:4"]["energy_j"])
        self.assertGreater(result["performance"]["grid"]["16:4"]["ttft_s"], 0)

    def test_an_unusable_stream_stops_the_measurement(self):
        broken = {
            "too few tokens": lambda body: completion(body, tokens=2),
            "no usage": lambda body: completion(body, usage=False),
            "no finish": lambda body: completion(body, finish=None),
            "cut off": lambda body: completion(body, done=False),
            "error status": lambda body: httpx.Response(500, text="failed"),
            "error in the stream": lambda body: httpx.Response(200, content=b'data: {"error": "failed"}\n\n'),
        }
        for name, handler in broken.items():
            with self.subTest(name), self.assertRaises(InferenceError):
                self.run_profile(handler)

        def refuse(body):
            raise httpx.ConnectError("refused")
        with self.assertRaises(InferenceError):
            self.run_profile(refuse)

    def test_energy_integration_needs_two_samples_inside_the_request(self):
        samples = [(0.0, 100.0), (1.0, 10.0), (2.0, 30.0), (9.0, 100.0)]
        # 0.5 s at 10 W, a ramp from 10 to 30 W, then 1 s at 30 W.
        self.assertAlmostEqual(profiler.request_energy(samples, 0.5, 2.5), 5 + 20 + 30)
        self.assertIsNone(profiler.request_energy(samples, 1.5, 1.0))


def run(first, tokens, gap, start=0.0, stall=0.0):
    """The result of stream_once for a stream with an even pace and one longer gap."""
    end = start + first + gap * (tokens - 1) + stall
    return {"ttft_s": first, "tpot_s": (end - start - first) / (tokens - 1), "e2e_s": end - start,
            "completion_tokens": tokens, "started_at": start, "gap_p50_s": gap, "gap_max_s": gap + stall,
            "first_at": start + first, "ended_at": end}


class ConcurrencyTests(unittest.TestCase):
    """Two streams share an engine; timings are made up, so the arithmetic can be checked exactly."""
    engine = SimpleNamespace(spec=engine_spec())

    def test_each_level_reports_step_time_and_power_while_all_streams_decode(self):
        active, peak, lock = [0], [], threading.Lock()

        class Sampler:
            error = None
            # Only the two samples between 0.2 s and 1.0 s count.
            samples = [(0.1, 999.0), (0.3, 40.0), (0.9, 60.0), (5.0, 999.0)]
            __enter__ = __exit__ = lambda self, *_: None

        def stream(client, engine, model, prompt, tokens, timeout):
            with lock:
                active[0] += 1
                peak.append(active[0])
            time.sleep(0.02)
            with lock:
                active[0] -= 1
            return run(0.2, tokens, 0.8 / (tokens - 1))
        with patch.object(profiler, "stream_once", side_effect=stream):
            result = profiler.measure_concurrency(None, self.engine, MODEL, (16, 5), 3, Sampler(), profiler.random.Random(1), 1)
        self.assertEqual((result["workload"], list(result["levels"])), ("16:5", ["1", "2", "3"]))
        self.assertEqual((len(peak), max(peak)), (6, 3))  # 1 + 2 + 3 requests, three of them together
        self.assertAlmostEqual(result["levels"]["2"]["step_s"], 0.2)
        self.assertEqual((result["levels"]["2"]["active_w"], result["levels"]["2"]["power_samples"]), (50.0, 2))

    def prefill(self, victim, newcomer):
        def stream(client, engine, model, prompt, tokens, timeout):
            return newcomer if len(prompt) == 1024 else victim
        with patch.object(profiler, "stream_once", side_effect=stream):
            return profiler.measure_prefill(None, self.engine, MODEL, 1024, profiler.random.Random(1), 1, delay=0)

    def test_a_stream_that_stops_during_another_prefill_means_exclusive_prefill(self):
        stopped = self.prefill(run(0.02, 512, 0.01, stall=0.09), run(0.10, 8, 0.01, start=0.5))
        self.assertTrue(stopped["exclusive"])
        self.assertAlmostEqual(stopped["overhead_s"], 0.01)  # 0.10 s to the first token, 0.09 s of it prefill
        shared = self.prefill(run(0.02, 512, 0.01, stall=0.02), run(0.10, 8, 0.01, start=0.5))
        self.assertEqual((shared["exclusive"], shared["overhead_s"]), (False, 0.0))
        missed = self.prefill(run(0.02, 4, 0.01, stall=0.09), run(0.10, 8, 0.01, start=0.5))
        self.assertEqual((missed["overlapped"], missed["exclusive"]), (False, False))

    def test_the_profile_carries_slots_and_valid_concurrency_data(self):
        measure = ProfileEngineTests()
        result = measure.run_profile(completion, slots=4, concurrency=2, concurrency_workload=(16, 8))
        performance = cost.validate_profile(result)["performance"]
        self.assertEqual((performance["slots"], list(performance["concurrency"]["levels"])), (4, ["1", "2"]))
        self.assertIn("exclusive", performance["prefill"])
        single = measure.run_profile(completion, slots=1, concurrency=1)["performance"]
        self.assertEqual(single["slots"], 1)
        self.assertNotIn("concurrency", single)
        self.assertNotIn("slots", measure.run_profile(completion)["performance"])


class PowerSensorTests(unittest.TestCase):
    def test_rebellions_card_power_units(self):
        for raw, watts in (("25400000uW", 25.4), (25400000, 25.4), ("25400 mW", 25.4), ("25.4W", 25.4)):
            rows = {"devices": [{"npu": 1, "card_power": "1W"}, {"npu": 0, "card_power": raw}]}
            with self.subTest(raw), patch.object(profiler, "rebellions_json", return_value=json.dumps(rows)):
                self.assertAlmostEqual(profiler.PowerSampler(CA22).probe(), watts)

    def test_a_request_shorter_than_the_sampling_interval_gets_no_energy(self):
        with patch.object(profiler, "rebellions_json", return_value='{"devices": [{"npu": 0, "card_power": "40W"}]}'), \
                self.assertLogs(profiler.logger, "WARNING"):
            result = ProfileEngineTests().run_profile(completion, sampler=profiler.PowerSampler(CA22, interval=60))
        self.assertIsNone(result["performance"]["grid"]["16:4"]["energy_j"])
        self.assertIsNone(result["power"]["error"])

    def test_a_failing_sensor_is_recorded_and_not_asked_again(self):
        with patch.object(profiler, "rebellions_json", side_effect=OSError("no driver")) as read:
            sampler = profiler.PowerSampler(CA22)
            self.assertIsNone(sampler.probe())
            self.assertIsNone(sampler.probe())
        read.assert_called_once()
        self.assertIn("no driver", sampler.error)


class ProfileCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name) / "profiles"
        logging.disable(logging.ERROR)
        self.addCleanup(logging.disable, logging.NOTSET)

    def command(self, *arguments, pd=False, **engine_args):
        engine = SimpleNamespace(spec=engine_spec(engine_args={"max_model_len": 4096, **engine_args}))
        plan = SimpleNamespace(model=MODEL, engines=[engine.spec],
                               profile=SimpleNamespace(pd_disaggregation=pd, runtimes={}))
        profile = {"model": MODEL, "measured": True}
        with patch.object(cli, "prepare_plan", return_value=plan), \
                patch.object(cli, "OnlineRuntime") as runtime, \
                patch.object(cli, "profile_engine", return_value=profile) as measure, \
                redirect_stdout(io.StringIO()) as printed:
            runtime.return_value.engines = [engine]
            status = cli.main(["profile", "--model", MODEL, "--output", str(self.output), *arguments])
        self.runtime, self.measure = runtime, measure
        return status, printed.getvalue()

    def test_one_file_is_written_per_engine(self):
        status, printed = self.command("--grid", "128:16,512:16", "--repeats", "2")
        self.assertEqual(status, 0)
        path = self.output / "Qwen--Qwen3-0.6B__CA22__0.json"
        self.assertEqual(json.loads(printed), {"profiles": [str(path)]})
        self.assertEqual(json.loads(path.read_text()), {"model": MODEL, "measured": True})
        self.assertEqual(self.measure.call_args.args[2], [(128, 16), (512, 16)])
        self.assertEqual(self.measure.call_args.kwargs["repeats"], 2)
        self.runtime.return_value.close.assert_called_once()

    def test_concurrency_follows_the_engine_unless_given(self):
        for arguments, engine_args, expected in (
                ([], {"max_num_seqs": 4}, (4, 4)), ([], {}, (None, None)), (["--concurrency", "off"], {"max_num_seqs": 4}, (4, None)),
                (["--concurrency", "2"], {"max_num_seqs": 4}, (4, 2)), (["--concurrency", "2"], {}, (None, 2))):
            with self.subTest(arguments=arguments, engine_args=engine_args):
                self.assertEqual(self.command(*arguments, **engine_args)[0], 0)
                options = self.measure.call_args.kwargs
                self.assertEqual((options["slots"], options["concurrency"]), expected)

    def test_a_measurement_the_engine_cannot_run_is_rejected_before_it_starts(self):
        for arguments, engine_args in ((["--concurrency", "5"], {"max_num_seqs": 4}), (["--concurrency", "0"], {}),
                                       (["--concurrency-workload", "128:1"], {}), (["--grid", "4000:128"], {}),
                                       ([], {"max_model_len": 512})):
            with self.subTest(arguments=arguments, engine_args=engine_args):
                self.assertEqual(self.command(*arguments, **engine_args)[0], 1)
                self.runtime.assert_not_called()

    def test_bad_arguments_and_pd_profiles_stop_before_an_engine_starts(self):
        for arguments, pd in ((["--grid", "128"], False), (["--grid", ""], False), (["--repeats", "0"], False),
                              (["--idle-seconds", "nan"], False), ([], True)):
            with self.subTest(arguments=arguments, pd=pd):
                self.assertEqual(self.command(*arguments, pd=pd)[0], 1)
                self.runtime.assert_not_called()


if __name__ == "__main__":
    unittest.main()
