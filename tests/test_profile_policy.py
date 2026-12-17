"""Routing by prediction: cost profile, router and gateway queue together. The profiles are made up
and the engines are in-process HTTP handlers.
"""

import json
import time
import unittest

import httpx

from hetero_runtime.errors import ConfigurationError
from unified_vLLM.dispatch import Dispatcher, DispatchError
from unified_vLLM.policy import ProfilePolicy, engine_profiles, parse_slo_class

from gateway_fakes import MODEL, Engine, gateway, measured, runtime_of


def two_boards(**options):
    return runtime_of(Engine("NPU0", **options), Engine("NPU1", **options))


def policy_for(runtime, name="slo_energy", **options):
    slots = {engine.spec.logical: engine.spec.engine_args["max_num_seqs"] for engine in runtime.engines}
    profiles = engine_profiles(runtime.plan, slots, [measured(engine) for engine in runtime.engines])
    return ProfilePolicy(name, profiles, **options)


def request(name, inputs=100, outputs=101, slo_class=None):
    return {"request_id": name, "arrival": time.monotonic(), "input_tokens": inputs, "max_tokens": outputs, "slo_class": slo_class}


class SloClassTests(unittest.TestCase):
    def test_a_class_has_a_name_and_two_targets(self):
        self.assertEqual(parse_slo_class("chat=500:30"), ("chat", {"ttft_s": 0.5, "tpot_s": 0.03}))
        self.assertEqual(parse_slo_class("batch=-:-"), ("batch", {}))
        for text in ("x", "x=1", "x=0:1", "=1:1", "x=a:b", "x=nan:1", "x=1:inf"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_slo_class(text)


class EngineProfileTests(unittest.TestCase):
    def test_each_engine_needs_a_profile_of_its_own_board_and_settings(self):
        runtime = two_boards()
        first, second = (measured(engine) for engine in runtime.engines)
        slots = {"NPU0": 4, "NPU1": 2}
        self.assertEqual({name: profile["slots"] for name, profile in engine_profiles(runtime.plan, slots, [first, second]).items()}, slots)
        with self.assertRaisesRegex(ConfigurationError, "엔진: NPU1"):
            engine_profiles(runtime.plan, slots, [first])
        second["engine_args"] = {"max_num_seqs": 1}
        with self.assertRaisesRegex(ConfigurationError, "엔진: NPU1"):
            engine_profiles(runtime.plan, slots, [first, second])

    def test_the_context_limit_of_the_engine_counts(self):
        runtime = two_boards(engine_args={"max_num_seqs": 4, "max_model_len": 2048})
        policy = policy_for(runtime)
        for inputs, outputs, number in ((2000, 48, 2), (2000, 49, 0), (2000, None, 2), (2048, None, 0)):
            with self.subTest(inputs=inputs, outputs=outputs):
                # Without max_tokens the request may use what the context leaves.
                self.assertEqual(len(policy.capable(runtime.engines, request("a", inputs, outputs))), number)

    def test_other_policies_are_refused(self):
        with self.assertRaises(ValueError):
            ProfilePolicy("round_robin", {})


class QueueTests(unittest.IsolatedAsyncioTestCase):
    async def engine_of(self, queue, *arguments):
        return (await queue.acquire(request=request(*arguments))).engine.spec.logical

    async def test_the_energy_policy_fills_one_board_until_a_class_would_miss_its_target(self):
        runtime = two_boards()
        policy = policy_for(runtime, classes=dict(map(parse_slo_class, ("chat=500:12", "batch=-:-"))))
        queue = Dispatcher(runtime, policy=policy)
        self.assertEqual([await self.engine_of(queue, f"b{index}", 100, 101, "batch") for index in range(2)], ["NPU0"] * 2)
        # A third stream on NPU0 would slow the chat request to 15 ms per token.
        self.assertEqual(await self.engine_of(queue, "c", 100, 101, "chat"), "NPU1")

    async def test_the_fastest_finish_wins(self):
        runtime = two_boards()
        profiles = engine_profiles(runtime.plan, {"NPU0": 4, "NPU1": 4},
                                   [measured(runtime.engines[0], tpot=0.02, full=0.04), measured(runtime.engines[1])])
        queue = Dispatcher(runtime, policy=ProfilePolicy("earliest_finish", profiles))
        self.assertEqual(await self.engine_of(queue, "a"), "NPU1")

    async def test_the_prediction_follows_the_queue(self):
        runtime = two_boards()
        policy = policy_for(runtime)
        queue = Dispatcher(runtime, policy=policy)
        leases = [await queue.acquire(request=request(f"r{index}")) for index in range(5)]
        self.assertEqual([lease.engine.spec.logical for lease in leases], ["NPU0"] * 4 + ["NPU1"])  # NPU0 is full
        self.assertEqual(leases[0].decision["predicted"].keys(), {"ttft_s", "tpot_s", "service_s", "estimated_incremental_j"})
        queue.first_token(leases[0])
        queue.release(leases[0], completed=True, observed={"ttft_s": 0.06, "service_s": 2.0})
        queue.release(leases[1], observed={"ttft_s": 9.0, "service_s": 9.0})  # cancelled: says nothing about the speed
        state = policy.describe()["engines"]["NPU0"]
        self.assertEqual((state["outstanding"], state["calibration"]["samples"]), (2, 1))
        self.assertAlmostEqual(state["calibration"]["ttft_ratio"], 0.06 / 0.03)
        json.dumps(queue.status(), allow_nan=False)
        json.dumps(list(queue.recent), allow_nan=False)

    async def test_a_request_too_long_for_every_engine_is_refused(self):
        runtime = two_boards()
        queue = Dispatcher(runtime, policy=policy_for(runtime))
        with self.assertRaises(DispatchError) as error:
            await queue.acquire(request=request("long", 8192, 1))
        self.assertEqual((error.exception.code, error.exception.status), ("no_capable_engine", 400))


class GatewayTests(unittest.TestCase):
    def test_a_response_tells_the_prediction_and_the_counted_input(self):
        runtime, tokenized = two_boards(), []

        def handler(request):
            body = json.loads(request.content)
            if request.url.path == "/tokenize":
                tokenized.append(body)
                return httpx.Response(200, json={"count": 7})
            return httpx.Response(200, json={"choices": [{"text": "ok"}], "usage": {"completion_tokens": 3}})
        policy = policy_for(runtime, classes=dict([parse_slo_class("chat=500:30")]))
        with gateway(self, runtime, handler, dispatcher=Dispatcher(runtime, policy=policy)) as client:
            def post(path="completions", headers=None, **body):
                return client.post(f"/v1/{path}", json={"model": MODEL, "max_tokens": 8, **body}, headers=headers)
            given = post(prompt=list(range(500)), headers={"x-unified-vllm-slo-class": "chat"})
            self.assertEqual(given.headers["x-unified-vllm-input-tokens"], "500:token_ids")
            route = json.loads(given.headers["x-unified-vllm-route"])
            self.assertEqual([route[key] for key in ("policy", "engine", "reason", "slo_class")],
                             ["slo_energy", "NPU0", "selected", "chat"])
            self.assertGreater(route["predicted"]["service_s"], route["predicted"]["ttft_s"])
            self.assertEqual(post(prompt=[[1, 2], [3]]).headers["x-unified-vllm-input-tokens"], "2:token_ids")
            self.assertEqual(post(prompt=["a", "b"]).headers["x-unified-vllm-input-tokens"], "7:tokenize")
            messages = [{"role": "user", "content": "hi"}]
            self.assertEqual(post("chat/completions", messages=messages).headers["x-unified-vllm-input-tokens"], "7:tokenize")
            self.assertEqual([body.get("prompt", body.get("messages")) for body in tokenized], ["a", "b", messages])
            for error, response in (("unknown_slo_class", post(prompt="a", headers={"x-unified-vllm-slo-class": "other"})),
                                    ("invalid_request_error", post(prompt="a", max_tokens=0)),
                                    ("no_capable_engine", post(prompt="a", max_tokens=8192))):
                with self.subTest(error):
                    self.assertEqual((response.status_code, response.json()["error"]["code"]), (400, error))
            status = client.get("/status").json()["dispatch"]
            self.assertEqual(status["engines"], {name: {"slots": 4, "inflight": 0} for name in ("NPU0", "NPU1")})
            # The requests with two prompts are not comparable with a prediction for one sequence.
            self.assertEqual(status["policy_detail"]["engines"]["NPU0"]["calibration"]["samples"], 2)

    def test_the_input_is_estimated_when_the_engine_cannot_count_it(self):
        runtime = two_boards()

        def handler(request):
            return httpx.Response(500 if request.url.path == "/tokenize" else 200, json={})
        with gateway(self, runtime, handler, dispatcher=Dispatcher(runtime, policy=policy_for(runtime))) as client, \
                self.assertLogs("unified_vLLM.server", "WARNING"):
            response = client.post("/v1/completions", json={"model": MODEL, "prompt": "x" * 40, "max_tokens": 8})
        self.assertEqual(response.headers["x-unified-vllm-input-tokens"], "10:characters")


if __name__ == "__main__":
    unittest.main()
