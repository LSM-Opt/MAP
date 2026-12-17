"""The HTTP gateway in front of the queue: every path of a request must return its slot. Engines
are in-process HTTP handlers; no server or accelerator is started.
"""

import asyncio
import json
import unittest
from unittest.mock import patch

import httpx
from starlette.requests import ClientDisconnect, Request

from unified_vLLM import server
from unified_vLLM.dispatch import Dispatcher

from gateway_fakes import MODEL, REAL_CLIENT, Engine, gateway, runtime_of

PROMPT = {"model": MODEL, "prompt": "hello"}
IDLE = {"NPU0": 0, "NPU1": 0}
TRANSFER = {"do_remote_prefill": True, "remote_engine_id": "p", "remote_block_ids": [[3]]}
SSE = {"content-type": "text/event-stream"}


def boards(slots=4):
    return runtime_of(Engine("NPU0", slots), Engine("NPU1", slots))


def split():
    return runtime_of(Engine("GPU0", role="prefill"), Engine("GPU1", role="decode"), pd=True)


class GatewayTests(unittest.TestCase):
    def test_requests_alternate_and_errors_of_the_engine_are_passed_on(self):
        runtime, hosts = boards(), []

        def handler(request):
            hosts.append(request.url.host)
            return httpx.Response(422, json={"error": {"message": "invalid prompt"}})
        with gateway(self, runtime, handler) as client:
            for _ in range(2):
                response = client.post("/v1/completions", json=PROMPT)
                self.assertEqual((response.status_code, response.json()["error"]["message"]), (422, "invalid prompt"))
                self.assertGreaterEqual(float(response.headers["x-unified-vllm-queue-seconds"]), 0)
            dispatch = client.get("/status").json()["dispatch"]
            self.assertEqual(dispatch["engines"], {name: {"slots": 4, "inflight": 0, "s_per_token": None} for name in IDLE})
            self.assertEqual(dispatch["dispatched_total"], 2)
        self.assertEqual((hosts, runtime.completed), (["npu0", "npu1"], IDLE))

    def test_a_stream_is_forwarded_unchanged(self):
        runtime, expected = boards(), 'data: {"choices":[{"text":"안녕"}]}\n\ndata: [DONE]\n\n'
        with gateway(self, runtime, lambda request: httpx.Response(200, text=expected, headers=SSE)) as client:
            response = client.post("/v1/completions", json={**PROMPT, "stream": True})
            self.assertEqual((response.status_code, response.text), (200, expected))
            self.assertEqual(json.loads(response.headers["x-unified-vllm-devices"])[0]["logical"], "NPU0")
            self.assertEqual(client.app.state.dispatcher.inflight, IDLE)
        self.assertEqual(runtime.completed, {"NPU0": 1, "NPU1": 0})

    def test_a_stream_that_reports_an_error_or_has_no_end_is_not_completed(self):
        for text in ('data: {"error":{"message":"device lost"}}\n\ndata: [DONE]\n\n', 'data: {"choices":[{"text":"a"}]}\n\n'):
            runtime = boards()
            with self.subTest(text), gateway(self, runtime, lambda request: httpx.Response(200, text=text, headers=SSE)) as client:
                self.assertEqual(client.post("/v1/completions", json={**PROMPT, "stream": True}).text, text)
                self.assertEqual((client.app.state.dispatcher.inflight, runtime.completed), (IDLE, IDLE))

    def test_the_log_shows_the_measured_request(self):
        answer = {"choices": [{"text": "ok"}], "usage": {"prompt_tokens": 5, "completion_tokens": 9}}
        with gateway(self, boards(), lambda request: httpx.Response(200, json=answer)) as client:
            with self.assertLogs(server.logger, "INFO") as logs:
                client.post("/v1/completions", json=PROMPT)
        self.assertIn("prompt_tokens=5 output_tokens=9", logs.output[-1])

    def test_an_engine_that_cannot_be_reached_returns_the_slot(self):
        runtime = boards()

        def handler(request):
            raise httpx.ConnectError("refused")
        with gateway(self, runtime, handler) as client:
            response = client.post("/v1/completions", json=PROMPT)
            self.assertEqual((response.status_code, response.json()["error"]["code"]), (502, "backend_error"))
            self.assertEqual(client.app.state.dispatcher.inflight, IDLE)

    def test_a_response_that_breaks_off_returns_the_slot(self):
        class Broken(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'{"partial":'
                raise httpx.ReadError("interrupted")

            async def aclose(self):
                raise httpx.CloseError("close failed")

        runtime = boards()
        with gateway(self, runtime, lambda request: httpx.Response(200, stream=Broken())) as client:
            for stream in (False, True):
                with self.subTest(stream=stream), self.assertLogs(server.logger, "WARNING"):
                    recent = client.app.state.dispatcher.recent
                    response = client.post("/v1/completions", json={**PROMPT, "stream": stream})
                    self.assertEqual(response.status_code, 200 if stream else 502)
                    self.assertIn("backend_error", response.text)
                    self.assertEqual(client.app.state.dispatcher.inflight, IDLE)
                    self.assertEqual((recent[-1]["completed"], recent[-1]["status"]), (False, "backend_error"))
        self.assertEqual(runtime.completed, IDLE)

    def test_a_stream_that_never_starts_returns_the_slot(self):
        scope = {"type": "http", "asgi": {"spec_version": "2.4"}, "method": "POST", "path": "/v1/completions",
                 "headers": [], "query_string": b""}

        class Unread(httpx.AsyncByteStream):
            closed = False

            async def __aiter__(self):
                raise AssertionError("nobody reads this")
                yield

            async def aclose(self):
                self.closed = True

        async def scenario():
            body, app = Unread(), server.create_app(boards())

            async def receive():
                return {"type": "http.request", "body": json.dumps({**PROMPT, "stream": True}).encode()}

            async def send(message):
                raise OSError("client disconnected")
            transport = httpx.MockTransport(lambda request: httpx.Response(200, stream=body))
            async with REAL_CLIENT(transport=transport) as app.state.client:
                endpoint = next(route.endpoint for route in app.routes if route.path == scope["path"])
                reply = await endpoint(Request(scope, receive))
                self.assertEqual(app.state.dispatcher.inflight, {"NPU0": 1, "NPU1": 0})
                with self.assertRaises(ClientDisconnect):
                    await reply(scope, receive, send)
            self.assertTrue(body.closed)
            self.assertEqual(app.state.dispatcher.inflight, IDLE)
            self.assertEqual([item["status"] for item in app.state.dispatcher.recent], ["cancelled"])
        asyncio.run(scenario())

    def test_decisions_can_be_looked_up_by_request_id(self):
        seen = []

        def handler(request):
            seen.append(request.headers["x-request-id"])
            return httpx.Response(200, json={"choices": [], "usage": {"completion_tokens": 3}})
        with gateway(self, boards(), handler) as client:
            response = client.post("/v1/completions", json=PROMPT, headers={"x-request-id": "job-1"})
            self.assertEqual(json.loads(response.headers["x-unified-vllm-route"]),
                             {"policy": "round_robin", "engine": "NPU0", "reason": "next_in_turn"})
            other = client.post("/v1/completions", json=PROMPT, headers={"x-request-id": "not usable!"})
            answer = client.get("/scheduler/decisions").json()
            self.assertEqual(client.app.state.dispatcher.status()["policy"], answer["policy"])
            first, second = answer["decisions"]
        self.assertEqual((first["request_id"], first["engine"], first["status"]), ("job-1", "NPU0", 200))
        self.assertEqual(first["observed"]["output_tokens"], 3)
        self.assertNotIn("hello", json.dumps(answer))  # no request content
        self.assertEqual(seen, ["job-1", second["request_id"]])  # the engine log shows the same IDs
        self.assertRegex(other.headers["x-request-id"], "^[0-9a-f]{32}$")

    def test_equal_ids_in_progress_are_told_apart(self):
        async def scenario():
            app, both, seen = server.create_app(boards()), asyncio.Event(), []

            async def handler(request):
                seen.append(request.headers["x-request-id"])
                if len(seen) == 2:
                    both.set()
                await asyncio.wait_for(both.wait(), 5)
                return httpx.Response(200, json={})
            async with (REAL_CLIENT(transport=httpx.MockTransport(handler)) as app.state.client,
                        REAL_CLIENT(transport=httpx.ASGITransport(app), base_url="http://gateway") as client):
                await asyncio.gather(*(client.post("/v1/completions", json=PROMPT, headers={"x-request-id": "same"})
                                       for _ in range(2)))
            self.assertEqual(seen[0], "same")
            self.assertRegex(seen[1], "^same-[0-9a-f]{8}$")
        asyncio.run(scenario())

    def test_a_request_counts_for_the_sequences_it_starts(self):
        for body, path, expected in (({"prompt": "a"}, "/v1/completions", 1), ({"prompt": [1, 2, 3]}, "/v1/completions", 1),
                                     ({"prompt": ["a", "b"], "n": 2}, "/v1/completions", 4),
                                     ({"prompt": [[1], [2], [3]], "n": None}, "/v1/completions", 3),
                                     ({"messages": [{}], "n": 3}, "/v1/chat/completions", 3)):
            with self.subTest(body=body):
                self.assertEqual(server.sequence_count(body, path), expected)
        with gateway(self, boards(slots=2), lambda request: httpx.Response(200, json={})) as client:
            response = client.post("/v1/completions", json={"model": MODEL, "prompt": ["a", "b", "c"]})
            self.assertEqual((response.status_code, response.json()["error"]["code"]), (400, "no_capable_engine"))

    def test_a_full_queue_is_reported_to_the_client(self):
        runtime = boards(slots=1)
        dispatcher = Dispatcher(runtime, max_queue=0)
        dispatcher.inflight.update(NPU0=1, NPU1=1)
        with gateway(self, runtime, lambda request: httpx.Response(200, json={}), dispatcher=dispatcher) as client:
            response = client.post("/v1/completions", json=PROMPT)
            self.assertEqual((response.status_code, response.json()["error"]["code"]), (503, "queue_full"))


class DisconnectTests(unittest.IsolatedAsyncioTestCase):
    """A client that closes its connection before the engine has answered."""

    def setUp(self):
        patcher = patch.object(server, "DISCONNECT_POLL_SECONDS", 0.01)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_the_engine_request_is_cancelled_and_the_slot_returned(self):
        app, cancelled = server.create_app(boards()), asyncio.Event()

        async def handler(request):
            self.assertEqual(app.state.dispatcher.inflight, {"NPU0": 1, "NPU1": 0})
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise
        messages = iter([{"type": "http.request", "body": json.dumps(PROMPT).encode()}])

        async def receive():
            return next(messages, {"type": "http.disconnect"})
        scope = {"type": "http", "method": "POST", "path": "/v1/completions", "headers": [], "query_string": b""}
        async with REAL_CLIENT(transport=httpx.MockTransport(handler)) as app.state.client:
            endpoint = next(route.endpoint for route in app.routes if route.path == scope["path"])
            response = await asyncio.wait_for(endpoint(Request(scope, receive)), 5)
        self.assertEqual((response.status_code, cancelled.is_set()), (499, True))
        self.assertEqual(app.state.dispatcher.inflight, IDLE)
        self.assertEqual(app.state.dispatcher.recent[-1]["status"], "client_disconnected")

    async def test_an_answer_that_arrives_during_the_check_is_closed(self):
        answer, arrived = httpx.Response(200, content=b"x"), asyncio.Event()
        closed = []

        class Client:
            async def send(self, outgoing, stream):
                await arrived.wait()
                return answer

        class Leaving:
            async def is_disconnected(self):
                arrived.set()
                await asyncio.sleep(0.01)
                return True

        async def aclose():
            closed.append(True)
        with patch.object(answer, "aclose", aclose), self.assertRaises(server.ClientDisconnected):
            await server.send_unless_disconnected(Leaving(), Client(), object())
        self.assertEqual(closed, [True])

    async def test_an_answer_for_a_present_client_is_returned(self):
        class Client:
            async def send(self, outgoing, stream):
                await asyncio.sleep(0.03)
                return "response"

        class Present:
            async def is_disconnected(self):
                return False
        self.assertEqual(await server.send_unless_disconnected(Present(), Client(), object()), "response")


class SplitServingTests(unittest.TestCase):
    def test_each_stage_takes_and_returns_its_own_slot(self):
        runtime, requests = split(), []

        def handler(request):
            body = json.loads(request.content)
            requests.append(body)
            prefill = request.url.host == "gpu0"
            self.assertEqual(client.app.state.dispatcher.inflight, {"GPU0": int(prefill), "GPU1": int(not prefill)})
            return httpx.Response(200, json={"kv_transfer_params": TRANSFER} if prefill else {"choices": [{"text": "ok"}]})
        with gateway(self, runtime, handler) as client:
            response = client.post("/v1/completions", json={**PROMPT, "max_tokens": 20})
            self.assertEqual(response.status_code, 200)
            devices = json.loads(response.headers["x-unified-vllm-devices"])
            self.assertEqual([(item["logical"], item["role"]) for item in devices], [("GPU0", "prefill"), ("GPU1", "decode")])
            self.assertEqual(client.app.state.dispatcher.inflight, {"GPU0": 0, "GPU1": 0})
        self.assertEqual((requests[0]["max_tokens"], requests[1]["max_tokens"]), (1, 20))
        self.assertEqual((requests[1]["kv_transfer_params"], runtime.completed), (TRANSFER, {"GPU0": 1, "GPU1": 1}))

    def test_a_failed_prefill_ends_the_request_and_its_progress(self):
        answers = {"no transfer": (httpx.Response(200, json={"choices": []}), 400),
                   "engine error": (httpx.Response(500, json={"error": {}}), 500),
                   "not JSON": (httpx.Response(200, text="x"), 502)}
        for number, (label, (answer, status)) in enumerate(answers.items()):
            request_id = f"{number:032x}"
            with self.subTest(label), gateway(self, split(), lambda request: answer) as client:
                response = client.post("/v1/completions", json=PROMPT, headers={"x-unified-vllm-request-id": request_id})
                self.assertEqual(response.status_code, status)
                self.assertEqual(client.app.state.dispatcher.inflight, {"GPU0": 0, "GPU1": 0})
                self.assertTrue(client.get(f"/requests/{request_id}/progress").json()["done"])


if __name__ == "__main__":
    unittest.main()
