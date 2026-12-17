"""Serving when one engine of a profile stops being ready while the others keep running."""

import unittest

import httpx

from hetero_runtime.errors import InferenceError

from gateway_fakes import MODEL, Engine, gateway, runtime_of

PROMPT = {"model": MODEL, "prompt": "hello"}


class RuntimeTests(unittest.TestCase):
    def test_independent_engines_serve_without_the_one_that_failed(self):
        gpu, npu0, npu1 = Engine("GPU0"), Engine("NPU0"), Engine("NPU1")
        runtime = runtime_of(gpu, npu0, npu1)
        self.assertTrue(runtime.ready() and runtime.serving())
        npu1.available = False
        self.assertEqual((runtime.ready(), runtime.serving()), (False, True))
        self.assertEqual([runtime.select().spec.logical for _ in range(4)], ["GPU0", "NPU0", "GPU0", "NPU0"])
        self.assertEqual(runtime.status()["unavailable"], ["NPU1"])
        with self.assertRaises(InferenceError) as error:
            runtime.select([npu1])
        self.assertEqual(error.exception.stage, "readiness")
        gpu.available = npu0.available = False
        self.assertFalse(runtime.serving())

    def test_a_pd_profile_needs_an_engine_for_each_role(self):
        prefill, decode = Engine("GPU0", role="prefill"), Engine("GPU1", role="decode")
        runtime = runtime_of(prefill, decode, pd=True)
        self.assertIs(runtime.select(), decode)
        self.assertIs(runtime.select([prefill]), prefill)
        prefill.available = False
        self.assertFalse(runtime.serving())

    def test_a_closed_runtime_serves_nothing(self):
        runtime = runtime_of(Engine("GPU0"))
        runtime.close()
        self.assertFalse(runtime.serving())
        with self.assertRaises(InferenceError):
            runtime.select()


class GatewayTests(unittest.TestCase):
    def test_the_remaining_engines_answer_and_status_names_the_failed_one(self):
        engines, hosts = [Engine("GPU0"), Engine("NPU0"), Engine("NPU1")], []
        runtime = runtime_of(*engines)

        def handler(request):
            hosts.append(request.url.host)
            return httpx.Response(200, json={"choices": [{"text": "ok"}]})
        with gateway(self, runtime, handler) as client:
            engines[1].available = False
            for _ in range(4):
                self.assertEqual(client.post("/v1/completions", json=PROMPT).status_code, 200)
            status = client.get("/status")
            self.assertEqual(status.status_code, 200)
            self.assertEqual([status.json()[key] for key in ("ready", "serving", "unavailable")], [False, True, ["NPU0"]])
            self.assertEqual(client.get("/v1/models").status_code, 200)
            for engine in engines:
                engine.available = False
            refused = client.post("/v1/completions", json=PROMPT)
            self.assertEqual((refused.status_code, refused.json()["error"]["code"]), (503, "not_ready"))
            self.assertEqual((client.get("/status").status_code, client.get("/v1/models").status_code), (503, 503))
        self.assertEqual(hosts, ["gpu0", "npu1", "gpu0", "npu1"])
        self.assertEqual(runtime.completed, {"GPU0": 2, "NPU0": 0, "NPU1": 2})

    def test_a_pd_profile_refuses_requests_without_its_prefill_engine(self):
        prefill, decode = Engine("GPU0", role="prefill"), Engine("GPU1", role="decode")
        with gateway(self, runtime_of(prefill, decode, pd=True), lambda request: httpx.Response(500)) as client:
            prefill.available = False
            self.assertEqual(client.post("/v1/completions", json=PROMPT).status_code, 503)


if __name__ == "__main__":
    unittest.main()
