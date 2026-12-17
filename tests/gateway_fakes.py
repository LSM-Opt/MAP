"""Engines and runtimes for the gateway tests: the real OnlineRuntime with engines that answer
through an in-process HTTP handler. No server or accelerator is started.
"""

from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx

from hetero_runtime.online import OnlineRuntime
from hetero_scheduler import RoundRobinSelector
from unified_vLLM import server

MODEL = "Qwen/Qwen3-0.6B"
REAL_CLIENT = httpx.AsyncClient


class Engine:
    def __init__(self, logical, slots=4, role="full", **spec):
        vendor, kind = ("nvidia", "GPU") if logical.startswith("GPU") else ("rebellions", "NPU")
        device = SimpleNamespace(vendor=vendor, kind=kind, index=logical[3:], identifier=f"id-{logical}", name=kind)
        self.spec = SimpleNamespace(**{
            "logical": logical, "role": role, "device": device, "model": "/compiled", "artifact_id": None,
            "engine_args": {} if slots is None else {"max_num_seqs": slots}, "effective": {}, "env": {},
            "runtime_versions": {}, **spec})
        self.url, self.headers, self.public_model = "http://" + logical.lower(), {}, MODEL
        self.state, self.available = "ready", True
        self.load_seconds = self.chat_template = self.log_path = None
        self.observed = {}

    def start(self):
        pass

    def close(self):
        pass

    def ready(self):
        return self.available

    async def check_health(self, client):
        pass


def runtime_of(*engines, pd=False):
    profile = SimpleNamespace(pd_disaggregation=pd, idx=0, runtimes={},
                              devices={engine.spec.logical: SimpleNamespace(name="device") for engine in engines})
    runtime = OnlineRuntime(SimpleNamespace(model=MODEL, engines=[], profile=profile), selector=RoundRobinSelector())
    runtime.engines = list(engines)
    runtime.completed = {engine.spec.logical: 0 for engine in engines}
    return runtime


def gateway(test, runtime, handler, *arguments, **options):
    """A client of the gateway whose engines answer with ``handler``, until the end of ``test``."""
    patcher = patch.object(server.httpx, "AsyncClient",
                           lambda **kwargs: REAL_CLIENT(transport=httpx.MockTransport(handler), **kwargs))
    patcher.start()
    test.addCleanup(patcher.stop)
    return TestClient(server.create_app(runtime, *arguments, **options))
