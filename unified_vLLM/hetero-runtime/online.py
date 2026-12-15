"""Runs one upstream vLLM OpenAI server per device and tracks its ready and shutdown state."""

import asyncio
import atexit
import json
import logging
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
import time

import httpx

from .errors import InferenceError, engine_error
from .processes import child_environment, free_port, script_path, stop_process

logger = logging.getLogger(__name__)


def engine_device_info(spec, profile):
    """Returns the mapped real device together with the product name declared by the user."""
    return {
        "logical": spec.logical,
        "device": spec.device.identifier,
        "device_name": profile.devices[spec.logical].name,
        "detected_name": spec.device.name,
        "vendor": spec.device.vendor,
        "role": spec.role,
    }


def engine_slots(spec):
    """Sequences this engine runs at once: its max_num_seqs, which for CA22 defaults to the compiled
    batch size. None when the option is not set and the engine's own default applies.
    """
    value = spec.engine_args.get("max_num_seqs")
    return value if type(value) is int and value > 0 else None


def engine_cli_args(options):
    arguments = []
    for name, value in options.items():
        if value is None:
            continue
        # store_true options whose default is False in the upstream API server.
        if name == "disable_log_stats" and value is False:
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            arguments.append(flag if value else "--no-" + name.replace("_", "-"))
        elif isinstance(value, (dict, list)):
            arguments.extend([flag, json.dumps(value)])
        else:
            arguments.extend([flag, str(value)])
    return arguments


class OnlineEngine:
    def __init__(self, spec, public_model, startup_timeout):
        self.spec = spec
        self.public_model = public_model
        self.startup_timeout = startup_timeout
        self.process = None
        self.state = "created"
        self.load_seconds = None
        self.chat_template = None
        self.url = None
        self.log_path = None
        self._stop = threading.Event()
        self._process_lock = threading.Lock()
        self._health_lock = asyncio.Lock()
        # Random key used only for the internal server. Even if another server took the port, we do
        # not connect to it by mistake.
        self.headers = {"Authorization": "Bearer " + secrets.token_urlsafe(32)}

    def start(self):
        port = free_port()
        self.url = f"http://127.0.0.1:{port}"
        directory = Path(tempfile.mkdtemp(prefix="unified-vllm-proto-"))
        self.log_path = directory / f"{self.spec.logical}-online.log"
        command = [
            self.spec.python, script_path("vllm_cli.py"), "serve", self.spec.model,
            "--host", "127.0.0.1", "--port", str(port),
            "--served-model-name", self.public_model,
            "--api-key", self.headers["Authorization"].removeprefix("Bearer "),
            *engine_cli_args(self.spec.engine_args),
        ]
        self.state = "loading"
        started = time.perf_counter()
        try:
            with self._process_lock, self.log_path.open("w") as log:
                if self._stop.is_set():
                    raise InferenceError("서버 시작이 취소되었습니다.", stage="load")
                self.process = subprocess.Popen(command, env=child_environment(self.spec.env),
                                                stdout=log, stderr=subprocess.STDOUT,
                                                start_new_session=True)
            with httpx.Client(timeout=1, trust_env=False) as client:
                while time.perf_counter() - started < self.startup_timeout:
                    if self._stop.is_set():
                        raise InferenceError("서버 시작이 취소되었습니다.", stage="load")
                    if self.process.poll() is not None:
                        tail = self.log_path.read_text(errors="replace")[-6000:]
                        raise engine_error(f"vLLM 서버 시작 실패 (전체 로그: {self.log_path}): {tail}", stage="load")
                    try:
                        response = client.get(self.url + "/v1/models", headers=self.headers)
                        if response.status_code == 200 and any(
                            item["id"] == self.public_model for item in response.json()["data"]
                        ):
                            # Calls only tokenization to check the chat template of the model. No
                            # inference is run.
                            tokenized = client.post(self.url + "/tokenize", headers=self.headers,
                                                    json={"model": self.public_model, "messages": [
                                                        {"role": "user", "content": "template check"}]})
                            self.chat_template = tokenized.status_code == 200
                            logger.info("chat_template logical=%s supported=%s", self.spec.logical, self.chat_template)
                            self.load_seconds = time.perf_counter() - started
                            self.state = "ready"
                            logger.info("engine ready logical=%s role=%s load_seconds=%.3f log=%s",
                                        self.spec.logical, self.spec.role, self.load_seconds, self.log_path)
                            return
                    except (httpx.HTTPError, ValueError, KeyError):
                        pass
                    time.sleep(0.2)
            raise engine_error(f"모델 준비 {self.startup_timeout}초 시간 초과. 로그: {self.log_path}", stage="load")
        except BaseException:
            self.state = "failed"
            self.close()
            raise

    def request_stop(self):
        self._stop.set()

    def close(self):
        self.request_stop()
        with self._process_lock:
            stop_process(self.process)
            self.process = None
        if self.state != "failed":
            self.state = "closed"

    def _process_alive(self):
        process = self.process
        return process is not None and process.poll() is None

    async def check_health(self, client):
        # Concurrent /health and /status requests must not apply probe results out of order.
        async with self._health_lock:
            if self._stop.is_set() or self.state not in ("ready", "failed"):
                return
            if not self._process_alive():
                self.state = "failed"
                return
            try:
                response = await client.get(self.url + "/health", headers=self.headers, timeout=2)
                healthy = response.status_code == 200
            except httpx.HTTPError:
                healthy = False
            if not self._stop.is_set():
                self.state = "ready" if healthy and self._process_alive() else "failed"

    def ready(self):
        return self.state == "ready" and not self._stop.is_set() and self._process_alive()


class OnlineRuntime:
    def __init__(self, plan, startup_timeout=300, *, selector=None):
        self.plan = plan
        self.engines = [OnlineEngine(spec, plan.model, startup_timeout) for spec in plan.engines]
        self.next_engine = 0
        self.selector = selector
        self.completed = {spec.logical: 0 for spec in plan.engines}
        self.closed = False

    def start(self):
        atexit.register(self.close)
        try:
            for engine in self.engines:
                if self.closed:
                    raise InferenceError("서버 시작이 취소되었습니다.", stage="load")
                engine.start()
        except BaseException:
            self.close()
            raise

    def cancel_startup(self):
        # The signal handler only sets the event, and the shutdown work is left to the starting
        # thread.
        for engine in self.engines:
            engine.request_stop()

    def ready(self):
        return not self.closed and all(engine.ready() for engine in self.engines)

    def select(self):
        if not self.ready():
            raise InferenceError("모든 프로파일 엔진이 준비되어야 합니다.", stage="readiness")
        if self.plan.profile.pd_disaggregation:
            return next(engine for engine in self.engines if engine.spec.role == "decode")
        if self.selector is not None:
            selected = self.selector.select(self.engines)
            if not any(selected is engine for engine in self.engines):
                raise InferenceError("정책이 후보에 없는 엔진을 선택했습니다.", stage="routing")
            return selected
        engine = self.engines[self.next_engine % len(self.engines)]
        self.next_engine += 1
        return engine

    def status(self):
        return {
            "ready": self.ready(), "model": self.plan.model,
            "idx": self.plan.profile.idx, "pd_disaggregation": self.plan.profile.pd_disaggregation,
            "engines": [
                {**engine_device_info(engine.spec, self.plan.profile),
                 "ready": engine.ready(), "state": engine.state,
                 "model": engine.spec.model, "load_seconds": engine.load_seconds,
                 "chat_template": engine.chat_template,
                 "completed_requests": self.completed[engine.spec.logical],
                 "log_path": str(engine.log_path)}
                for engine in self.engines
            ],
        }

    def close(self):
        if self.closed:
            return
        self.closed = True
        for engine in reversed(self.engines):
            engine.close()
        atexit.unregister(self.close)
