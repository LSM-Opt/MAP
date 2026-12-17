"""Runs one upstream vLLM OpenAI server per device and tracks its ready and shutdown state."""

import asyncio
import atexit
import json
import logging
from pathlib import Path
import re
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
    """Sequences to run on this engine at once: the requested max_num_seqs, at most what the engine
    enforces. None when neither is known and the engine's own default applies.
    """
    values = [value for value in (spec.engine_args.get("max_num_seqs"), spec.effective.get("max_num_seqs"))
              if type(value) is int and value > 0]
    return min(values) if values else None


def config_report(spec, observed=None):
    """The requested engine options next to what the engine enforces and reports.

    ``effective`` is known before the start (plan.effective_limits) and ``observed`` is read from
    the running engine, which wins where both are present. A difference is not an error.
    """
    requested = {option: spec.engine_args[option] for option in ("max_num_seqs", "max_model_len", "block_size")
                 if option in spec.engine_args}
    observed = dict(observed or {})
    differences = []
    for option, wanted in requested.items():
        actual = observed.get(option, spec.effective.get(option))
        if actual is not None and actual != wanted:
            differences.append({"option": option, "requested": wanted, "engine": actual,
                                "source": "observed" if option in observed else spec.effective.get("source")})
    return {"requested": requested, "effective": dict(spec.effective), "observed": observed, "differences": differences}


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
        # Limits read back from the running engine (config_report).
        self.observed = {}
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
                            self.observed = self.read_back(response.json()["data"])
                            for item in config_report(self.spec, self.observed)["differences"]:
                                logger.warning("engine option differs logical=%s option=%s requested=%s engine=%s source=%s",
                                               self.spec.logical, *item.values())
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

    def read_back(self, models):
        """Limits the running engine reports: the context length from /v1/models and, for vllm-rbln,
        the options its log says it replaced with the compiled shape.
        """
        observed = {}
        limit = next((item.get("max_model_len") for item in models if item.get("id") == self.public_model), None)
        if type(limit) is int:
            observed["max_model_len"] = limit
        try:
            text = self.log_path.read_text(errors="replace")
        except OSError:
            return observed
        for option, pattern in (("max_num_seqs", r"scheduler_config\.max_num_seqs from \d+ to (\d+)"),
                                ("block_size", r"block_size from \d+ to (\d+)")):
            found = re.findall(r"Updating [^\n]*" + pattern, text)
            if found:
                observed[option] = int(found[-1])
        return observed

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
        """Every engine of the profile is up."""
        return not self.closed and all(engine.ready() for engine in self.engines)

    def serving(self):
        """A request can be answered: every role of the profile (full, or prefill and decode) has a
        ready engine. Independent engines keep serving when one of them fails.
        """
        if self.closed or not self.engines:
            return False
        roles = {engine.spec.role for engine in self.engines}
        return all(any(engine.ready() for engine in self.engines if engine.spec.role == role) for role in roles)

    def select(self, candidates=None):
        """Picks one ready engine of ``candidates``. By default these are all engines, or the decode
        engines of a P/D profile. An engine that is not ready is never picked.
        """
        if self.closed:
            raise InferenceError("이미 종료한 런타임입니다.", stage="readiness")
        if candidates is None:
            candidates = [engine for engine in self.engines if engine.spec.role != "prefill"]
        candidates = [engine for engine in candidates if engine.ready()]
        if not candidates:
            raise InferenceError("요청을 받을 준비된 엔진이 없습니다.", stage="readiness")
        if self.selector is not None:
            selected = self.selector.select(candidates)
            if not any(selected is engine for engine in candidates):
                raise InferenceError("정책이 후보에 없는 엔진을 선택했습니다.", stage="routing")
            return selected
        engine = candidates[self.next_engine % len(candidates)]
        self.next_engine += 1
        return engine

    def status(self):
        return {
            # ready: all engines. serving: requests are answered, perhaps by fewer devices.
            "ready": self.ready(), "serving": self.serving(),
            "unavailable": [engine.spec.logical for engine in self.engines if not engine.ready()],
            "model": self.plan.model,
            "idx": self.plan.profile.idx, "pd_disaggregation": self.plan.profile.pd_disaggregation,
            "engines": [
                {**engine_device_info(engine.spec, self.plan.profile),
                 "ready": engine.ready(), "state": engine.state,
                 "model": engine.spec.model, "load_seconds": engine.load_seconds,
                 "chat_template": engine.chat_template,
                 "config": config_report(engine.spec, engine.observed),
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
