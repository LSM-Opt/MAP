"""Runs one offline worker per device without changing the CUDA environment of the parent Python."""

import json
import logging
from multiprocessing.connection import Connection
from pathlib import Path
import socket
import subprocess
import tempfile
import time

from .errors import InferenceError, engine_error
from .processes import child_environment, script_path, stop_process

logger = logging.getLogger(__name__)


class OfflineEngine:
    def __init__(self, spec, startup_timeout=300, request_timeout=600):
        self.spec = spec
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.process = None
        self.connection = None
        self.state = "created"
        self.load_seconds = None
        self.chat_template = False
        self.log_path = None

    def start(self):
        self.state = "loading"
        directory = Path(tempfile.mkdtemp(prefix="unified-vllm-proto-"))
        self.log_path = directory / f"{self.spec.logical}-offline.log"
        parent_socket, child_socket = socket.socketpair()
        self.connection = Connection(parent_socket.detach())
        try:
            with self.log_path.open("w") as log:
                self.process = subprocess.Popen(
                    [self.spec.python, script_path("worker.py"), str(child_socket.fileno())],
                    env=child_environment(self.spec.env), pass_fds=(child_socket.fileno(),),
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                )
            child_socket.close()
            self.send({"model": self.spec.model, "engine_args": self.spec.engine_args})
            response = self.receive(self.startup_timeout, "load")
            self.load_seconds = response["load_seconds"]
            self.chat_template = response["chat_template"]
            self.state = "ready"
            logger.info("engine ready logical=%s role=%s load_seconds=%.3f log=%s",
                        self.spec.logical, self.spec.role, self.load_seconds, self.log_path)
        except BaseException:
            self.state = "failed"
            self.close()
            raise
        finally:
            child_socket.close()

    def send(self, request):
        self.connection.send_bytes(json.dumps(request, ensure_ascii=False).encode("utf-8"))

    def receive(self, timeout, stage):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.connection.poll(0.1):
                try:
                    response = json.loads(self.connection.recv_bytes())
                except (OSError, EOFError) as exc:
                    raise engine_error(f"worker 연결 종료. 로그: {self.log_path}", stage=stage) from exc
                if not response["ok"]:
                    raise engine_error(response["error"] + f" (로그: {self.log_path})", stage=stage)
                return response
            if self.process.poll() is not None:
                tail = self.log_path.read_text(errors="replace")[-4000:]
                raise engine_error(f"worker 종료: {tail}", stage=stage)
        # Stop the engine so that a late response after a timeout does not mix with the next
        # request.
        self.state = "failed"
        self.close()
        raise engine_error(f"{timeout}초 시간 초과. 로그: {self.log_path}", stage=stage)

    def generate(self, prompt, sampling):
        if self.state != "ready" or self.process.poll() is not None:
            raise InferenceError(f"{self.spec.logical} 엔진이 준비되지 않았습니다.", stage="inference")
        try:
            self.send({"op": "generate", "prompt": prompt, "sampling": sampling})
            return self.receive(self.request_timeout, "inference")["output"]
        except (OSError, EOFError) as exc:
            self.state = "failed"
            raise InferenceError(f"worker 연결 실패: {exc}", stage="inference") from exc

    def close(self):
        if self.connection is not None:
            try:
                self.send({"op": "close"})
                if self.process is not None:
                    self.process.wait(timeout=5)
            except (OSError, EOFError, subprocess.TimeoutExpired):
                pass
            self.connection.close()
            self.connection = None
        stop_process(self.process)
        self.process = None
        if self.state != "failed":
            self.state = "closed"
