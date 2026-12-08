"""Manages the lifetime of child processes together with their vLLM EngineCore. Linux only."""

import os
from pathlib import Path
import signal
import socket
import subprocess

from .errors import PortInUseError


def child_environment(extra):
    env = dict(os.environ)
    env.update(extra)
    return env


def script_path(name):
    """Path of a file in this directory that the engine Python starts directly.

    The engine Python does not have this package installed, so the file is started by its path and
    not with -m.
    """
    return str(Path(__file__).resolve().with_name(name))


def free_port():
    # A port conflict after the release is detected from the result of starting the child process.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def bind_listener(host, port):
    """Reserves the public port before model loading and hands the same socket to uvicorn."""
    try:
        return socket.create_server((host, port))
    except OSError as exc:
        raise PortInUseError(f"{host}:{port} 바인딩 실패: {exc}", stage="serve",
                             action="주소와 포트를 확인하거나 --port를 변경하세요.") from exc


def stop_process(process):
    if process is None:
        return
    # Only processes owned by this program, started with start_new_session=True, are passed.
    for sig, timeout in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            continue
        # Clean up grandchildren left in the same group even if the parent died first.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        return
