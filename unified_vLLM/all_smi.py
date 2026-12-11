"""`unified_vllm all-smi`: the all-smi live device view.

Runs the all-smi built by tools/all-smi-npu/build.sh (all-smi 0.28.1 plus per-board NPU rows and
panels) when it exists, otherwise an all-smi on PATH. ALLSMI_BIN names another executable.
Every argument after `all-smi` is passed through unchanged.
"""

import os
from pathlib import Path
import shutil
import sys

PATCHED = Path(__file__).resolve().parents[1] / "tools/all-smi-npu/all-smi"


def executable():
    configured = os.environ.get("ALLSMI_BIN")
    if configured:
        return configured
    if PATCHED.is_file() and os.access(PATCHED, os.X_OK):
        return str(PATCHED)
    installed = shutil.which("all-smi")
    if installed:
        return installed
    raise FileNotFoundError(
        "all-smi 실행 파일이 없습니다. tools/all-smi-npu/build.sh로 빌드하거나 PATH 또는 ALLSMI_BIN에 지정하세요.")


def run(argv):
    try:
        binary = executable()
        # Replace this process so all-smi owns the terminal and its signals.
        os.execv(binary, [binary, *argv])
    except OSError as exc:
        sys.exit(f"unified_vllm all-smi: {exc}")
