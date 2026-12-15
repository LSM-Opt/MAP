"""Execution cost profiles: measured speed, board power and accuracy of one model on one device.

A *cost profile* is the measured record of one combination of model, device, compiled artifact and
engine options. ``performance.grid`` holds one point per ``input:output`` token count, measured one
request at a time: time to first token, time per output token, request duration and the energy of
the whole board. Idle-adjusted energy subtracts idle watts times the duration of the same request.

An engine that runs several sequences at once may also carry ``performance.concurrency`` (decode
step time and board power with 1..slots running sequences) and ``performance.prefill`` (whether a
prompt being prefilled stops the running sequences).
"""

import json
import math
from pathlib import Path

from .errors import ConfigurationError

SCHEMA_VERSION = 2  # version 1 was an unpublished draft without per-request energy
ACCURACY_SOURCES = ("reference", "artifact-validation", "unmeasured")


def _invalid(message):
    return ConfigurationError(f"비용 프로파일: {message}", stage="cost",
                              action="비용 프로파일 JSON의 형식을 확인하세요.")


def _number(value, label, *, allow_none=False, minimum=0.0):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < minimum:
        raise _invalid(f"{label}는 {minimum} 이상의 유한한 수여야 합니다.")
    return float(value)


def workload_key(input_tokens, output_tokens):
    return f"{int(input_tokens)}:{int(output_tokens)}"


def parse_workload(text):
    try:
        inputs, outputs = (int(part) for part in str(text).split(":"))
    except ValueError as exc:
        raise ConfigurationError(f"workload는 입력:출력 토큰 수입니다: {text}", stage="cost") from exc
    if inputs < 1 or outputs < 1:
        raise ConfigurationError("workload 토큰 수는 양수여야 합니다.", stage="cost")
    return inputs, outputs


def validate_profile(profile):
    if not isinstance(profile, dict) or profile.get("schema_version") != SCHEMA_VERSION:
        raise _invalid(f"schema_version {SCHEMA_VERSION} 객체가 필요합니다.")
    for key in ("model", "device", "performance", "power", "accuracy"):
        if key not in profile:
            raise _invalid(f"{key}가 없습니다.")
    device = profile["device"]
    if not isinstance(device, dict) or not all(isinstance(device.get(k), str) and device[k] for k in ("vendor", "name", "identifier")):
        raise _invalid("device에는 vendor, name, identifier가 필요합니다.")
    performance = profile["performance"]
    grid = performance.get("grid") if isinstance(performance, dict) else None
    if not isinstance(grid, dict) or not grid:
        raise _invalid("performance.grid가 비어 있습니다.")
    for key, point in grid.items():
        parse_workload(key)
        if not isinstance(point, dict):
            raise _invalid(f"grid[{key}]는 객체여야 합니다.")
        _number(point.get("ttft_s"), f"grid[{key}].ttft_s")
        _number(point.get("tpot_s"), f"grid[{key}].tpot_s")
        for field in ("e2e_s", "active_w", "energy_j", "incremental_energy_j"):
            _number(point.get(field), f"grid[{key}].{field}", allow_none=True)
    _number(performance.get("max_model_len"), "performance.max_model_len", minimum=1)
    if performance.get("slots") is not None:
        _number(performance["slots"], "performance.slots", minimum=1)
    concurrency = performance.get("concurrency")
    if concurrency is not None:
        if not isinstance(concurrency, dict) or not isinstance(concurrency.get("levels"), dict) or not concurrency["levels"]:
            raise _invalid("performance.concurrency.levels가 비어 있습니다.")
        parse_workload(concurrency.get("workload"))
        for level, row in concurrency["levels"].items():
            if not str(level).isdecimal() or int(level) < 1 or not isinstance(row, dict):
                raise _invalid("performance.concurrency.levels의 키는 동시 실행 수(양의 정수)입니다.")
            _number(row.get("step_s"), f"concurrency[{level}].step_s")
            _number(row.get("active_w"), f"concurrency[{level}].active_w", allow_none=True)
    prefill = performance.get("prefill")
    if prefill is not None:
        if not isinstance(prefill, dict) or type(prefill.get("exclusive")) is not bool:
            raise _invalid("performance.prefill.exclusive는 true/false입니다.")
        _number(prefill.get("overhead_s"), "performance.prefill.overhead_s", allow_none=True)
    power = profile["power"]
    if not isinstance(power, dict):
        raise _invalid("power는 객체여야 합니다.")
    for key in ("idle_w", "active_w"):
        _number(power.get(key), f"power.{key}", allow_none=True)
    accuracy = profile["accuracy"]
    if not isinstance(accuracy, dict) or accuracy.get("source") not in ACCURACY_SOURCES:
        raise _invalid(f"accuracy.source는 {ACCURACY_SOURCES} 중 하나입니다.")
    rate = accuracy.get("token_match_rate")
    if rate is not None and not 0 <= _number(rate, "accuracy.token_match_rate") <= 1:
        raise _invalid("token_match_rate는 0~1입니다.")
    return profile


def load_profiles(path):
    """Reads a profile file (object or list) or every *.json in a directory."""
    path = Path(path)
    files = sorted(path.glob("*.json")) if path.is_dir() else [path]
    profiles = []
    for file in files:
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise _invalid(f"읽기 실패 {file}: {exc}") from exc
        for item in data if isinstance(data, list) else [data]:
            profiles.append(validate_profile(item))
    if not profiles:
        raise _invalid(f"프로파일이 없습니다: {path}")
    return profiles
