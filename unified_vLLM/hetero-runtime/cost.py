"""Execution cost profiles: measured speed, board power and accuracy of one model on one device.

A *cost profile* is the measured record of one combination of model, device, compiled artifact and
engine options, written by ``unified_vllm profile``. ``performance.grid`` holds one point per ``input:output`` token count, measured one
request at a time: time to first token, time per output token, request duration and the energy of
the whole board. Idle-adjusted energy subtracts idle watts times the duration of the same request.

An engine that runs several sequences at once may also carry ``performance.concurrency`` (decode
step time and board power with 1..slots running sequences) and ``performance.prefill`` (whether a
prompt being prefilled stops the running sequences).

``evaluate`` turns profiles into a ranked choice for a workload and a service-level objective
(SLO). A measured workload uses its own point; any other length uses the nearest one and is marked
``extrapolated``. The ranking describes one request at a time and leaves queueing to the router.
The accuracy of a compiled artifact comes from its validation on the same board.

``prepare_plan`` uses the ranking to decide which devices the automatic configuration starts.
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path

from .errors import ConfigurationError
from .processes import child_environment

OBJECTIVES = ("all", "latency", "energy", "balanced")
SCHEMA_VERSION = 2  # version 1 was an unpublished draft without per-request energy
# Engine environment variables that change measured performance. A profile records them and is
# used only for an engine started with the same values.
PERFORMANCE_ENV = ("OMP_NUM_THREADS", "VLLM_RBLN_SAMPLER")
ACCURACY_SOURCES = ("reference", "artifact-validation", "unmeasured")


def _invalid(message):
    return ConfigurationError(f"비용 프로파일: {message}", stage="cost",
                              action="unified_vllm profile이 만든 JSON인지 확인하세요.")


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


def _point(profile, inputs, outputs):
    """Exact grid point, else the nearest measured point on a log scale (marked extrapolated)."""
    grid = profile["performance"]["grid"]
    key = workload_key(inputs, outputs)
    if key in grid:
        return grid[key], False
    def distance(item):
        i, o = parse_workload(item)
        return abs(math.log(i / inputs)) + abs(math.log(o / outputs))
    return grid[min(grid, key=distance)], True


def estimate(profile, inputs, outputs):
    """Expected time and board energy of one request, with nothing else running on the engine."""
    point, extrapolated = _point(profile, inputs, outputs)
    e2e = point.get("e2e_s") if not extrapolated else None
    if e2e is None:
        e2e = point["ttft_s"] + point["tpot_s"] * max(outputs - 1, 0)
    energy, incremental = point.get("energy_j"), point.get("incremental_energy_j")
    if extrapolated:
        # The nearest point gives the power, the estimated duration the time.
        active, idle = point.get("active_w"), profile["power"].get("idle_w")
        energy = None if active is None else active * e2e
        incremental = None if active is None or idle is None else max(active - idle, 0.0) * e2e
    accuracy = profile["accuracy"]
    if accuracy["source"] == "artifact-validation" and not _same_board(
            accuracy.get("validation_board"), profile["device"]["vendor"], profile["device"]["identifier"]):
        accuracy = {"source": "unmeasured"}
    rate = accuracy.get("token_match_rate") if accuracy["source"] != "unmeasured" else None
    return {"ttft_s": point["ttft_s"], "tpot_s": point["tpot_s"], "e2e_s": e2e,
            "j_per_token": None if energy is None else energy / outputs,
            "incremental_j_per_token": None if incremental is None else incremental / outputs,
            "accuracy": rate, "accuracy_source": accuracy["source"], "extrapolated": extrapolated,
            "fits": inputs + outputs <= profile["performance"]["max_model_len"]}


def device_key(profile):
    device = profile["device"]
    return f"{device['name']}({device['identifier']})"


def evaluate(profiles, workload, *, objective="energy", slo=None, min_accuracy=None, weights=None, candidate_ids=None):
    """Ranks profiles for one workload. Returns rows and the selected device keys.

    latency : smallest e2e among SLO-meeting candidates.
    energy  : smallest incremental J/token among SLO-meeting candidates (falls back to total J/token
              when idle power is unknown, and to latency when no candidate meets the SLO).
    balanced: smallest weighted sum of e2e and J/token relative to the best candidate, plus accuracy
              loss. Energy and accuracy count only when every candidate has that measurement.
    all     : no selection; every capable candidate is kept.

    ``candidate_ids`` names the candidates when two of them could share a device key; the chosen
    one is then also returned in ``selected_logical``.
    """
    if objective not in OBJECTIVES:
        raise ConfigurationError(f"objective는 {OBJECTIVES} 중 하나입니다.", stage="cost")
    inputs, outputs = workload
    slo = slo or {}
    rows = []
    for index, profile in enumerate(profiles):
        row = {"device": device_key(profile), "vendor": profile["device"]["vendor"],
               "artifact_id": profile.get("artifact_id"), **estimate(profile, inputs, outputs)}
        if candidate_ids is not None:
            row["candidate_id"] = candidate_ids[index]
        reasons = []
        if not row["fits"]:
            reasons.append("max_model_len 초과")
        if min_accuracy is not None and (row["accuracy"] is None or row["accuracy"] < min_accuracy):
            reasons.append(f"정확도 {row['accuracy']} < {min_accuracy}")
        row["excluded"] = reasons
        row["meets_slo"] = (row["ttft_s"] <= slo.get("ttft_s", math.inf) and row["tpot_s"] <= slo.get("tpot_s", math.inf))
        rows.append(row)
    capable = [row for row in rows if not row["excluded"]]
    if not capable:
        return {"objective": objective, "workload": workload_key(*workload), "slo": slo,
                "rows": rows, "selected": [], "reason": "no_capable_device"}
    if objective == "all":
        return {"objective": objective, "workload": workload_key(*workload), "slo": slo,
                "rows": rows, "selected": [row["device"] for row in capable], "reason": "all_capable"}
    eligible = [row for row in capable if row["meets_slo"]]
    reason = "selected"
    if not eligible:
        eligible, reason, objective_used = capable, "no_slo_match_fallback_latency", "latency"
    else:
        objective_used = objective
    if objective_used == "latency":
        best = min(eligible, key=lambda row: row["e2e_s"])
    elif objective_used == "energy":
        metric = "incremental_j_per_token" if all(row["incremental_j_per_token"] is not None for row in eligible) else "j_per_token"
        measured = [row for row in eligible if row[metric] is not None]
        if not measured:
            best, reason = min(eligible, key=lambda row: row["e2e_s"]), "no_power_data_fallback_latency"
        else:
            best = min(measured, key=lambda row: (row[metric], row["e2e_s"]))
    else:
        weights = {"latency": 1.0, "energy": 1.0, "accuracy": 1.0, **(weights or {})}
        fastest = min(row["e2e_s"] for row in eligible)
        energies = [row["j_per_token"] for row in eligible]
        cheapest = None if None in energies else min(energies)
        compare_accuracy = all(row["accuracy"] is not None for row in eligible)
        for row in eligible:
            row["score"] = weights["latency"] * (row["e2e_s"] / fastest if fastest else 1.0)
            if cheapest:
                row["score"] += weights["energy"] * row["j_per_token"] / cheapest
            if compare_accuracy:
                row["score"] += weights["accuracy"] * (1.0 - row["accuracy"])
        best = min(eligible, key=lambda row: row["score"])
    result = {"objective": objective, "workload": workload_key(*workload), "slo": slo,
              "rows": rows, "selected": [best["device"]], "reason": reason}
    if candidate_ids is not None:
        result["selected_logical"] = [best["candidate_id"]]
    return result


def _token_rows(ids):
    if not isinstance(ids, list) or not ids:
        return None
    if isinstance(ids[0], int):
        ids = [ids]
    if all(isinstance(row, list) and all(type(x) is int for x in row) for row in ids):
        return ids
    return None


def _same_board(board, vendor, identifier):
    return (isinstance(board, dict) and board.get("source") == "driver-uuid"
            and board.get("vendor") == vendor and isinstance(board.get("identifier"), str)
            and board["identifier"].casefold() == identifier.casefold())


def accuracy_from_artifact(artifact, *, device=None):
    """Share of greedy tokens that equal those of the CPU model, position by position, from the
    recorded validation. Missing and extra tokens count as mismatches. With ``device``, a
    validation made on another board is returned as evidence only and the accuracy stays unmeasured.
    """
    unknown = {"source": "unmeasured", "token_match_rate": None}
    report = (artifact or {}).get("validation", {})
    cases = report.get("cases") or []
    if report.get("scope") != "device-generation" or report.get("status") not in ("passed", "failed") or not cases:
        # A build that matched a rule-free baseline on a board has that baseline's accuracy.
        chained = (artifact or {}).get("baseline_validation") or {}
        inherited = chained.get("baseline_accuracy") or {}
        if chained.get("status") == "passed" and inherited.get("source") == "artifact-validation":
            evidence = {**inherited, "via_baseline": chained.get("baseline_id"), "artifact_id": artifact.get("artifact_id")}
            board = inherited.get("validation_board")
            if device is not None and not _same_board(board, device.vendor, device.identifier):
                return {**unknown, "artifact_validation": evidence}
            return evidence
        return unknown
    matches = total = 0
    for case in cases:
        expected = _token_rows(case.get("reference_token_ids"))
        actual = _token_rows(case.get("device_token_ids"))
        if expected is None or actual is None or len(expected) != len(actual):
            return unknown
        for reference, candidate in zip(expected, actual):
            matches += sum(a == b for a, b in zip(reference, candidate))
            total += max(len(reference), len(candidate))
    if not total:
        return unknown
    errors = [case["max_abs_error"] for case in cases if case.get("max_abs_error") is not None]
    board = report.get("validation_board")
    evidence = {"source": "artifact-validation", "token_match_rate": matches / total, "compared_tokens": total,
                "matched_tokens": matches, "max_abs_score_error": max(errors) if errors else None,
                "validation_scope": report["scope"], "validation_board": board,
                "artifact_id": artifact.get("artifact_id")}
    if device is not None and not _same_board(board, device.vendor, device.identifier):
        return {**unknown, "artifact_validation": evidence}
    return evidence


def launch_environment(env):
    return {name: str(env[name]) for name in PERFORMANCE_ENV if name in (env or {})}


def new_profile(model, device, engine_args, artifact, grid, power, max_model_len, *,
                resolved_model=None, runtime_versions=None, performance=None, launch_env=None):
    """Builds a profile from a measurement. ``performance`` adds measured fields beyond the grid;
    ``launch_env`` is the engine environment the measurement ran with.
    """
    return validate_profile({
        "schema_version": SCHEMA_VERSION, "model": model, "resolved_model": resolved_model,
        "runtime_versions": runtime_versions or {}, "launch_env": launch_environment(launch_env),
        "device": {"vendor": device.vendor, "name": device.name, "identifier": device.identifier, "index": device.index},
        "artifact_id": None if artifact is None else artifact.get("artifact_id"),
        "engine_args": engine_args, "measured_at": datetime.now(timezone.utc).isoformat(),
        "concurrency": 1, "performance": {"grid": grid, "max_model_len": max_model_len, **(performance or {})},
        "power": power, "accuracy": accuracy_from_artifact(artifact, device=device),
    })


def board_profiles(profiles, model, device, artifact_id):
    """Measurements made on this board, for the requested model and build."""
    return [p for p in profiles if p["model"] == model and p.get("artifact_id") == artifact_id
            and all(p["device"][key] == getattr(device, key) for key in ("vendor", "name", "identifier"))]


def match_engine_profile(profiles, engine):
    """The latest measurement made with the settings this engine will start with, or None.

    Engine options, environment, SDK versions and, without a pinned artifact, the model path must
    all be the same: any of them can change the speed.
    """
    environment = launch_environment(child_environment(engine.env))
    candidates = [p for p in profiles if p.get("engine_args") == engine.engine_args
                  and (engine.artifact_id or p.get("resolved_model") == engine.model)
                  and p.get("runtime_versions") == engine.runtime_versions
                  and p.get("launch_env") == environment]
    return max(candidates, key=lambda p: p.get("measured_at", ""), default=None)


def fit_decode(grid, concurrency):
    """Decode step model ``base_s[k] + per_context_token_s * tokens held by the k running sequences``.

    The slope comes from the concurrency-1 grid (TPOT against the mean context of each workload) and
    each level's base from its measured step time, so the model is exact at the measured workload.
    None without a concurrency measurement.
    """
    if not concurrency:
        return None
    points = []
    for key, point in grid.items():
        inputs, outputs = parse_workload(key)
        points.append((inputs + outputs / 2, point["tpot_s"]))
    slope = 0.0
    if len({context for context, _ in points}) > 1:
        mean_x = sum(x for x, _ in points) / len(points)
        mean_y = sum(y for _, y in points) / len(points)
        slope = max(0.0, sum((x - mean_x) * (y - mean_y) for x, y in points) / sum((x - mean_x) ** 2 for x, _ in points))
    inputs, outputs = parse_workload(concurrency["workload"])
    base = {}
    for level, row in concurrency["levels"].items():
        held = int(level) * (inputs + outputs / 2)
        # A slope fitted on a few short workloads must not push a measured step below zero.
        base[str(int(level))] = max(row["step_s"] - slope * held, 0.5 * row["step_s"])
    return {"base_s": base, "per_context_token_s": slope}


def to_router_profile(profile):
    """Converts a cost profile into the hetero_scheduler.Router profile format.

    A profile of an engine with several slots also yields the batch-server fields (``slots``,
    ``decode``, ``prefill``, ``power``; see hetero_scheduler.BatchEngine). Profiles without a
    known slot count keep the single-slot format.
    """
    performance = profile["performance"]
    grid = {}
    for key in performance["grid"]:
        inputs, outputs = parse_workload(key)
        row = estimate(profile, inputs, outputs)
        joules = row["incremental_j_per_token"]
        grid[key] = {"ttft_s": row["ttft_s"], "tpot_s": row["tpot_s"], "service_s": row["e2e_s"],
                     "incremental_j": None if joules is None else joules * outputs}
    result = {"max_model_len": int(performance["max_model_len"]), "grid": grid, "ready": True}
    slots = performance.get("slots")
    if slots is None:
        requested = (profile.get("engine_args") or {}).get("max_num_seqs")
        slots = requested if type(requested) is int and requested > 0 else None
    if slots is None:
        return result
    result["slots"] = int(slots)
    concurrency, prefill = performance.get("concurrency"), performance.get("prefill") or {}
    decode = fit_decode(performance["grid"], concurrency)
    if decode is not None:
        result["decode"] = decode
    overhead = prefill.get("overhead_s") or 0.0
    by_input = {}
    for key, point in performance["grid"].items():
        by_input.setdefault(parse_workload(key)[0], []).append(point["ttft_s"])
    result["prefill"] = {
        "exclusive": bool(prefill.get("exclusive", False)), "overhead_s": overhead,
        # The engine-side part of the measured TTFT. A floor keeps a noisy overhead from erasing it.
        "points": [[tokens, max(sorted(values)[len(values) // 2] - overhead, 0.2 * sorted(values)[len(values) // 2])]
                   for tokens, values in sorted(by_input.items())]}
    power = profile["power"]
    active = {level: row.get("active_w") for level, row in (concurrency or {}).get("levels", {}).items()}
    if not active or any(value is None for value in active.values()):
        active = {"1": power.get("active_w")}
    if power.get("idle_w") is not None and all(value is not None for value in active.values()):
        result["power"] = {"idle_w": power["idle_w"], "active_w": {str(int(level)): value for level, value in active.items()}}
    return result
