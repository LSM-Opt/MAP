"""Measures cost profiles (cost.py) on the engines of a plan. Same code on every vendor.

For each engine, one at a time: board power at idle, then for every (input, output) grid point a
few sequential streamed /v1/completions requests with a fixed output length. TTFT is the first
streamed token, TPOT the mean gap of the remaining tokens, and board power is sampled in the
background during the requests. Energy is that of the board, not of the host.
"""

import json
import logging
import math
import random
import re
import statistics
import subprocess
import threading
import time

import httpx

from .cost import new_profile, workload_key
from .devices import rebellions_json
from .errors import InferenceError
from .processes import child_environment

logger = logging.getLogger(__name__)


def _read_nvidia(device):
    out = subprocess.run(["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits",
                          "-i", device.identifier], capture_output=True, text=True, timeout=5, check=True).stdout
    return float(out.strip().splitlines()[0])


def _find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for item in value.values():
            found = _find_key(item, key)
            if found is not None:
                return found
    return None


def _read_rebellions(device):
    # KMD 3.0.0 reports microwatts, for example "25400000uW". A value without a unit is taken as
    # microwatts too.
    data = json.loads(rebellions_json())
    for row in data.get("devices", []):
        if str(row.get("npu")) == str(device.index):
            raw = _find_key(row, "card_power")
            if raw is None:
                raise ValueError("card_power missing")
            text = str(raw).strip()
            match = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(uw|µw|μw|mw|w)?", text, re.I)
            if match is None:
                raise ValueError(f"unrecognized card_power: {text}")
            unit = (match[2] or "uw").lower()
            return float(match[1]) * {"w": 1, "mw": 1e-3, "uw": 1e-6, "µw": 1e-6, "μw": 1e-6}[unit]
    raise ValueError(f"rbln-smi has no device {device.index}")


SENSORS = {"nvidia": ("nvidia-smi power.draw", _read_nvidia),
           "rebellions": ("rbln-smi/rbln-stat card_power", _read_rebellions)}
# mobilint-cli has no documented board-power query, so power stays null on Mobilint boards
# (sensor=unavailable) until one is added here.


class PowerSampler:
    def __init__(self, device, interval=0.25):
        self.device = device
        self.interval = interval
        name, self.read = SENSORS.get(device.vendor, ("unavailable", None))
        self.sensor = name
        self.samples = []
        self._stop = threading.Event()
        self._thread = None
        self.error = None

    def probe(self):
        if self.read is None:
            return None
        try:
            watts = self.read(self.device)
            if not math.isfinite(watts) or watts < 0:
                raise ValueError(f"invalid power reading: {watts}")
            return watts
        except Exception as exc:  # sensor failure must not stop the profile
            self.error = f"{type(exc).__name__}: {exc}"
            self.read = None
            return None

    def _run(self):
        while not self._stop.is_set():
            started = time.perf_counter()
            value = self.probe()
            if value is not None:
                self.samples.append((time.perf_counter(), value))
            # Reading takes part of the interval: the vendor tools need 0.1 s or more.
            self._stop.wait(max(self.interval - (time.perf_counter() - started), 0.0))

    def __enter__(self):
        self.samples = []
        self._stop.clear()
        if self.read is not None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def mean(self):
        return statistics.mean(watts for _, watts in self.samples) if self.samples else None


def stream_once(client, engine, model, prompt_ids, output_tokens, timeout):
    """One request of exactly ``output_tokens`` tokens. An incomplete or uncountable stream is an error."""
    body = {"model": model, "prompt": prompt_ids, "max_tokens": output_tokens, "min_tokens": output_tokens,
            "ignore_eos": True, "temperature": 0, "stream": True, "return_token_ids": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}}
    start = time.perf_counter()
    first = last = usage = finish = None
    observed = 0
    done = False

    def invalid(message):
        return InferenceError(f"{engine.spec.logical}: 측정에 쓸 수 없는 응답입니다: {message}", stage="profile")

    with client.stream("POST", engine.url + "/v1/completions", json=body, headers=engine.headers, timeout=timeout) as response:
        if response.status_code != 200:
            raise invalid(f"HTTP {response.status_code} {response.read()[:500]!r}")
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                end = time.perf_counter()
                break
            data = json.loads(payload)
            if "error" in data or data.get("object") == "error":
                raise invalid(f"stream error {str(data)[:500]}")
            if data.get("usage") is not None:
                usage = data["usage"]
            for choice in data.get("choices", []):
                if choice.get("index", 0) != 0 or finish is not None:
                    raise invalid("unexpected completion choice")
                ids = choice.get("token_ids")
                if ids is not None:
                    count = len(ids)
                elif data.get("usage") is not None:
                    count = data["usage"]["completion_tokens"] - observed
                elif choice.get("text"):
                    raise invalid("no token IDs or per-chunk usage; token timing is unavailable")
                else:
                    count = 0
                if type(count) is not int or count < 0:
                    raise invalid("invalid token count")
                if count:
                    now = time.perf_counter()
                    if first is None:
                        if count != 1:
                            raise invalid("first chunk contains multiple tokens; use stream_interval=1")
                        first = now
                    last = now
                    observed += count
                finish = choice.get("finish_reason")
    if not done or finish not in ("stop", "length") or first is None:
        raise invalid(f"incomplete stream (finish={finish}, done={done})")
    tokens = (usage or {}).get("completion_tokens")
    if type(tokens) is not int or tokens != output_tokens or observed != tokens:
        raise invalid(f"expected {output_tokens} output tokens, received {observed}, usage={tokens}")
    if usage.get("prompt_tokens", len(prompt_ids)) != len(prompt_ids):
        raise invalid("prompt token count differs from workload")
    return {"ttft_s": first - start, "tpot_s": (last - first) / (tokens - 1) if tokens > 1 else 0.0,
            "e2e_s": end - start, "completion_tokens": tokens, "started_at": start}


def request_energy(samples, start, duration):
    """Trapezoidal board energy, holding the first/last in-request samples to the endpoints."""
    end = start + duration
    inside = [(timestamp, watts) for timestamp, watts in samples if start <= timestamp <= end]
    if len(inside) < 2:
        return None
    points = [(start, inside[0][1]), *inside, (end, inside[-1][1])]
    return math.fsum((t2 - t1) * (w1 + w2) / 2 for (t1, w1), (t2, w2) in zip(points, points[1:]))


def profile_engine(engine, model, grid, *, repeats=3, idle_seconds=5.0, timeout=600, seed=2026, artifact=None,
                   client=None, sampler=None):
    """Measures one running engine and returns its cost profile. ``grid`` lists (input, output)."""
    grid = list(grid)
    if not grid or repeats < 1 or idle_seconds < 0:
        raise ValueError("a workload grid, positive repeats and nonnegative idle time are required")
    sampler = sampler or PowerSampler(engine.spec.device)
    rng = random.Random(seed)
    own = client is None
    client = client or httpx.Client(trust_env=False)
    points = {}
    total_energy, total_wall, total_count, total_samples = 0.0, 0.0, 0, 0
    try:
        with sampler:
            time.sleep(idle_seconds)
        idle = sampler.mean()
        # The first request after a start also pays for lazy initialization, so it is not measured.
        stream_once(client, engine, model, [rng.randrange(1000, 20000) for _ in range(grid[0][0])], grid[0][1], timeout)
        for inputs, outputs in grid:
            runs = []
            with sampler:
                for _ in range(repeats):
                    prompt = [rng.randrange(1000, 20000) for _ in range(inputs)]
                    runs.append(stream_once(client, engine, model, prompt, outputs, timeout))
            samples = sampler.samples
            start = runs[0]["started_at"]
            point = {key: statistics.median(run[key] for run in runs) for key in ("ttft_s", "tpot_s", "e2e_s")}
            point.update(samples=len(runs), energy_j=None, active_w=None, incremental_energy_j=None,
                         board_power_samples=[[t - start, w] for t, w in samples], runs=[])
            energies, durations = [], [run["e2e_s"] for run in runs]
            for run in runs:
                at = run["started_at"]
                energy = request_energy(samples, at, run["e2e_s"]) if sampler.error is None else None
                point["runs"].append({"start_offset_s": at - start, "ttft_s": run["ttft_s"],
                                      "tpot_s": run["tpot_s"], "e2e_s": run["e2e_s"], "energy_j": energy})
                if energy is not None:
                    energies.append(energy)
            if len(energies) == len(runs):
                wall = sum(durations)
                point["energy_j"] = statistics.median(energies)
                point["active_w"] = sum(energies) / wall
                if idle is not None:
                    point["incremental_energy_j"] = statistics.median(
                        max(0.0, energy - idle * duration) for energy, duration in zip(energies, durations))
                total_energy += sum(energies)
                total_wall += wall
                total_count += outputs * len(runs)
            elif sampler.error is None and samples:
                logger.warning("profile %s %s:%s is too short for the power sensor, so it has no energy value; "
                               "use more output tokens", engine.spec.logical, inputs, outputs)
            total_samples += len(samples)
            points[workload_key(inputs, outputs)] = point
            logger.info("profile %s %s:%s median e2e_s=%s", engine.spec.logical, inputs, outputs, point["e2e_s"])
    except httpx.HTTPError as exc:
        raise InferenceError(f"{engine.spec.logical}: 측정 요청 실패: {type(exc).__name__}: {exc}", stage="profile") from exc
    finally:
        if own:
            client.close()
    power = {"sensor": sampler.sensor, "scope": "board", "idle_w": idle,
             "active_w": total_energy / total_wall if total_wall else None,
             "samples": total_samples, "error": sampler.error,
             "measured_j_per_token": total_energy / total_count if total_count else None,
             "integration": "per request, trapezoidal in-window samples, constant at edges; minimum 2 samples"}
    max_len = engine.spec.engine_args.get("max_model_len") or max(i + o for i, o in grid)
    return new_profile(model, engine.spec.device, engine.spec.engine_args, artifact, points, power, int(max_len),
                       resolved_model=engine.spec.model,
                       runtime_versions=engine.spec.runtime_versions,
                       launch_env=child_environment(engine.spec.env))
