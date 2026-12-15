"""Device capacity filter, profile-based policies and a single-slot discrete-event model."""

from dataclasses import asdict, dataclass
import heapq
import math
import random
import statistics

from .selectors import RoundRobinSelector


POLICIES = ("round_robin", "least_load", "earliest_finish", "slo_energy")


@dataclass(frozen=True)
class Request:
    request_id: str
    arrival_s: float
    input_tokens: int
    max_tokens: int
    prompt: list[int]
    workload: str
    # Per-request targets in seconds ({"ttft_s", "tpot_s"}). None uses the targets of the router.
    slo: dict | None = None


def quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def make_trace(seed, rate, count, token_pool, input_lengths, output_lengths):
    if rate <= 0 or count < 1 or not token_pool:
        raise ValueError("요청률, 요청 수, 토큰 목록은 비어 있거나 0일 수 없습니다.")
    rng = random.Random(seed)
    clock = 0.0
    combinations = [(inputs, outputs) for inputs in input_lengths for outputs in output_lengths]
    shapes = [combinations[index % len(combinations)] for index in range(count)]
    rng.shuffle(shapes)
    trace = []
    for index in range(count):
        if index:
            clock += rng.expovariate(rate)
        inputs, outputs = shapes[index]
        prompt = rng.choices(token_pool, k=inputs)
        trace.append(Request(f"seed{seed}-{index:04}", clock, inputs, outputs, prompt,
                             f"in{inputs}_out{outputs}"))
    return trace


def nearest_grid_key(grid, input_tokens, max_tokens):
    """Key of the measured point closest to (input, output) on a log scale. None for an empty grid.

    Online requests rarely have exactly a measured length, so their cost is approximated by the
    nearest measured point.
    """
    if not grid:
        return None

    def distance(key):
        inputs, outputs = (int(part) for part in key.split(":"))
        return (math.log((input_tokens + 1) / (inputs + 1)) ** 2
                + math.log((max_tokens + 1) / (outputs + 1)) ** 2, key)
    return min(grid, key=distance)


class Router:
    """Assigns each request to one engine from measured profiles. A missing target has no limit.

    A request whose length was not measured is refused, or with ``snap_to_grid`` uses the nearest
    measured length.
    """

    def __init__(self, profiles, policy, slo, *, snap_to_grid=False):
        if policy not in POLICIES:
            raise ValueError(f"알 수 없는 정책: {policy}")
        self.profiles = profiles
        self.policy = policy
        self.slo = slo
        self.snap_to_grid = snap_to_grid
        self.pending = {engine: [] for engine in profiles}
        self.round_robin = RoundRobinSelector()

    def complete(self, engine, request_id):
        self.pending[engine] = [job for job in self.pending[engine] if job[0] != request_id]

    def _slo(self, request):
        slo = request.slo if request.slo is not None else self.slo
        return {"ttft_s": slo.get("ttft_s", math.inf), "tpot_s": slo.get("tpot_s", math.inf)}

    def capable(self, request, engine):
        """Grid key to use if this engine can take the request length, else None."""
        profile = self.profiles[engine]
        if not profile.get("ready", True):
            return None
        if request.input_tokens + request.max_tokens > profile["max_model_len"]:
            return None
        key = f"{request.input_tokens}:{request.max_tokens}"
        if key in profile["grid"]:
            return key
        return nearest_grid_key(profile["grid"], request.input_tokens, request.max_tokens) if self.snap_to_grid else None

    def candidates(self, request, now, allowed=None):
        slo = self._slo(request)
        candidates = []
        for engine, profile in self.profiles.items():
            if allowed is not None and engine not in allowed:
                continue
            key = self.capable(request, engine)
            if key is None:
                continue
            point = profile["grid"][key]
            jobs = self.pending[engine]
            wait = max(0.0, jobs[0][1] - now) if jobs else 0.0
            wait += sum(job[2] for job in jobs[1:])
            ttft = wait + point["ttft_s"]
            duration = point["service_s"]
            energy = point["incremental_j"] if "incremental_j" in point else duration * profile["incremental_power_w"]
            if key != f"{request.input_tokens}:{request.max_tokens}":
                # The nearest point gives the pace and the power, the request its own output length.
                measured, duration = duration, point["ttft_s"] + point["tpot_s"] * max(request.max_tokens - 1, 0)
                energy = None if energy is None or measured <= 0 else energy * duration / measured
            meets_slo = ttft <= slo["ttft_s"] and point["tpot_s"] <= slo["tpot_s"]
            candidates.append({"engine": engine, "queued": len(jobs), "wait_s": wait,
                               "ttft_s": ttft, "tpot_s": point["tpot_s"],
                               "finish_s": now + wait + duration, "service_s": duration,
                               "estimated_incremental_j": energy, "meets_slo": meets_slo,
                               **({"grid_key": key} if self.snap_to_grid else {})})
        return candidates

    def select(self, request, now, allowed=None):
        """``allowed`` limits this choice to a set of engine names, such as those with a free slot."""
        candidates = self.candidates(request, now, allowed)
        if not candidates:
            return None, [], "no_capable_profiled_engine"
        fallback = False
        if self.policy == "round_robin":
            selected = self.round_robin.select(candidates)
        elif self.policy == "least_load":
            selected = min(candidates, key=lambda item: (item["queued"], item["engine"]))
        elif self.policy == "earliest_finish":
            selected = min(candidates, key=lambda item: (item["finish_s"], item["engine"]))
        else:
            eligible = [item for item in candidates if item["meets_slo"]]
            fallback = not eligible
            measured = [item for item in eligible if item["estimated_incremental_j"] is not None]
            if measured:
                selected = min(measured, key=lambda item: (item["estimated_incremental_j"], item["finish_s"]))
            elif eligible:
                selected = min(eligible, key=lambda item: (item["finish_s"], item["engine"]))
            else:
                selected = min(candidates, key=lambda item: (item["finish_s"], item["engine"]))
        self.pending[selected["engine"]].append((request.request_id, selected["finish_s"], selected["service_s"]))
        return selected["engine"], candidates, "no_predicted_slo_match" if fallback else "selected"


def simulate(trace, profiles, policy, slo):
    router = Router(profiles, policy, slo)
    available = {engine: 0.0 for engine in profiles}
    completions = []
    rows = []
    for request in trace:
        while completions and completions[0][0] <= request.arrival_s:
            _, engine, request_id = heapq.heappop(completions)
            router.complete(engine, request_id)
        engine, candidates, reason = router.select(request, request.arrival_s)
        row = {**asdict(request), "prompt": None, "engine": engine, "candidates": candidates, "reason": reason}
        if request.slo is None:
            del row["slo"]  # rows of traces without per-request targets keep their original keys
        if engine is None:
            rows.append({**row, "status": "rejected", "error": reason})
            continue
        point = profiles[engine]["grid"][f"{request.input_tokens}:{request.max_tokens}"]
        start = max(available[engine], request.arrival_s)
        finish = start + point["service_s"]
        available[engine] = finish
        heapq.heappush(completions, (finish, engine, request.request_id))
        rows.append({**row, "status": "ok", "queue_s": start - request.arrival_s,
                     "ttft_s": start - request.arrival_s + point["ttft_s"],
                     "tpot_s": point["tpot_s"], "completion_tokens": request.max_tokens,
                     "e2e_s": finish - request.arrival_s, "finish_s": finish})
    return rows


def summarize(rows, observation_s, slo):
    successful = [row for row in rows if row["status"] == "ok"]

    def passes(row):
        # A row carries its own targets when the request has them.
        target = slo if row.get("slo") is None else row["slo"]
        return row["ttft_s"] <= target.get("ttft_s", math.inf) and (
            row["tpot_s"] is None or row["tpot_s"] <= target.get("tpot_s", math.inf))
    passing = [row for row in successful if passes(row)]
    result = {"requests": len(rows), "successful": len(successful), "failed": len(rows) - len(successful),
              "observation_s": observation_s, "slo_fraction": len(passing) / len(rows) if rows else 0.0,
              "goodput_rps": len(passing) / observation_s if observation_s > 0 else 0.0,
              "output_tokens": sum(row.get("completion_tokens", 0) for row in successful),
              "assigned": {engine: sum(row.get("engine") == engine for row in rows)
                           for engine in sorted({row["engine"] for row in rows if row.get("engine")})}}
    for metric in ("ttft_s", "tpot_s", "e2e_s"):
        values = [row[metric] for row in successful if row.get(metric) is not None]
        for label, fraction in (("p50", 0.5), ("p99", 0.99)):
            result[f"{metric}_{label}"] = quantile(values, fraction)
    return result


def bootstrap_mean(values, seed=2026, repetitions=2000):
    rng = random.Random(seed)
    if not values:
        return {"mean": None, "ci95": [None, None], "n": 0}
    samples = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(repetitions)]
    return {"mean": statistics.mean(values), "ci95": [quantile(samples, 0.025), quantile(samples, 0.975)],
            "n": len(values), "method": "seed-level percentile bootstrap; exploratory for n=3"}
