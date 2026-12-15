"""Device capacity filter, profile-based policies, engine models and a discrete-event simulation.

Two engine models exist. The router and ``simulate`` use the single-slot one: an engine serves one
request at a time. ``BatchEngine`` models an engine that runs several sequences at once: at most
``slots`` sequences run, a new sequence is prefilled first and (``prefill.exclusive``) stops every
running sequence meanwhile, and a decode step gets slower with the number of running sequences
and with the tokens they hold. All numbers come from the profile, so a device that behaves
differently only needs a different profile.
"""

from dataclasses import asdict, dataclass
import heapq
import math
import random
import statistics

from .selectors import RoundRobinSelector


POLICIES = ("round_robin", "least_load", "earliest_finish", "slo_energy")
# Floating-point slack when a simulated segment ends exactly at a requested time.
EPSILON = 1e-9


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


def _level(table, count):
    """Value measured for ``count`` running sequences: the smallest measured level that covers it,
    else the largest one. Keys are strings because the table is stored as JSON.
    """
    levels = sorted(int(key) for key in table)
    chosen = next((level for level in levels if level >= count), levels[-1])
    return table[str(chosen)]


class BatchEngine:
    """Predicts one engine that serves up to ``slots`` sequences at once.

    Profile fields (measured by ``unified_vllm profile``; see cost.to_router_profile):
      slots                          sequences the engine runs at once (the compiled batch on CA22)
      decode.base_s[k]               decode step time with k running sequences and empty contexts
      decode.per_context_token_s     added step time per token held by the running sequences
      prefill.points [[tokens, s]]   time the engine spends on a prompt of that length
      prefill.exclusive              True if nothing decodes while a prompt is prefilled
      prefill.overhead_s             request overhead outside the engine (HTTP, tokenization)
      power.idle_w, power.active_w[k]  board power, used for energy above idle
    Missing fields fall back to the concurrency-1 grid: constant step time, prefill time equal to
    the measured TTFT, and prefill that does not block decoding.
    """

    def __init__(self, profile):
        self.slots = int(profile["slots"])
        if self.slots < 1:
            raise ValueError("slots는 1 이상이어야 합니다.")
        self.grid = profile["grid"]
        decode = profile.get("decode") or {}
        self.base_s = decode.get("base_s")
        self.per_context_token_s = float(decode.get("per_context_token_s") or 0.0)
        prefill = profile.get("prefill") or {}
        self.exclusive = bool(prefill.get("exclusive", False))
        self.overhead_s = float(prefill.get("overhead_s") or 0.0)
        points = prefill.get("points")
        if not points:
            by_input = {}
            for key, point in self.grid.items():
                by_input.setdefault(int(key.split(":")[0]), []).append(point["ttft_s"])
            points = [[tokens, statistics.median(values)] for tokens, values in by_input.items()]
        self.points = sorted((float(tokens), float(seconds)) for tokens, seconds in points)
        power = profile.get("power") or {}
        active, idle = power.get("active_w") or {}, power.get("idle_w")
        self.extra_w = None
        if idle is not None and active and all(value is not None for value in active.values()):
            self.extra_w = {key: max(float(value) - float(idle), 0.0) for key, value in active.items()}

    def prefill_s(self, tokens):
        """Linear interpolation between measured prompt lengths; proportional outside one point."""
        points = self.points
        if len(points) == 1 or tokens <= points[0][0]:
            return points[0][1] * tokens / points[0][0]
        for (left, low), (right, high) in zip(points, points[1:]):
            if tokens <= right:
                return low + (high - low) * (tokens - left) / (right - left)
        (left, low), (right, high) = points[-2], points[-1]
        return high + (high - low) * (tokens - right) / (right - left)

    def _base_s(self, running):
        if self.base_s:
            return _level(self.base_s, len(running))
        # No concurrency measurement: the slowest member sets the pace of the shared step.
        return max(self.grid[nearest_grid_key(self.grid, job["input"], job["budget"])]["tpot_s"] for job in running)

    def _extra_w(self, count):
        return None if self.extra_w is None else _level(self.extra_w, count)

    def _decode(self, running, limit, hold):
        """Advances the decoding sequences until the next one finishes or ``limit`` seconds pass.
        Returns the time used. With ``hold`` no sequence produces its last token.

        A step cut off by ``limit`` is kept as the fraction ``part`` of each job, so that advancing
        in many short pieces ends at the same time as in one run.
        """
        room = [job["budget"] - job["done"] - (1 if hold else 0) for job in running]
        movable = [(job, left) for job, left in zip(running, room) if left > 0]
        if not movable:
            return limit if math.isfinite(limit) else 0.0
        steps = min(left for _, left in movable)
        first = self._base_s(running) + self.per_context_token_s * sum(job["input"] + job["done"] for job in running)
        growth = self.per_context_token_s * len(running)  # every step adds one token to each context
        begun = min(job.get("part", 0.0) for job, _ in movable) * first

        def duration(n):
            return n * first + growth * n * (n - 1) / 2 - begun
        part, used = 0.0, duration(steps)
        if used > limit + EPSILON:
            if growth > 0:
                a, b = growth / 2, first - growth / 2
                steps = min(steps, int((-b + math.sqrt(b * b + 4 * a * (limit + begun))) / (2 * a)) + 1)
            else:
                steps = min(steps, int((limit + begun) / first) + 1)
            while steps > 0 and duration(steps) > limit + EPSILON:
                steps -= 1
            part = min(max(limit - duration(steps), 0.0) / (first + growth * steps), 1.0)
            used = limit
        for job, _ in movable:
            job["done"] += steps
            job["part"] = part
        return used

    def run(self, jobs, now, until=None, hold=False):
        """Simulates the engine from ``now``. Returns the remaining jobs, absolute first-token and
        finish times, the energy above idle and the end time.

        ``until`` stops the clock there (state tracking). ``hold`` keeps every job alive with one
        token left: the caller, not the model, decides when a real request has finished.
        """
        jobs = [dict(job) for job in jobs]
        clock, energy = now, 0.0 if self.extra_w is not None else None
        first, finish = {}, {}
        while jobs and (until is None or clock < until - EPSILON):
            limit = math.inf if until is None else until - clock
            running = jobs[:self.slots]
            decoding = [job for job in running if job["done"] > 0]
            fresh = next((job for job in running if job["done"] == 0), None)
            if fresh is not None:
                if fresh.get("prefill_left") is None:
                    fresh["prefill_left"] = self.prefill_s(fresh["input"])
                used = min(fresh["prefill_left"], limit)
                if decoding and not self.exclusive:
                    remaining = used
                    while remaining > EPSILON:
                        spent = self._decode(decoding, remaining, hold)
                        if spent <= 0:
                            break
                        remaining -= spent
                        for job in [job for job in decoding if job["done"] >= job["budget"]]:
                            finish[job["id"]] = clock + used - remaining
                            decoding.remove(job)
                            jobs.remove(job)
                active = len(decoding) + 1
                fresh["prefill_left"] -= used
                if fresh["prefill_left"] <= EPSILON:
                    fresh["prefill_left"] = 0.0
                    fresh["done"] = 1
                    fresh["first_token_at"] = first[fresh["id"]] = clock + used
                    if fresh["budget"] <= 1 and not hold:
                        finish[fresh["id"]] = clock + used
                        jobs.remove(fresh)
            else:
                active = len(running)
                used = self._decode(running, limit, hold)
                if used <= 0:
                    break
                for job in [job for job in running if job["done"] >= job["budget"]]:
                    finish[job["id"]] = clock + used
                    jobs.remove(job)
            clock += used
            if energy is not None:
                energy += used * self._extra_w(active)
        return {"jobs": jobs, "first": first, "finish": finish, "energy_j": energy,
                "end": clock if until is None else max(clock, until)}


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
