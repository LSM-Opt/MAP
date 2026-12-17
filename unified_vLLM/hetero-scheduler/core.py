"""Device capacity filter, profile-based policies, engine models and a discrete-event simulation.

Two engine models share the policies. Without ``slots`` in its profile an engine serves one request
at a time. ``BatchEngine`` models an engine that runs several sequences at once: at most
``slots`` sequences run, a new sequence is prefilled first and (``prefill.exclusive``) stops every
running sequence meanwhile, and a decode step gets slower with the number of running sequences
and with the tokens they hold. All numbers come from the profile, so a device that behaves
differently only needs a different profile.
"""

import collections
from dataclasses import asdict, dataclass
import heapq
import math
import random
import statistics

from .selectors import RoundRobinSelector


POLICIES = ("round_robin", "least_load", "earliest_finish", "slo_energy", "live_load")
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
        """Linear interpolation between measured prompt lengths. A shorter prompt takes as long as the
        shortest measured one, since mostly the fixed cost of a step is left. With a single point a
        longer prompt takes proportionally longer.
        """
        points = self.points
        if tokens <= points[0][0]:
            return points[0][1]
        if len(points) == 1:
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

    A profile with ``slots`` describes an engine that serves several requests at once; its queue and
    speed are predicted with BatchEngine from the requests it already has. Such an engine takes any
    length up to its limit. Other engines serve one request at a time and take measured lengths
    only, or with ``snap_to_grid`` the nearest one.

    Report the first token with ``observe`` and the end with ``complete``. With ``calibrate`` the
    ratio of observed to predicted times corrects later predictions of the same engine.

    ``live_load`` takes the least occupied engine among those predicted to meet the targets of the
    new and of the running requests.
    """

    def __init__(self, profiles, policy, slo, *, snap_to_grid=False, calibrate=False):
        if policy not in POLICIES:
            raise ValueError(f"알 수 없는 정책: {policy}")
        self.profiles = profiles
        self.policy = policy
        self.slo = slo
        self.snap_to_grid = snap_to_grid
        self.calibrate = calibrate
        self.pending = {engine: [] for engine in profiles}
        self.round_robin = RoundRobinSelector()
        # Batch-server engines keep their running jobs here instead of in ``pending``.
        self.models = {engine: BatchEngine(profile) for engine, profile in profiles.items() if "slots" in profile}
        self.jobs = {engine: [] for engine in self.models}
        self.clock = {engine: None for engine in self.models}
        # Observed / predicted ratios per engine, updated when a request completes.
        self.calibration = {engine: {"samples": 0, "ttft_ratio": 1.0, "service_ratio": 1.0,
                                     "ttft_abs_error_s": 0.0, "service_abs_error_s": 0.0}
                            for engine in self.models}

    def outstanding(self, engine):
        return len(self.jobs[engine]) if engine in self.models else len(self.pending[engine])

    def _state(self, engine, now):
        """Brings the tracked jobs of a batch engine forward to ``now``."""
        last = self.clock[engine]
        if last is not None and now > last and self.jobs[engine]:
            self.jobs[engine] = self.models[engine].run(self.jobs[engine], last, until=now, hold=True)["jobs"]
        self.clock[engine] = now if last is None else max(last, now)
        return self.jobs[engine]

    def observe(self, engine, request_id, now):
        """The first token of a request was seen at ``now`` (batch-server engines only)."""
        if engine not in self.models:
            return
        for job in self._state(engine, now):
            if job["id"] == request_id and not job.get("observed"):
                # The observation replaces whatever progress the model had assumed so far.
                job.update(done=1, part=0.0, prefill_left=0.0, first_token_at=now, observed=True)

    def complete(self, engine, request_id, now=None, observed=None):
        """Removes a finished or cancelled request. ``observed`` ({"ttft_s", "service_s"}, measured
        from dispatch) updates the calibration of the engine.
        """
        if engine not in self.models:
            self.pending[engine] = [job for job in self.pending[engine] if job[0] != request_id]
            return
        if now is not None:
            self._state(engine, now)
        done = [job for job in self.jobs[engine] if job["id"] == request_id]
        self.jobs[engine] = [job for job in self.jobs[engine] if job["id"] != request_id]
        if done and observed:
            record, predicted = self.calibration[engine], done[0]["predicted"]
            record["samples"] += 1
            weight = max(0.2, 1 / record["samples"])  # plain mean for the first five, then EWMA
            for key in ("ttft", "service"):
                seen, expected = observed.get(f"{key}_s"), predicted[f"{key}_s"]
                if seen is None or expected <= 0:
                    continue
                # The ratio belongs to the model itself, not to a prediction that was already corrected.
                # A first token that mostly waited for other requests says little about its own prompt.
                if key != "ttft" or predicted["model_wait_s"] <= predicted["model_ttft_s"]:
                    record[f"{key}_ratio"] += weight * (seen / predicted[f"model_{key}_s"] - record[f"{key}_ratio"])
                record[f"{key}_abs_error_s"] += weight * (abs(seen - expected) - record[f"{key}_abs_error_s"])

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
        if self.snap_to_grid or engine in self.models:
            return nearest_grid_key(profile["grid"], request.input_tokens, request.max_tokens)
        return None

    @staticmethod
    def _violations(model, jobs, result):
        """IDs of the tracked jobs predicted to miss their own targets."""
        missed = set()
        for job in jobs:
            slo, first = job["slo"], job.get("first_token_at")
            if first is None:
                first = result["first"].get(job["id"])
                if first is not None and first - job["arrival"] + model.overhead_s > slo["ttft_s"]:
                    missed.add(job["id"])
            end = result["finish"].get(job["id"])
            if first is not None and end is not None and job["budget"] > 1 \
                    and (end - first) / (job["budget"] - 1) > slo["tpot_s"]:
                missed.add(job["id"])
        return missed

    def _batch_candidate(self, engine, request, now):
        model, jobs = self.models[engine], self._state(engine, now)
        slo = self._slo(request)
        job = {"id": request.request_id, "input": request.input_tokens, "budget": request.max_tokens,
               "done": 0, "slo": slo, "arrival": min(request.arrival_s, now), "dispatched": now}
        before, after = model.run(jobs, now), model.run(jobs + [job], now)
        first, end = after["first"][job["id"]], after["finish"][job["id"]]
        ratios = self.calibration[engine] if self.calibrate else {"ttft_ratio": 1.0, "service_ratio": 1.0}
        waited = max(0.0, now - request.arrival_s)
        wait = max(0.0, first - now - model.prefill_s(request.input_tokens))
        model_first, model_service = first - now - wait + model.overhead_s, end - now + model.overhead_s
        # The wait depends on how fast the other requests are served, not on the prompt of this one.
        to_first = wait * ratios["service_ratio"] + model_first * ratios["ttft_ratio"]
        service = model_service * ratios["service_ratio"]
        tpot = (end - first) * ratios["service_ratio"] / (request.max_tokens - 1) if request.max_tokens > 1 else 0.0
        energy = None if after["energy_j"] is None else after["energy_j"] - before["energy_j"]
        harmed = self._violations(model, jobs, after) - self._violations(model, jobs, before)
        return {"engine": engine, "queued": len(jobs), "wait_s": wait,
                "ttft_s": waited + to_first, "tpot_s": tpot, "finish_s": now + service, "service_s": service,
                "estimated_incremental_j": energy,
                "meets_slo": waited + to_first <= slo["ttft_s"] and tpot <= slo["tpot_s"],
                "model": "batch", "slots": model.slots, "harmed": len(harmed),
                "_job": {**job, "predicted": {"ttft_s": to_first, "service_s": service,
                                              "model_wait_s": wait, "model_ttft_s": model_first,
                                              "model_service_s": model_service}}}

    def candidates(self, request, now, allowed=None):
        candidates = []
        for engine, profile in self.profiles.items():
            if allowed is not None and engine not in allowed:
                continue
            key = self.capable(request, engine)
            if key is None:
                continue
            if engine in self.models:
                candidates.append(self._batch_candidate(engine, request, now))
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
            slo = self._slo(request)
            meets_slo = ttft <= slo["ttft_s"] and point["tpot_s"] <= slo["tpot_s"]
            candidates.append({"engine": engine, "queued": len(jobs), "wait_s": wait,
                               "ttft_s": ttft, "tpot_s": point["tpot_s"],
                               "finish_s": now + wait + duration, "service_s": duration,
                               "estimated_incremental_j": energy, "meets_slo": meets_slo,
                               **({"grid_key": key} if self.snap_to_grid else {})})
        return candidates

    def select(self, request, now, allowed=None, *, pressure=None):
        """``allowed`` limits this choice to a set of engine names, such as those with a free slot.
        ``pressure`` gives ``live_load`` a measured load per engine, for example the utilization of
        the board. Without it the share of occupied slots is used.
        """
        candidates = self.candidates(request, now, allowed)
        if not candidates:
            return None, [], "no_capable_profiled_engine"
        fallback = False
        if self.policy == "live_load":
            if pressure is None:
                pressure = {name: self.outstanding(name) / self.profiles[name].get("slots", 1) for name in self.profiles}
            eligible = [item for item in candidates if item["meets_slo"] and not item.get("harmed")]
            fallback = not eligible
            selected = min(eligible or candidates, key=lambda item: (
                item.get("harmed", 0) + int(not item["meets_slo"]),
                pressure[item["engine"]], item["finish_s"], item["engine"]))
        elif self.policy == "round_robin":
            selected = self.round_robin.select(candidates)
        elif self.policy == "least_load":
            selected = min(candidates, key=lambda item: (item["queued"], item["engine"]))
        elif self.policy == "earliest_finish":
            selected = min(candidates, key=lambda item: (item["finish_s"], item["engine"]))
        else:
            # A batch engine also has to keep the requests it already runs within their targets.
            eligible = [item for item in candidates if item["meets_slo"] and not item.get("harmed")]
            fallback = not eligible
            if eligible:
                measured = [item for item in eligible if item["estimated_incremental_j"] is not None]
                if measured:
                    selected = min(measured, key=lambda item: (item["estimated_incremental_j"], item["finish_s"]))
                else:
                    selected = min(eligible, key=lambda item: (item["finish_s"], item["engine"]))
            else:
                selected = min(candidates, key=lambda item: (
                    item.get("harmed", 0) + (0 if item["meets_slo"] else 1), item["finish_s"], item["engine"]))
        chosen = selected.get("_job")
        for item in candidates:
            item.pop("_job", None)
        if chosen is not None:
            self.jobs[selected["engine"]].append(chosen)
        else:
            self.pending[selected["engine"]].append((request.request_id, selected["finish_s"], selected["service_s"]))
        return selected["engine"], candidates, "no_predicted_slo_match" if fallback else "selected"


def simulate(trace, profiles, policy, slo):
    """Replays a trace on engines that serve one request at a time, in measured lengths."""
    batched = sorted(engine for engine, profile in profiles.items() if "slots" in profile)
    if batched:
        raise ValueError(f"simulate는 한 번에 한 요청만 처리하는 프로파일용입니다. simulate_serving을 쓰세요: {batched}")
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


def simulate_serving(trace, profiles, policy, slo, *, freeze_depth=0, calibrate=False):
    """One queue in front of several batch-server engines, without any device.

    A request leaves the queue when an engine it can use has room (``slots + freeze_depth``
    requests, None for no limit), in arrival order. The engines follow the same BatchEngine
    model the router predicts with, so this shows what a policy does under the model, not how
    well the model matches a device. Returns the request rows, the energy above idle and busy
    time of each engine, and the end time.
    """
    router = Router(profiles, policy, slo, calibrate=calibrate)
    missing = sorted(set(profiles) - set(router.models))
    if missing:
        raise ValueError(f"슬롯 정보(slots)가 없는 프로파일: {missing}")
    truth = {engine: [] for engine in profiles}
    usage = {engine: {"incremental_j": 0.0 if router.models[engine].extra_w is not None else None, "busy_s": 0.0}
             for engine in profiles}
    limits = {engine: math.inf if freeze_depth is None else router.models[engine].slots + freeze_depth
              for engine in profiles}
    arrivals = collections.deque(sorted(trace, key=lambda request: request.arrival_s))
    waiting, rows, clock = [], {}, 0.0
    while arrivals or any(truth.values()) or waiting:
        finishes = [min(router.models[engine].run(jobs, clock)["finish"].values())
                    for engine, jobs in truth.items() if jobs]
        target = min([arrivals[0].arrival_s] if arrivals else [math.inf], default=math.inf)
        target = min([target, *finishes])
        if not math.isfinite(target):
            break  # only requests no engine can take are left
        for engine, jobs in truth.items():
            if not jobs:
                continue
            result = router.models[engine].run(jobs, clock, until=target)
            truth[engine] = result["jobs"]
            usage[engine]["busy_s"] += target - clock
            if result["energy_j"] is not None:
                usage[engine]["incremental_j"] += result["energy_j"]
            for request_id, moment in result["first"].items():
                rows[request_id]["first_token_s"] = moment
                router.observe(engine, request_id, moment)
            for request_id, moment in result["finish"].items():
                row = rows[request_id]
                row["finish_s"] = moment
                router.complete(engine, request_id, moment, observed={
                    "ttft_s": row["first_token_s"] - row["dispatch_s"] + router.models[engine].overhead_s,
                    "service_s": moment - row["dispatch_s"] + router.models[engine].overhead_s})
        clock = max(clock, target)
        while arrivals and arrivals[0].arrival_s <= clock + EPSILON:
            request = arrivals.popleft()
            waiting.append(request)
            rows[request.request_id] = {**asdict(request), "prompt": None, "status": "queued"}
        for request in list(waiting):
            free = {engine for engine in profiles if len(truth[engine]) < limits[engine]}
            if not free:
                break
            engine, candidates, reason = router.select(request, clock, allowed=free)
            row = rows[request.request_id]
            if engine is None:
                if not any(router.capable(request, name) for name in profiles):
                    waiting.remove(request)
                    row.update(status="rejected", error=reason, engine=None, candidates=[], reason=reason)
                continue  # a later request may fit an engine this one cannot use
            waiting.remove(request)
            truth[engine].append({"id": request.request_id, "input": request.input_tokens,
                                  "budget": request.max_tokens, "done": 0})
            row.update(status="running", engine=engine, candidates=candidates, reason=reason, dispatch_s=clock)
    for request in waiting:
        rows[request.request_id].update(status="rejected", error="no_capable_profiled_engine", engine=None,
                                        candidates=[], reason="no_capable_profiled_engine")
    ordered = []
    for request in trace:
        row = rows[request.request_id]
        if row["status"] == "running":
            overhead = router.models[row["engine"]].overhead_s
            first, finish = row.pop("first_token_s"), row["finish_s"]
            row.update(status="ok", queue_s=row["dispatch_s"] - request.arrival_s,
                       ttft_s=first - request.arrival_s + overhead,
                       tpot_s=(finish - first) / (request.max_tokens - 1) if request.max_tokens > 1 else 0.0,
                       completion_tokens=request.max_tokens, e2e_s=finish - request.arrival_s + overhead)
        ordered.append(row)
    return {"rows": ordered, "engines": usage, "end_s": clock, "calibration": router.calibration}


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
