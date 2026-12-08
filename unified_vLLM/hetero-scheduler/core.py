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


class Router:
    def __init__(self, profiles, policy, slo):
        if policy not in POLICIES:
            raise ValueError(f"알 수 없는 정책: {policy}")
        self.profiles = profiles
        self.policy = policy
        self.slo = slo
        self.pending = {engine: [] for engine in profiles}
        self.round_robin = RoundRobinSelector()

    def complete(self, engine, request_id):
        self.pending[engine] = [job for job in self.pending[engine] if job[0] != request_id]

    def candidates(self, request, now):
        candidates = []
        for engine, profile in self.profiles.items():
            if not profile.get("ready", True):
                continue
            if request.input_tokens + request.max_tokens > profile["max_model_len"]:
                continue
            key = f"{request.input_tokens}:{request.max_tokens}"
            if key not in profile["grid"]:
                continue
            point = profile["grid"][key]
            jobs = self.pending[engine]
            wait = max(0.0, jobs[0][1] - now) if jobs else 0.0
            wait += sum(job[2] for job in jobs[1:])
            ttft = wait + point["ttft_s"]
            duration = point["service_s"]
            energy = duration * profile["incremental_power_w"]
            meets_slo = ttft <= self.slo["ttft_s"] and point["tpot_s"] <= self.slo["tpot_s"]
            candidates.append({"engine": engine, "queued": len(jobs), "wait_s": wait,
                               "ttft_s": ttft, "tpot_s": point["tpot_s"],
                               "finish_s": now + wait + duration, "service_s": duration,
                               "estimated_incremental_j": energy, "meets_slo": meets_slo})
        return candidates

    def select(self, request, now):
        candidates = self.candidates(request, now)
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
            if eligible:
                selected = min(eligible, key=lambda item: (item["estimated_incremental_j"], item["finish_s"]))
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
    passing = [row for row in successful if row["ttft_s"] <= slo["ttft_s"] and
               (row["tpot_s"] is None or row["tpot_s"] <= slo["tpot_s"])]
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
