"""Policies that predict time and energy: hetero_scheduler.Router behind the gateway queue.

Each engine is described by the cost profile measured on its board with the same model, settings
and SDK (``unified_vllm profile``). A profile of another board or build is an error, not a guess.
The output length of a request is not known when it arrives, so predictions use its ``max_tokens``.
"""

import math

from hetero_runtime.cost import match_engine_profile, to_router_profile
from hetero_runtime.errors import ConfigurationError
from hetero_runtime.plan import candidate_profiles
from hetero_scheduler import Request, Router

from .dispatch import is_gpu

PROFILE_POLICIES = ("earliest_finish", "slo_energy")


def parse_slo_class(text):
    """``NAME=TTFT_MS:TPOT_MS`` where ``-`` means no limit, for example ``chat=500:30``."""
    name, _, limits = text.partition("=")
    parts = limits.split(":")
    if not name.strip() or len(parts) != 2:
        raise ValueError(f"요청 등급은 이름=TTFT_ms:TPOT_ms 형식입니다: {text}")
    targets = {}
    for key, part in zip(("ttft_s", "tpot_s"), parts):
        if part.strip() == "-":
            continue
        value = float(part)
        if not 0 < value < math.inf:
            raise ValueError(f"시간 목표는 양수 또는 '-'입니다: {text}")
        targets[key] = value / 1000
    return name.strip(), targets


def engine_profiles(plan, slots, profiles):
    """The router profile of every engine of ``plan``. ``slots`` is what the queue gives out."""
    measured = candidate_profiles(plan.model, {spec.logical: spec.device for spec in plan.engines},
                                  plan.profile.runtimes, profiles)
    result, missing = {}, []
    for spec in plan.engines:
        found = match_engine_profile(measured[spec.logical], spec)
        if found is None:
            missing.append(f"{spec.logical}={spec.device.name}({spec.device.identifier})")
            continue
        profile = {**to_router_profile(found), "slots": slots[spec.logical]}
        limit = spec.engine_args.get("max_model_len")
        if type(limit) is int:
            profile["max_model_len"] = min(limit, profile["max_model_len"])
        result[spec.logical] = profile
    if missing:
        raise ConfigurationError(
            f"같은 보드·모델·실행 설정으로 잰 비용 프로파일이 없는 엔진: {', '.join(missing)}", stage="routing",
            action="`unified_vllm profile`로 측정하고 결과를 --cost-profiles로 지정하세요.")
    return result


class ProfilePolicy:
    """Chooses among the engines with room by predicted finish time (``earliest_finish``) or by the
    least extra energy that keeps the targets (``slo_energy``).

    ``slo`` holds the default targets in seconds and ``classes`` named ones that a request may ask
    for. ``default_max_tokens`` is the output length assumed for a request that gives none.
    """

    def __init__(self, name, profiles, *, slo=None, classes=None, default_max_tokens=256, calibrate=False):
        if name not in PROFILE_POLICIES:
            raise ValueError(f"예측 기반 정책은 {', '.join(PROFILE_POLICIES)} 중 하나입니다: {name}")
        self.name = name
        self.profiles = profiles
        self.slo = dict(slo or {})
        self.classes = dict(classes or {})
        self.default_max_tokens = default_max_tokens
        self.router = Router(profiles, name, self.slo, snap_to_grid=True, calibrate=calibrate)

    def prepare(self, request):
        """The request as the router sees it. ``request`` has ``request_id``, ``arrival``,
        ``input_tokens``, ``max_tokens`` (or None) and ``slo_class`` (or None).
        """
        tokens = request["max_tokens"]
        if tokens is None:
            # Without a limit the engine generates as long as the context allows.
            room = max(profile["max_model_len"] for profile in self.profiles.values()) - request["input_tokens"]
            tokens = max(1, min(self.default_max_tokens, room))
        slo_class = request.get("slo_class")
        return Request(request["request_id"], request["arrival"], request["input_tokens"], tokens, [], "online",
                       None if slo_class is None else self.classes[slo_class])

    def capable(self, engines, request):
        """The engines whose context is long enough."""
        prepared = self.prepare(request)
        return [engine for engine in engines if self.router.capable(prepared, engine.spec.logical) is not None]

    def choose(self, available, request, now):
        """One of ``available`` and the decision record."""
        by_name = {engine.spec.logical: engine for engine in available}
        name, candidates, reason = self.router.select(self.prepare(request), now, allowed=set(by_name))
        return by_name[name], self.decision(name, candidates, reason, request)

    @staticmethod
    def decision(name, candidates, reason, request):
        chosen = next(item for item in candidates if item["engine"] == name)
        return {"reason": reason, "engine": name, "slo_class": request.get("slo_class"),
                "input_tokens": request["input_tokens"], "max_tokens": request["max_tokens"],
                "predicted": {key: chosen[key] for key in ("ttft_s", "tpot_s", "service_s", "estimated_incremental_j")},
                "candidates": candidates}

    def first_token(self, engine, request_id, now):
        self.router.observe(engine.spec.logical, request_id, now)

    def complete(self, engine, request_id, now, observed):
        self.router.complete(engine.spec.logical, request_id, now, observed)

    def describe(self):
        return {"slo": self.slo, "classes": self.classes, "default_max_tokens": self.default_max_tokens,
                "calibrate": self.router.calibrate,
                "engines": {name: {"outstanding": self.router.outstanding(name), "calibration": self.router.calibration[name]}
                            for name in self.profiles}}


class GpuFirstPolicy(ProfilePolicy):
    """Sends a request to a GPU as long as it is predicted to meet its targets there, also if it has
    to wait for a slot, and to another engine only if the GPUs would be late.

    The engine is chosen when the request arrives (``reserve``). A request without a first-token
    target does not wait for a full engine while another one has a free slot. If no engine is
    predicted to meet the targets, the one with the earliest first token is used.
    """

    def __init__(self, profiles, **options):
        super().__init__("earliest_finish", profiles, **options)
        self.name = "gpu_first"

    def reserve(self, engines, request, now):
        """The engine for a request that has just arrived and the decision record. The request counts
        as work of that engine at once, so later predictions include it.
        """
        prepared = self.prepare(request)
        targets = self.slo if prepared.slo is None else prepared.slo
        by_name = {engine.spec.logical: engine for engine in engines}
        options = self.router.candidates(prepared, now, allowed=set(by_name))
        for item in options:
            item.pop("_job", None)

        def suitable(item):
            free = item["queued"] < self.profiles[item["engine"]]["slots"]
            return item["meets_slo"] and not item["harmed"] and (free or "ttft_s" in targets)
        fitting = [item for item in options if suitable(item)]
        gpus = [item for item in fitting if is_gpu(by_name[item["engine"]])]
        if fitting:
            reason = "gpu_within_targets" if gpus else "gpu_would_be_late"
            pick = min(gpus or fitting, key=lambda item: (item["wait_s"], item["queued"], item["ttft_s"], item["engine"]))
        else:
            reason = "no_engine_within_targets"
            pick = min(options, key=lambda item: (item["ttft_s"], item["engine"]))
        name = pick["engine"]
        self.router.select(prepared, now, allowed={name})  # enters the request into the model
        return by_name[name], self.decision(name, options, reason, request)
