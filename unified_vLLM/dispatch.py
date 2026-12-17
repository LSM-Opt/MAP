"""Gateway queue: a request is given to an engine at the moment that engine has room for it.

Every engine has slots, the number of sequences it runs at once. A request that finds no free slot
waits here, in arrival order, and goes to the first engine that can take it, so nothing gets stuck
behind a slow engine. ``freeze_depth`` is how many requests beyond its slots an engine may be given
in advance: 0 for none, None for no limit, which binds every request on arrival.

When several engines have room, the policy chooses:

- ``round_robin``: each in turn
- ``least_load``: the one with the fewest sequences in progress, equal ones in turn
- ``fastest_first``: one of the engines with the shortest measured time per output token. A slower
  one is used when the faster ones are full
- ``gpu_first``: a GPU, or another engine when the GPUs are full
- a policy object (policy.ProfilePolicy): the best one by predicted time or energy. One with
  ``reserve`` chooses when the request arrives, and the request then waits for that engine

Each choice is kept with its reason and, at the end of the request, with what was measured.
"""

import asyncio
import collections
from dataclasses import dataclass, field
import json
import logging
import math
import statistics
import time

from hetero_runtime.errors import UnifiedVLLMError
from hetero_runtime.online import engine_slots

logger = logging.getLogger(__name__)

POLICIES = ("round_robin", "least_load", "fastest_first", "gpu_first")
# For an engine that does not say how many sequences it runs: the usual max_num_seqs of vLLM.
DEFAULT_SLOTS = 256
# A waiting request looks at its deadline, its client and the state of the engines at least
# this often.
POLL_SECONDS = 1.0
# Finished requests kept for /scheduler/decisions.
HISTORY = 200
# The pace of an engine is the median seconds per output token of its last PACE_WINDOW requests,
# which a single slow one does not change. With fewer than PACE_MIN_SAMPLES it is unknown and the
# engine counts as fast, so that it gets measured. Engines whose pace is at most PACE_TIER times
# the best one take turns: equal boards differ a little from each other.
PACE_WINDOW = 16
PACE_MIN_SAMPLES = 8
PACE_TIER = 1.25


class DispatchError(Exception):
    """Why a request got no engine. ``code`` is the error code of the API response."""

    def __init__(self, message, code, status=503):
        super().__init__(message)
        self.code = code
        self.status = status


@dataclass
class Lease:
    """Slots of one engine, held by one request until ``Dispatcher.release``."""
    engine: object
    weight: int
    dispatched_at: float
    request: dict = field(default_factory=dict)
    decision: dict = field(default_factory=dict)
    queue_s: float = 0.0
    first_token_at: float | None = None
    released: bool = False


@dataclass(eq=False)
class _Waiter:
    candidates: list
    weight: int
    request: dict
    future: asyncio.Future
    decision: dict | None = None  # made on arrival by a policy with ``reserve``


def is_gpu(engine):
    return engine.spec.device.kind == "GPU"


def slots_of(engine):
    return engine_slots(engine.spec) or DEFAULT_SLOTS


class Dispatcher:
    def __init__(self, runtime, *, policy="round_robin", freeze_depth=0, max_queue=1024, decision_log=None):
        """``policy`` is a name of POLICIES or a policy object. ``decision_log`` is a JSONL file that
        gets one line per finished request.
        """
        # A policy object needs the length of every request (``request`` of acquire).
        self.predictor = None if isinstance(policy, str) else policy
        if self.predictor is None and policy not in POLICIES:
            raise ValueError(f"알 수 없는 배정 정책: {policy}. 사용 가능: {', '.join(POLICIES)}")
        if freeze_depth is not None and (type(freeze_depth) is not int or freeze_depth < 0):
            raise ValueError("freeze_depth는 0 이상의 정수 또는 None(상한 없음)이어야 합니다.")
        if type(max_queue) is not int or max_queue < 0:
            raise ValueError("max_queue는 0 이상의 정수여야 합니다.")
        self.runtime = runtime
        self.policy = policy if self.predictor is None else policy.name
        self.freeze_depth = freeze_depth
        self.max_queue = max_queue
        self.slots = {engine.spec.logical: slots_of(engine) for engine in runtime.engines}
        self.inflight = dict.fromkeys(self.slots, 0)
        self._paces = {logical: collections.deque(maxlen=PACE_WINDOW) for logical in self.slots}
        self.dispatched_total = 0
        self.queued_total = 0
        self.rejected = collections.Counter()
        self.recent = collections.deque(maxlen=HISTORY)
        self.decision_log = decision_log
        self._waiters = []

    def limit(self, engine):
        return math.inf if self.freeze_depth is None else self.slots[engine.spec.logical] + self.freeze_depth

    def room(self, engine):
        return self.limit(engine) - self.inflight[engine.spec.logical]

    def pace(self, logical):
        """Measured seconds per output token, or None while there are too few samples."""
        samples = self._paces[logical]
        return statistics.median(samples) if len(samples) >= PACE_MIN_SAMPLES else None

    def _reject(self, message, code, status=503):
        self.rejected[code] += 1
        return DispatchError(message, code, status)

    async def acquire(self, candidates=None, timeout=None, *, request=None, weight=1, disconnected=None):
        """Waits for room on one of ``candidates`` (default: all engines) and returns the lease.
        ``request`` describes the request for the decision record, at least its ``request_id``, and
        for a policy object (policy.ProfilePolicy.prepare).
        ``weight`` is the number of sequences the request starts. ``disconnected`` is an async
        function that tells whether the client has gone; its request then leaves the queue.
        """
        started = time.monotonic()
        deadline = math.inf if timeout is None else started + timeout
        candidates = [engine for engine in (self.runtime.engines if candidates is None else candidates)
                      if self.limit(engine) >= weight]
        if self.predictor is not None:
            candidates = self.predictor.capable(candidates, request)
            if not candidates:
                raise self._reject("이 요청의 길이를 처리할 엔진이 없습니다.", "no_capable_engine", 400)
        if not candidates:
            raise self._reject("이 요청이 만드는 시퀀스 수를 한 번에 처리할 엔진이 없습니다.", "no_capable_engine", 400)
        if not hasattr(self.predictor, "reserve"):
            return await self._queue(candidates, request or {}, weight, started, deadline, disconnected)
        while True:
            self._check_ready(candidates)
            now = time.monotonic()
            engine, decision = self.predictor.reserve([item for item in candidates if item.ready()], request, now)
            try:
                return await self._queue([engine], request, weight, started, deadline, disconnected, decision)
            except BaseException as exc:
                self.predictor.complete(engine, request["request_id"], time.monotonic(), None)
                candidates = [item for item in candidates if item is not engine]
                # The chosen engine failed while the request was waiting for it: choose another one.
                if not (isinstance(exc, DispatchError) and exc.code == "not_ready" and candidates):
                    raise

    async def _queue(self, candidates, request, weight, started, deadline, disconnected, decision=None):
        waiter = _Waiter(candidates, weight, request, asyncio.get_running_loop().create_future(), decision)
        self._waiters.append(waiter)
        self.wake()
        try:
            if not waiter.future.done():
                self._check_ready(candidates)
                if len(self._waiters) > self.max_queue:
                    raise self._reject(f"대기열이 가득 찼습니다 (max_queue={self.max_queue}).", "queue_full")
                self.queued_total += 1
                await self._wait(waiter, deadline, disconnected)
            lease = waiter.future.result()
        except BaseException:
            self._leave(waiter)
            raise
        lease.queue_s = time.monotonic() - started
        return lease

    async def _wait(self, waiter, deadline, disconnected):
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise self._reject("대기열에서 기다리는 동안 시간이 초과되었습니다.", "queue_timeout")
            done, _ = await asyncio.wait([waiter.future], timeout=min(left, POLL_SECONDS))
            if not done:
                self.wake()  # an engine may have recovered without a release
            if waiter.future.done():
                return
            self._check_ready(waiter.candidates)
            if disconnected is not None and await disconnected():
                raise self._reject("클라이언트가 대기 중에 연결을 끊었습니다.", "client_disconnected", 499)

    def _check_ready(self, candidates):
        if not any(engine.ready() for engine in candidates):
            raise self._reject("요청을 처리할 준비된 엔진이 없습니다.", "not_ready")

    def _leave(self, waiter):
        """Takes a request out of the queue. Slots it was given in the meantime go back."""
        if waiter in self._waiters:
            self._waiters.remove(waiter)
        if not waiter.future.done():
            waiter.future.cancel()
        elif not waiter.future.cancelled() and waiter.future.exception() is None:
            self.release(waiter.future.result(), status="cancelled")
        self.wake()  # an engine may have been kept for this request

    def wake(self):
        """Gives free slots to waiting requests in arrival order. Call it when an engine changed
        its state. A request whose engines are all full does not hold back a later one that can use
        another engine.
        """
        # One request may need several slots. The engine closest to having them is kept for it, or
        # later requests would take each slot as it becomes free.
        kept = set()
        for waiter in list(self._waiters):
            ready = [engine for engine in waiter.candidates if engine.ready()]
            available = [engine for engine in ready
                         if self.room(engine) >= waiter.weight and engine.spec.logical not in kept]
            if not available:
                if ready:
                    kept.add(max(ready, key=self.room).spec.logical)
                continue
            self._waiters.remove(waiter)
            try:
                waiter.future.set_result(self._bind(waiter, available))
            except DispatchError as exc:
                waiter.future.set_exception(exc)
            except UnifiedVLLMError as exc:
                waiter.future.set_exception(self._reject(str(exc), "not_ready"))
            except Exception as exc:
                logger.exception("choosing an engine failed")
                waiter.future.set_exception(self._reject(str(exc), "routing_error", 500))

    def _choose(self, available, request, now):
        """One of the engines with room, and why."""
        if self.predictor is not None:
            return self.predictor.choose(available, request, now)
        reason, details = "next_in_turn", {}
        if self.policy == "gpu_first":
            gpus = [engine for engine in available if is_gpu(engine)]
            available = gpus or available
        if self.policy in ("least_load", "gpu_first"):
            fewest = min(self.inflight[engine.spec.logical] for engine in available)
            available = [engine for engine in available if self.inflight[engine.spec.logical] == fewest]
            reason = "fewest_in_progress" if self.policy == "least_load" else "gpu_with_room" if gpus else "gpus_full"
        elif self.policy == "fastest_first":
            paces = {engine.spec.logical: self.pace(engine.spec.logical) for engine in available}
            best = min((pace for pace in paces.values() if pace is not None), default=math.inf)
            fast = [engine for engine in available
                    if paces[engine.spec.logical] is None or paces[engine.spec.logical] <= best * PACE_TIER]
            reason = "similar_pace" if len(fast) == len(available) else "fastest_with_room"
            available, details = fast, {"s_per_token": paces}
        engine = self.runtime.select(available)
        return engine, {"reason": reason, "engine": engine.spec.logical,
                        "candidates": [item.spec.logical for item in available], "inflight": dict(self.inflight), **details}

    def _bind(self, waiter, available):
        now = time.monotonic()
        if waiter.decision is None:
            engine, decision = self._choose(available, waiter.request, now)
        else:
            engine, decision = available[0], waiter.decision
        self.inflight[engine.spec.logical] += waiter.weight
        self.dispatched_total += 1
        return Lease(engine, waiter.weight, now, waiter.request, decision)

    def first_token(self, lease):
        """The first output of the request has arrived from its engine."""
        if lease.first_token_at is None:
            lease.first_token_at = time.monotonic()
            if self.predictor is not None:
                self.predictor.first_token(lease.engine, lease.request["request_id"], lease.first_token_at)

    def release(self, lease, *, completed=False, status=None, observed=None):
        """Returns the slots and records the request. ``observed`` is what was measured
        (metering.ResponseMeter.report). Safe to call twice.
        """
        if lease.released:
            return
        lease.released = True
        self.inflight[lease.engine.spec.logical] -= lease.weight
        # Only a complete request of one sequence says how fast the engine is.
        comparable = completed and lease.weight == 1 and observed is not None
        if comparable and observed.get("output_tokens"):
            self._paces[lease.engine.spec.logical].append(observed["service_s"] / observed["output_tokens"])
        if self.predictor is not None:
            if comparable and hasattr(self.predictor, "reserve"):
                # This prediction was made on arrival and includes the time in the queue.
                observed_by_policy = {key: None if observed[key] is None else observed[key] + lease.queue_s
                                      for key in ("ttft_s", "service_s")}
            else:
                observed_by_policy = observed
            self.predictor.complete(lease.engine, lease.request["request_id"], time.monotonic(),
                                    observed_by_policy if comparable else None)
        self._record({"request_id": lease.request.get("request_id"), "engine": lease.engine.spec.logical,
                      "queue_s": lease.queue_s, "completed": completed, "status": status,
                      "observed": observed, "decision": lease.decision})
        self.wake()

    def _record(self, record):
        self.recent.append(record)
        if self.decision_log is None:
            return
        try:
            with open(self.decision_log, "a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time": time.time(), "policy": self.policy, **record}, ensure_ascii=False) + "\n")
        except OSError as exc:
            logger.warning("decision log stopped: %s", exc)
            self.decision_log = None

    def status(self):
        return {"policy": self.policy, "policy_detail": None if self.predictor is None else self.predictor.describe(),
                "freeze_depth": self.freeze_depth, "max_queue": self.max_queue,
                "queue_length": len(self._waiters), "queued_total": self.queued_total,
                "dispatched_total": self.dispatched_total, "rejected": dict(self.rejected),
                "engines": {logical: {"slots": self.slots[logical], "inflight": self.inflight[logical],
                                      "s_per_token": self.pace(logical)}
                            for logical in self.slots}}
