"""User interface: configuration -> discovery/mapping -> all engines ready -> generate -> close."""

import atexit
import logging
import math
import threading
import time

from hetero_scheduler import RoundRobinSelector

from hetero_runtime.config import AUTO
from hetero_runtime.errors import InferenceError
from hetero_runtime.offline import OfflineEngine
from .outputs import CompletionOutput, RequestOutput, SamplingParams
from .pd import producer_transfer, validate_transfer
from hetero_runtime.plan import prepare_plan

logger = logging.getLogger(__name__)


class LLM:
    def __init__(self, model, config=None, idx=AUTO, *,
                 engine_options=None, startup_timeout=300, request_timeout=600, selection=None):
        for value in (startup_timeout, request_timeout):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("timeout은 유한한 양수여야 합니다.")
        self._lock = threading.RLock()
        self._engines = []
        self._selector = RoundRobinSelector()
        self._closed = False
        self.plan = prepare_plan(model, config, idx, engine_options, selection=selection)
        try:
            for spec in self.plan.engines:
                engine = OfflineEngine(spec, startup_timeout, request_timeout)
                self._engines.append(engine)
                engine.start()
        except BaseException:
            self.close()
            raise
        atexit.register(self.close)

    def generate(self, prompts, sampling_params=None, **generation_options):
        if isinstance(prompts, str):
            prompts = [prompts]
        if not isinstance(prompts, list) or any(not isinstance(item, str) for item in prompts):
            raise ValueError("prompts는 문자열 또는 문자열 목록이어야 합니다.")
        if sampling_params is not None and generation_options:
            raise ValueError("sampling_params와 생성 키워드 인자를 동시에 쓰지 마세요.")
        if sampling_params is None:
            sampling_params = SamplingParams(**generation_options)
        if not isinstance(sampling_params, SamplingParams):
            raise TypeError("unified_vLLM.SamplingParams를 사용하세요. 지원 옵션은 compatibility.md에 있습니다.")
        sampling = sampling_params.to_dict()
        results = []
        # Readable sequential processing: keeps the order of batch items and the request-to-device
        # mapping.
        with self._lock:
            if self._closed:
                raise InferenceError("이미 종료한 LLM입니다.", stage="inference")
            for prompt in prompts:
                if self.plan.profile.pd_disaggregation:
                    output, logical = self._generate_pd(prompt, sampling)
                else:
                    engine = self._selector.select(self._engines)
                    output = engine.generate(prompt, sampling)
                    logical = engine.spec.logical
                output.pop("kv_transfer_params", None)
                output["outputs"] = [CompletionOutput(**item) for item in output["outputs"]]
                output["device"] = logical
                results.append(RequestOutput(**output))
                logger.info("inference device=%s metrics=%s", logical, output["metrics"])
        return results

    def _generate_pd(self, prompt, sampling):
        prefill = next(engine for engine in self._engines if engine.spec.role == "prefill")
        decode = next(engine for engine in self._engines if engine.spec.role == "decode")
        started = time.perf_counter()
        pre = prefill.generate(prompt, {
            "max_tokens": 1, "temperature": 0, "ignore_eos": True,
            "extra_args": {"kv_transfer_params": producer_transfer()},
        })
        transfer = validate_transfer(pre["kv_transfer_params"])
        output = decode.generate(prompt, {
            **sampling, "extra_args": {"kv_transfer_params": transfer},
        })
        total = time.perf_counter() - started
        decode_ttft = output["metrics"]["first_token_seconds"]
        # The delay to the first final token includes the whole Prefill call.
        ttft = None if decode_ttft is None else pre["metrics"]["elapsed_seconds"] + decode_ttft
        output["metrics"].update(
            elapsed_seconds=total, first_token_seconds=ttft,
            tokens_per_second=output["metrics"]["generated_tokens"] / total,
            prefill_seconds=pre["metrics"]["elapsed_seconds"],
            remote_engine_id=transfer["remote_engine_id"],
            transferred_blocks=sum(len(group) for group in transfer["remote_block_ids"]),
        )
        logger.info("pd transfer prefill=%s decode=%s blocks=%s cached_tokens=%s",
                    prefill.spec.logical, decode.spec.logical,
                    output["metrics"]["transferred_blocks"], output["num_cached_tokens"])
        return output, f"{prefill.spec.logical}->{decode.spec.logical}"

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for engine in reversed(self._engines):
                engine.close()
            atexit.unregister(self.close)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
