"""Small input/output objects supported by the prototype."""

from dataclasses import asdict, dataclass, field
import math


@dataclass
class SamplingParams:
    max_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    seed: int | None = None
    stop: str | list[str] | None = None
    ignore_eos: bool = False

    def to_dict(self):
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens는 양의 정수여야 합니다.")
        for key, value in (("temperature", self.temperature), ("top_p", self.top_p)):
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key}는 유한한 숫자여야 합니다.")
        if self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("temperature >= 0, 0 < top_p <= 1이어야 합니다.")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed는 정수 또는 None이어야 합니다.")
        if type(self.ignore_eos) is not bool:
            raise ValueError("ignore_eos는 bool이어야 합니다.")
        if self.stop is not None:
            values = [self.stop] if isinstance(self.stop, str) else self.stop
            if not isinstance(values, list) or any(not isinstance(v, str) or not v for v in values):
                raise ValueError("stop은 비어 있지 않은 문자열 또는 문자열 목록이어야 합니다.")
        return asdict(self)


@dataclass
class CompletionOutput:
    text: str
    token_ids: list[int]
    finish_reason: str | None
    index: int = 0


@dataclass
class RequestOutput:
    request_id: str
    prompt: str
    prompt_token_ids: list[int]
    outputs: list[CompletionOutput]
    metrics: dict = field(default_factory=dict)
    device: str = ""
    num_cached_tokens: int = 0

    @property
    def text(self):
        return self.outputs[0].text
