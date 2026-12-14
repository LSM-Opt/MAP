"""Small, versioned build contract. Unsupported transforms fail before launching a compiler."""

import copy
import json
import math
from pathlib import Path

from ..errors import UnifiedVLLMError


class ConversionError(UnifiedVLLMError):
    code = "CONVERSION_ERROR"

    def __init__(self, message, *, stage="conversion", action="빌드 사양과 변환 로그를 확인하세요."):
        super().__init__(message, stage=stage, action=action)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def read_json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"중복 JSON 키: {key}")
            result[key] = value
        return result
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs,
                          parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (OSError, ValueError) as exc:
        raise ConversionError(f"JSON 읽기 실패: {path}: {exc}") from exc


def positive_int(value, label):
    if type(value) is not int or value <= 0:
        raise ConversionError(f"{label}: 양의 정수가 필요합니다.")


def validate_spec(value):
    if isinstance(value, (str, Path)):
        value = read_json(value)
    if not isinstance(value, dict):
        raise ConversionError("빌드 사양은 JSON 객체여야 합니다.")
    required = {"schema_version", "kind", "backend", "model", "revision", "target", "dtype", "shapes"}
    if required - value.keys() or value.keys() - required - {"passes", "options"}:
        raise ConversionError(f"빌드 사양 키를 확인하세요. 필수={sorted(required)}")
    spec = copy.deepcopy(value)
    spec.setdefault("passes", [])
    spec.setdefault("options", {})
    if type(spec["schema_version"]) is not int or spec["schema_version"] != 1:
        raise ConversionError("지원하는 schema_version은 1입니다.")
    for key in ("model", "revision", "target", "backend", "kind", "dtype"):
        if not isinstance(spec[key], str) or not spec[key].strip():
            raise ConversionError(f"{key}: 비어 있지 않은 문자열이 필요합니다.")
    if not isinstance(spec["passes"], list) or any(not isinstance(p, str) for p in spec["passes"]):
        raise ConversionError("passes는 변환 규칙 이름의 목록이어야 합니다.")
    if not isinstance(spec["options"], dict) or not isinstance(spec["shapes"], dict):
        raise ConversionError("options와 shapes는 객체여야 합니다.")
    backend, shape = spec["backend"], spec["shapes"]
    if backend == "rbln-optimum":
        if (spec["kind"], spec["target"], spec["dtype"]) != ("llm", "CA22", "float32"):
            raise ConversionError("rbln-optimum은 현재 llm / CA22 / float32 조합을 지원합니다.")
        if set(shape) != {"batch_size", "max_seq_len"}:
            raise ConversionError("LLM shapes에는 batch_size, max_seq_len이 필요합니다.")
        for key, val in shape.items():
            positive_int(val, key)
        if spec["passes"]:
            raise ConversionError("전체 모델 경로는 아직 변환 규칙(passes)을 지원하지 않습니다.")
        if shape["batch_size"] != 1:
            raise ConversionError("전체 모델 경로는 batch_size=1을 지원합니다.")
        if set(spec["options"]) - {"tensor_parallel_size", "attn_impl", "kvcache_partition_len"}:
            raise ConversionError("지원하지 않는 Optimum 옵션입니다.")
        if type(spec["options"].get("tensor_parallel_size", 1)) is not int or spec["options"].get("tensor_parallel_size", 1) != 1:
            raise ConversionError("현재 엔진은 보드 한 장(tensor_parallel_size=1)을 사용합니다.")
    elif backend in {"torch-silu", "rbln-silu"}:
        target = "cpu" if backend == "torch-silu" else "CA22"
        if (spec["kind"], spec["model"], spec["revision"], spec["target"]) != ("subgraph", "builtin:silu-and-mul", "1", target):
            raise ConversionError(f"{backend}: subgraph / builtin:silu-and-mul / revision=1 / target={target}이 필요합니다.")
        if spec["dtype"] not in {"float32", "float16", "bfloat16"}:
            raise ConversionError("지원하지 않는 그래프 dtype입니다.")
        if spec["passes"] not in ([], ["decompose-silu-mul"]):
            raise ConversionError("지원하는 변환 규칙은 decompose-silu-mul입니다.")
        dims = shape.get("input")
        if set(shape) != {"input"} or not isinstance(dims, list) or not dims:
            raise ConversionError("shapes.input에 입력 형상 목록을 지정하세요.")
        for dim in dims:
            positive_int(dim, "입력 차원")
        if dims[-1] % 2:
            raise ConversionError("SiluAndMul 입력의 마지막 차원은 짝수여야 합니다.")
        allowed = {"validation_samples", "seed", "atol", "rtol", "warmup", "iterations"}
        if backend == "rbln-silu":
            allowed |= {"validate_device", "device"}
        if set(spec["options"]) - allowed:
            raise ConversionError("지원하지 않는 부분 그래프 옵션입니다.")
    else:
        raise ConversionError(f"지원하지 않는 backend: {backend}. Mobilint 전체 LLM 컴파일은 아직 구현하지 않았습니다.")
    try:
        canonical_json(spec)
    except (ValueError, TypeError) as exc:
        raise ConversionError("빌드 사양에는 유한한 JSON 값만 사용할 수 있습니다.") from exc
    return spec


def validate_timeout(timeout):
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ConversionError("timeout은 유한한 양수여야 합니다.")
