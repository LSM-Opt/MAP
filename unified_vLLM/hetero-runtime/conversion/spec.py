"""Small, versioned build contract. Unsupported transforms fail before launching a compiler."""

import copy
import json
import math
from pathlib import Path
import re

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
        if spec["passes"] or "reference_profile" in spec["options"]:
            # Built from a recorded compile profile: the rule-free baseline and every rule variant
            # (and batch sizes above 1) share one profile so that they can be compared on a board.
            from .vendor import _check_spec
            try:
                _check_spec(spec)
            except ValueError as exc:
                raise ConversionError(str(exc)) from exc
        else:
            if shape["batch_size"] != 1:
                raise ConversionError("참조 프로파일(options.reference_profile) 없는 전체 모델 경로는 batch_size=1을 지원합니다.")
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
    elif backend == "torch-hf":
        # Registered FX passes over every gated MLP of a real HF causal LM, checked on the CPU.
        from .passes import PASSES
        if (spec["kind"], spec["target"]) != ("model-graph", "cpu"):
            raise ConversionError("torch-hf: kind=model-graph, target=cpu가 필요합니다.")
        if spec["dtype"] not in {"float32", "bfloat16"}:
            raise ConversionError("torch-hf dtype은 float32 또는 bfloat16입니다.")
        if not spec["passes"] or len(set(spec["passes"])) != len(spec["passes"]) or set(spec["passes"]) - PASSES.keys():
            raise ConversionError(f"passes는 중복 없는 등록 규칙 목록이어야 합니다: {sorted(PASSES)}")
        if not spec["model"].startswith("builtin:"):
            if Path(spec["model"]).exists() or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?", spec["model"]
            ):
                raise ConversionError("torch-hf requires a Hub model ID; a local path does not identify a Hub commit")
            if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
                raise ConversionError("Hub 모델은 재현을 위해 40자리 commit revision이 필요합니다.")
        elif spec["model"] != "builtin:qwen3-tiny":
            raise ConversionError("내장 모델은 builtin:qwen3-tiny만 있습니다.")
        elif spec["revision"] != "1":
            raise ConversionError("builtin:qwen3-tiny requires revision 1")
        if set(shape) != {"max_seq_len"}:
            raise ConversionError("torch-hf shapes에는 max_seq_len만 지정합니다.")
        positive_int(shape["max_seq_len"], "max_seq_len")
        allowed = {"seed", "atol", "rtol", "max_new_tokens", "prompt_lengths", "timing_repeats", "probe_tokens"}
        if set(spec["options"]) - allowed:
            raise ConversionError(f"torch-hf 옵션은 {sorted(allowed)}입니다.")
        lengths = spec["options"].get("prompt_lengths", [5, 17, 33])
        if not isinstance(lengths, list) or not lengths:
            raise ConversionError("prompt_lengths는 양의 정수 목록이어야 합니다.")
        for value in lengths:
            positive_int(value, "prompt_lengths")
        for key in ("max_new_tokens", "timing_repeats", "probe_tokens"):
            if key in spec["options"]:
                positive_int(spec["options"][key], key)
        if spec["options"].get("probe_tokens", min(8, shape["max_seq_len"])) > shape["max_seq_len"]:
            raise ConversionError("probe_tokens exceeds max_seq_len")
        for key in ("atol", "rtol"):
            value = spec["options"].get(key, 1e-4)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ConversionError(f"{key}는 0 이상의 유한한 수여야 합니다.")
    elif backend in {"rbln-hf-mlp", "mobilint-hf-mlp"}:
        ca22 = backend == "rbln-hf-mlp"
        target = "CA22" if ca22 else "MLA100"
        if (spec["kind"], spec["target"], spec["dtype"]) != ("subgraph", target, "float32"):
            raise ConversionError(f"{backend} requires subgraph / {target} / float32")
        options = spec["options"]
        expected = {"source_artifact", "module", "device" if ca22 else "calibration"}
        if set(options) != expected:
            raise ConversionError(f"{backend} needs options {sorted(expected)}")
        if not isinstance(options["source_artifact"], str) or not re.fullmatch(r"[0-9a-f]{64}", options["source_artifact"]):
            raise ConversionError("source_artifact must identify a CPU model-graph build")
        if not isinstance(options["module"], str) or not options["module"]:
            raise ConversionError("module must name the source MLP")
        if ca22 and (type(options["device"]) is not int or options["device"] < 0):
            raise ConversionError("device must be a nonnegative integer")
        if not ca22 and options["calibration"] != "random-compilability":
            raise ConversionError("this Mobilint MLP experiment uses random-compilability calibration")
        dims = shape.get("input")
        if set(shape) != {"input"} or not isinstance(dims, list) or len(dims) != 3:
            raise ConversionError("shapes.input must be [1, tokens, hidden_size]")
        for dim in dims:
            positive_int(dim, "input dimension")
        if dims[0] != 1 or math.prod(dims) > 16_777_216:
            raise ConversionError("MLP experiment requires batch size one and at most 16M input elements")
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
