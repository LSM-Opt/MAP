"""Bind an explicitly selected whole-model artifact to existing Online and Offline engines."""

import copy

from ..devices import canonical_name
from .registry import Registry, safe_path
from .spec import ConversionError, read_json

SDK_PACKAGES = ("optimum-rbln", "rebel-compiler", "torch", "transformers")


def _same_sdk(artifact, report):
    for package in SDK_PACKAGES:
        if not artifact["versions"].get(package) or report.get("versions", {}).get(package) != artifact["versions"][package]:
            raise ConversionError(f"컴파일/검증 SDK 기록이 다릅니다: {package}", stage="artifact")


def validation_basis(store, artifact):
    """Why this build may be served, or a ConversionError saying why not.

    Either the build itself passed the comparison with the CPU model on a board, or it passed the
    comparison with a rule-free baseline build on a board and that baseline passed the CPU
    comparison. The second path exists because a board never matches the CPU exactly: what the
    hardware changes is judged once, on the baseline, under the limits recorded there, and a
    rule variant then only has to match the baseline.
    """
    report = artifact["validation"]
    if report.get("status") == "passed" and report.get("scope") == "device-generation":
        _same_sdk(artifact, report)
        return {"reference": "cpu", "criterion": report.get("criterion", "exact")}
    chained = artifact.get("baseline_validation") or {}
    if chained.get("status") == "passed" and chained.get("scope") == "device-baseline":
        _same_sdk(artifact, chained)
        try:
            # Only its recorded evidence is used; the baseline itself is not executed here.
            baseline = store.load(chained["baseline_id"], verify=False)
        except ConversionError as exc:
            raise ConversionError(f"기준선 산출물을 읽을 수 없습니다: {exc}", stage="artifact") from exc
        own = baseline["validation"]
        same = ("model", "revision", "target", "dtype", "shapes", "options")
        if baseline["spec"]["passes"] != [] or any(baseline["spec"][key] != artifact["spec"][key] for key in same):
            raise ConversionError("기준선이 같은 컴파일 프로파일의 규칙 없는 산출물이 아닙니다.", stage="artifact")
        if own.get("status") != "passed" or own.get("scope") != "device-generation":
            raise ConversionError("기준선 산출물이 CPU 기준 장치 검증을 통과하지 않았습니다.", stage="artifact",
                                  action="기준선 ID로 unified_vllm validate-artifact를 먼저 통과시키세요.")
        _same_sdk(baseline, own)
        if any(baseline["versions"].get(package) != artifact["versions"][package] for package in SDK_PACKAGES):
            raise ConversionError("기준선과 대상 산출물의 컴파일 SDK가 다릅니다.", stage="artifact")
        return {"reference": "baseline", "baseline_id": chained["baseline_id"],
                "baseline_criterion": own.get("criterion", "exact"), "bit_identical": chained.get("bit_identical")}
    raise ConversionError("실제 장치 생성 검증을 통과한 전체 모델만 artifacts로 실행할 수 있습니다.",
                          stage="artifact",
                          action="동일 SDK 환경에서 unified_vllm validate-artifact를 실행하세요. 변환 규칙을 적용한 "
                                 "산출물은 규칙 없는 기준선과 --baseline-id로 비교할 수 있습니다.")


def resolve_artifacts(runtimes, model):
    resolved = copy.deepcopy(runtimes)
    for vendor, runtime in resolved.items():
        reference = runtime.get("artifacts", {}).get(model)
        if reference is None:
            continue
        store = Registry(reference["registry"])
        artifact = store.load(reference["id"])
        spec = artifact["spec"]
        if vendor != "rebellions" or spec["backend"] != "rbln-optimum" or spec["kind"] != "llm":
            raise ConversionError("부분 그래프나 다른 벤더의 산출물은 전체 LLM 엔진으로 로드할 수 없습니다.", stage="artifact")
        if spec["model"] != model:
            raise ConversionError(f"산출물의 원본 모델이 다릅니다: {spec['model']} != {model}", stage="artifact")
        basis = validation_basis(store, artifact)
        entrypoint = safe_path(store.artifact_path(reference["id"]), artifact["entrypoint"])
        if not entrypoint.is_dir():
            raise ConversionError("전체 LLM entrypoint는 모델 디렉터리여야 합니다.", stage="artifact")
        compiled = read_json(entrypoint / "rbln_config.json")
        for key in ("batch_size", "max_seq_len"):
            if type(compiled.get(key)) is not int or compiled[key] != spec["shapes"][key]:
                raise ConversionError(f"컴파일 설정과 manifest의 {key}가 다릅니다.", stage="artifact")
        runtime.setdefault("models", {})[model] = str(entrypoint)
        runtime["_artifact"] = artifact
        runtime["_artifact_basis"] = basis
    return resolved


def check_artifact_device(runtime, device):
    artifact = runtime.get("_artifact")
    if artifact is None:
        return
    name = runtime.get("device_names", {}).get(device.identifier, device.name)
    if canonical_name(name) != canonical_name(artifact["spec"]["target"]):
        raise ConversionError(f"산출물 대상 {artifact['spec']['target']}과 발견 장치 {name}가 다릅니다.", stage="artifact")


def check_artifact_runtime(runtime, versions, args):
    artifact = runtime.get("_artifact")
    if artifact is None:
        return
    for package in SDK_PACKAGES + ("vllm", "vllm-rbln"):
        expected = artifact["versions"].get(package)
        if expected is not None and versions.get(package) != expected:
            raise ConversionError(f"산출물/실행 SDK 불일치: {package}: {expected} != {versions.get(package)}",
                                  stage="artifact", action="컴파일/검증에 사용한 Python을 실행 환경으로 지정하세요.")
    for option, key in (("max_num_seqs", "batch_size"), ("max_model_len", "max_seq_len")):
        limit = artifact["spec"]["shapes"][key]
        if option in args and (type(args[option]) is not int or not 0 < args[option] <= limit):
            raise ConversionError(f"{option}은 컴파일 한도 {limit} 이내 양의 정수여야 합니다.", stage="artifact")
        args.setdefault(option, limit)
    if "dtype" in args and args["dtype"] not in ("auto", "float", "float32"):
        raise ConversionError("이 산출물은 float32로 컴파일되었습니다.", stage="artifact")
