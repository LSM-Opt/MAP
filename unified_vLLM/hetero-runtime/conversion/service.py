"""Compilation runs only when requested, in an isolated vendor Python process."""

import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid

from .registry import Registry, write_json
from .spec import ConversionError, read_json, validate_spec, validate_timeout


def run_worker(operation, request, *, python, directory, timeout):
    validate_timeout(timeout)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    request_file, response_file = directory / "request.json", directory / "response.json"
    write_json(request_file, request)
    command = [str(python or sys.executable), "-s", str(Path(__file__).with_name("worker.py")),
               operation, str(request_file), str(response_file)]
    # Do not leak the control environment's PYTHONPATH into a vendor environment.
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    logfile = directory / "worker.log"
    process = None
    try:
        with logfile.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                       start_new_session=(os.name != "nt"))
            try:
                code = process.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
        response = read_json(response_file) if response_file.exists() else {}
        if not isinstance(response, dict):
            raise ConversionError(f"worker 응답은 JSON 객체여야 합니다. 로그: {logfile}")
        if code != 0 or response.get("ok") is not True:
            raise ConversionError(f"변환 작업 실패: {response.get('error', f'exit={code}')}. 로그: {logfile}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise ConversionError(f"잘못된 worker 응답입니다. 로그: {logfile}")
        return result
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ConversionError(f"변환 Python 실행 실패: {exc}. 로그: {logfile}") from exc


def compile_model(spec, *, registry, python=None, timeout=7200):
    spec = validate_spec(spec)
    validate_timeout(timeout)
    store = Registry(registry)
    job = store.root / "jobs" / uuid.uuid4().hex
    job.mkdir(parents=True)
    # The model payload alone enters the registry; logs and requests stay in the job directory.
    with tempfile.TemporaryDirectory(prefix="build-", dir=job) as temporary:
        request = {"spec": spec, "output_dir": str(Path(temporary).resolve())}
        if spec["backend"] in {"rbln-hf-mlp", "mobilint-hf-mlp"}:
            request["registry"] = str(store.root)
        try:
            result = run_worker("compile", request, python=python, directory=job, timeout=timeout)
        except ConversionError:
            # The payload is discarded; keep the numerical report that the error message refers to.
            for name in ("validation.json", "model.partial/rewrite-evidence.json"):
                report = Path(temporary) / name
                if report.is_file():
                    shutil.copy(report, job / report.name)
            raise
        manifest = store.publish(Path(temporary), spec, result)
    if "reference_profile" in spec["options"]:
        manifest = store.record_conversion_evidence(manifest["artifact_id"])
    return {**manifest, "job_dir": str(job)}


def _sdk_agrees(manifest, report):
    """Marks a report failed when it ran with another SDK than the one that compiled the build."""
    versions = report.get("versions", {})
    for package in ("optimum-rbln", "rebel-compiler", "torch", "transformers"):
        if not manifest["versions"].get(package) or versions.get(package) != manifest["versions"][package]:
            report = {**report, "status": "failed", "reason": f"컴파일/검증 SDK 불일치: {package}"}
    return report


def _validate_against_baseline(store, manifest, baseline_id, validation, python, timeout):
    """Compares a build with a rule-free baseline build on one board. The CPU-reference result of
    the build (``validation``) is left untouched.
    """
    from ..cost import accuracy_from_artifact
    artifact_id = manifest["artifact_id"]
    baseline = store.load(baseline_id)
    spec, reference = manifest["spec"], baseline["spec"]
    if reference["backend"] != "rbln-optimum" or reference["kind"] != "llm":
        raise ConversionError("기준선은 rbln-optimum 전체 모델 산출물이어야 합니다.", stage="artifact")
    if reference["passes"] != []:
        raise ConversionError("기준선은 변환 규칙을 적용하지 않은(passes=[]) 산출물이어야 합니다.", stage="artifact")
    if "reference_profile" not in spec["options"] or any(
            spec[key] != reference[key] for key in ("model", "revision", "target", "dtype", "shapes", "options")):
        raise ConversionError("기준선과 대상 산출물은 같은 모델·revision·형상·컴파일 프로파일로 만든 것이어야 합니다.",
                              stage="artifact", action="같은 options.reference_profile로 passes만 다르게 컴파일하세요.")
    job = store.root / "jobs" / uuid.uuid4().hex
    marker = {"scope": "none", "baseline_id": baseline_id}
    store.record_baseline_validation(artifact_id, {**marker, "status": "unverified", "reason": "validation in progress"})
    try:
        report = run_worker("validate-baseline", {
            "spec": spec, "artifact_dir": str(store.artifact_path(artifact_id)), "baseline_spec": reference,
            "baseline_dir": str(store.artifact_path(baseline_id)), "validation": validation or {}},
            python=python, directory=job, timeout=timeout)
        if report.get("status") not in {"passed", "failed"} or report.get("scope") != "device-baseline":
            raise ConversionError("worker가 올바른 기준선 대비 검증 결과를 반환하지 않았습니다.")
        report = _sdk_agrees(manifest, _sdk_agrees(baseline, report))
        # What was known about the baseline itself when this comparison was made.
        own = baseline["validation"]
        report.update(baseline_id=baseline_id, baseline_accuracy=accuracy_from_artifact(baseline), baseline_validation={
            key: own.get(key) for key in ("status", "scope", "criterion", "limits", "hardware_delta",
                                          "validation_board", "checked_at")})
        manifest = store.record_baseline_validation(artifact_id, report)
        return {**manifest, "job_dir": str(job)}
    except BaseException:
        store.record_baseline_validation(artifact_id, {**marker, "status": "failed", "reason": "validation worker failed",
                                                       "job_dir": str(job)})
        raise


def validate_artifact(artifact_id, *, registry, python=None, validation=None, timeout=7200, baseline_id=None):
    """Runs the build on the board and compares it with the CPU model, or, with ``baseline_id``,
    with a rule-free baseline build on the same board.
    """
    validate_timeout(timeout)
    store = Registry(registry)
    manifest = store.load(artifact_id)
    if manifest["spec"]["backend"] != "rbln-optimum":
        raise ConversionError("부분 그래프 검증은 compile 단계에서 수행합니다. 이 명령은 rbln-optimum 전체 모델용입니다.")
    if validation is not None and not isinstance(validation, dict):
        raise ConversionError("validation은 객체여야 합니다.")
    from .vendor import _validation_request
    try:
        settings = _validation_request(validation or {})
        if baseline_id is not None and settings["criterion"] != "exact":
            raise ValueError("기준선 대비 검증은 criterion을 지정하지 않습니다 (토큰 일치와 atol/rtol).")
        if baseline_id is None and settings["criterion"] == "exact" and manifest["spec"]["shapes"]["batch_size"] != 1:
            raise ValueError("criterion 'exact'는 batch_size=1 산출물용입니다. 'hardware-delta'와 그 한도를 지정하세요.")
    except (ValueError, OverflowError) as exc:
        raise ConversionError(f"검증 설정 오류: {exc}") from exc
    if baseline_id is not None:
        return _validate_against_baseline(store, manifest, baseline_id, validation, python, timeout)
    job = store.root / "jobs" / uuid.uuid4().hex
    # An unsuccessful rerun invalidates a previously passed result, rather than retaining stale evidence.
    store.record_validation(artifact_id, {"status": "unverified", "scope": "none", "reason": "validation in progress"})
    try:
        report = run_worker("validate", {"spec": manifest["spec"],
                            "artifact_dir": str(store.artifact_path(artifact_id)),
                            "validation": validation or {}}, python=python, directory=job, timeout=timeout)
        if report.get("status") not in {"passed", "failed"} or report.get("scope") != "device-generation":
            raise ConversionError("worker가 올바른 장치 생성 검증 결과를 반환하지 않았습니다.")
        report = _sdk_agrees(manifest, report)
        return {**store.record_validation(artifact_id, report), "job_dir": str(job)}
    except BaseException:
        store.record_validation(artifact_id, {"status": "failed", "scope": "none", "reason": "validation worker failed", "job_dir": str(job)})
        raise
