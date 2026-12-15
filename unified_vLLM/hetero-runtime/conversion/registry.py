"""Immutable content-addressed build payloads with separately updatable validation evidence."""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile

from . import TOOL_VERSION
from .spec import ConversionError, canonical_json, read_json, validate_spec


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_path(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ConversionError("산출물 경로는 상대 POSIX 경로여야 합니다.")
    parts = PurePosixPath(relative)
    if parts.is_absolute() or any(p in {"..", "."} or ":" in p for p in parts.parts):
        raise ConversionError(f"산출물 경로가 올바르지 않습니다: {relative}")
    root = Path(root).resolve()
    path = root.joinpath(*parts.parts)
    if not path.resolve().is_relative_to(root):
        raise ConversionError(f"산출물 외부 경로입니다: {relative}")
    return path


def payload_files(root):
    result = {}
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise ConversionError(f"산출물 내부 심볼릭 링크는 지원하지 않습니다: {path}")
        if path.is_file():
            name = path.relative_to(root).as_posix()
            if name == "manifest.json":
                continue
            safe_path(root, name)
            result[name] = sha256_file(path)
    if not result:
        raise ConversionError("빈 산출물은 등록할 수 없습니다.")
    return result


def identity(manifest):
    # Mutable top-level evidence is excluded. Files are content-addressed, including
    # any measurements a backend writes into its payload; this is not a build cache.
    fields = {key: manifest[key] for key in ("schema_version", "tool_version", "spec", "entrypoint", "versions", "files")}
    return hashlib.sha256(canonical_json(fields).encode("utf-8")).hexdigest()


def write_json(path, data, *, temporary_dir=None):
    path = Path(path)
    descriptor, name = tempfile.mkstemp(prefix=".tmp-", dir=temporary_dir or path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(canonical_json(data) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class Registry:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()

    def artifact_path(self, artifact_id):
        if not isinstance(artifact_id, str) or not re.fullmatch(r"[0-9a-f]{64}", artifact_id):
            raise ConversionError("artifact ID는 소문자 SHA-256 64자리여야 합니다.")
        return self.root / "artifacts" / artifact_id

    def publish(self, staging, spec, result):
        spec = validate_spec(spec)
        source = Path(staging).resolve()
        entrypoint = result.get("entrypoint")
        if not safe_path(source, entrypoint).exists():
            raise ConversionError(f"컴파일러가 반환한 entrypoint가 없습니다: {entrypoint}")
        versions = result.get("versions")
        if not isinstance(versions, dict) or not versions or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in versions.items()):
            raise ConversionError("컴파일러 버전 정보가 없습니다.")
        # Copy into this filesystem before publishing; readers never see a partial build.
        destination_parent = self.root / "artifacts"
        destination_parent.mkdir(parents=True, exist_ok=True)
        payload_files(source)  # Reject symlinks before copying.
        with tempfile.TemporaryDirectory(prefix=".publish-", dir=destination_parent) as temporary:
            payload = Path(temporary) / "payload"
            shutil.copytree(source, payload)
            manifest = {"schema_version": 1, "tool_version": TOOL_VERSION, "spec": spec,
                        "entrypoint": entrypoint, "versions": versions, "files": payload_files(payload),
                        "details": result.get("details", {}),
                        "validation": result.get("validation", {"status": "unverified", "scope": "none"}),
                        "created_at": datetime.now(timezone.utc).isoformat()}
            manifest["artifact_id"] = identity(manifest)
            manifest["validation"] = {**manifest["validation"], "artifact_id": manifest["artifact_id"]}
            write_json(payload / "manifest.json", manifest)
            destination = self.artifact_path(manifest["artifact_id"])
            try:
                payload.rename(destination)
            except OSError:
                if not destination.exists():
                    raise
                # A previous/concurrent identical build is reused only after full integrity check.
                return self.load(manifest["artifact_id"])
        return self.load(manifest["artifact_id"])

    def load(self, artifact_id, verify=True):
        directory = self.artifact_path(artifact_id)
        manifest = read_json(directory / "manifest.json")
        try:
            if not isinstance(manifest, dict) or manifest["schema_version"] != 1 or manifest["tool_version"] != TOOL_VERSION:
                raise ValueError("지원하지 않는 manifest 형식")
            if validate_spec(manifest["spec"]) != manifest["spec"]:
                raise ValueError("정규화되지 않은 빌드 사양")
            if manifest["artifact_id"] != artifact_id or identity(manifest) != artifact_id:
                raise ValueError("manifest ID 불일치")
            if not safe_path(directory, manifest["entrypoint"]).exists():
                raise ValueError("entrypoint 없음")
            for name in manifest["files"]:
                safe_path(directory, name)
            if verify and payload_files(directory) != manifest["files"]:
                raise ValueError("파일 목록 또는 SHA-256 불일치")
            if manifest["validation"].get("artifact_id") != artifact_id:
                raise ValueError("검증 결과의 artifact ID 불일치")
            if manifest.get("baseline_validation", {"artifact_id": artifact_id}).get("artifact_id") != artifact_id:
                raise ValueError("기준선 대비 검증 결과의 artifact ID 불일치")
        except (KeyError, TypeError, ValueError, AttributeError, OSError) as exc:
            raise ConversionError(f"산출물 검증 실패: {artifact_id}: {exc}", stage="artifact") from exc
        return manifest

    @contextmanager
    def _edit_manifest(self, artifact_id):
        directory = self.artifact_path(artifact_id)
        locks = self.root / ".locks"
        locks.mkdir(parents=True, exist_ok=True)
        # A stable sidecar survives manifest replacement. OS locks are released on
        # process exit and never enter the immutable artifact payload.
        with (locks / (artifact_id + ".lock")).open("a+b") as lock:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                manifest = self.load(artifact_id)
                yield manifest
                write_json(directory / "manifest.json", manifest, temporary_dir=self.root / "artifacts")
            finally:
                if os.name == "nt":
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def record_validation(self, artifact_id, report):
        if not isinstance(report, dict) or report.get("status") not in {"passed", "failed", "unverified"}:
            raise ConversionError("올바른 검증 보고서가 필요합니다.")
        with self._edit_manifest(artifact_id) as manifest:
            manifest["validation"] = {**report, "artifact_id": artifact_id,
                                      "checked_at": datetime.now(timezone.utc).isoformat()}
        return manifest

    def list(self):
        parent = self.root / "artifacts"
        return [self.load(path.name) for path in sorted(parent.iterdir())
                if path.is_dir() and re.fullmatch(r"[0-9a-f]{64}", path.name)] if parent.exists() else []

    def record_baseline_validation(self, artifact_id, report):
        """Evidence of the comparison with a rule-free baseline build on the same board.

        Kept next to ``validation`` (the CPU reference), never in place of it: the two answer
        different questions and a build may have both.
        """
        if (not isinstance(report, dict) or report.get("status") not in {"passed", "failed", "unverified"}
                or not isinstance(report.get("baseline_id"), str) or not re.fullmatch(r"[0-9a-f]{64}", report["baseline_id"])):
            raise ConversionError("올바른 기준선 대비 검증 보고서가 필요합니다.")
        if report["baseline_id"] == artifact_id:
            raise ConversionError("산출물을 자기 자신과 비교할 수 없습니다.")
        with self._edit_manifest(artifact_id) as manifest:
            manifest["baseline_validation"] = {**report, "artifact_id": artifact_id,
                                               "checked_at": datetime.now(timezone.utc).isoformat()}
        return manifest

    def record_conversion_evidence(self, artifact_id):
        """Shows in the manifest which conversion rules reached the compiler input.

        The summary is derived from the export evidence inside the content-addressed payload, so
        it can be recomputed at any time and the artifact ID does not change. Builds without such
        evidence (a plain vendor export) are left as they are.
        """
        from .profiled_build import evidence_summary
        with self._edit_manifest(artifact_id) as manifest:
            entrypoint = safe_path(self.artifact_path(artifact_id), manifest["entrypoint"])
            summary = evidence_summary(entrypoint) if entrypoint.is_dir() else None
            if summary is not None:
                manifest["conversion_evidence"] = summary
        return manifest

    def record_cost(self, artifact_id, profile):
        """Attach a measured cost profile (cost.py), one per board. The artifact ID is unchanged."""
        from ..cost import device_key, validate_profile
        validate_profile(profile)
        if profile.get("artifact_id") != artifact_id:
            raise ConversionError("비용 프로파일의 artifact_id가 다릅니다.")
        with self._edit_manifest(artifact_id) as manifest:
            manifest.setdefault("cost_profiles", {})[device_key(profile)] = profile
        return manifest
