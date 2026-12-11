"""Writes the vendor Python environments, compiled artifacts and device set found on this PC to
meta_local.yaml.

The configuration tracked by the repository (meta_demo.yaml) is not modified. Only the per-PC values
go into a small file that points at it with BASE, and the two are merged when read
(config.read_config). Drivers, SDKs and models are neither installed nor compiled. This only finds
what already exists and records it. A value that changes the run conditions, such as the engine
Python, is left to the user when there are several candidates (select_python).
"""

from collections import Counter
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import sys

import yaml

from .config import DEFAULT_CONFIG, LOCAL_CONFIG, invalid, merge_config, parse_profiles, read_yaml
from .devices import VENDORS, canonical_name, discover_devices, product_alias
from .errors import UnifiedVLLMError
from .plan import RBLN_CONFIG_FILE, inspect_runtime, rbln_board_count

# Per-PC profile numbers start here so that they do not collide with IDX values the repository adds
# later.
LOCAL_IDX_START = 100
SEARCH_DEPTH = 4
SKIPPED_DIRECTORIES = {"node_modules", "site-packages", "dist-packages", "__pycache__"}
HEADER = (
    "# `unified_vllm setup`이 이 PC에 맞게 만든 파일입니다. 저장소에는 올리지 않습니다(.gitignore).\n"
    "# BASE의 설정 위에 얹어 읽습니다. 손으로 고친 값은 setup을 다시 실행해도 유지됩니다.\n"
)


@dataclass
class SetupResult:
    path: Path
    content: dict
    lines: list[str] = field(default_factory=list)
    # Whether an engine Python was found for every vendor that has devices.
    ready: bool = False


def scan(roots, depth=SEARCH_DEPTH):
    """Finds Python environments (venv, conda) and Rebellions compiled artifact directories under
    roots.

    It does not descend into an environment or artifact it found, and .venv is the only hidden
    directory it enters.
    """
    pythons, artifacts, seen = [], [], set()

    def visit(directory, remaining):
        try:
            resolved = directory.resolve()
            entries = {entry.name: entry for entry in os.scandir(directory)}
        except OSError:
            return
        if resolved in seen:
            return
        seen.add(resolved)
        if RBLN_CONFIG_FILE in entries:
            artifacts.append(directory)
            return
        if "pyvenv.cfg" in entries or "conda-meta" in entries:
            # Resolving the symlink would give the base interpreter instead of the venv, so the path
            # is kept as is.
            python = directory / "bin" / "python"
            if python.is_file():
                pythons.append(str(python))
            # The conda base environment keeps the other environments under envs.
            if "envs" in entries:
                visit(directory / "envs", 1)
            return
        if remaining <= 0:
            return
        for name in sorted(entries):
            if name in SKIPPED_DIRECTORIES or (name.startswith(".") and name != ".venv"):
                continue
            try:
                is_directory = entries[name].is_dir()
            except OSError:
                continue
            if is_directory:
                visit(directory / name, remaining - 1)

    for root in roots:
        visit(Path(root).expanduser().absolute(), depth)
    return pythons, artifacts


def usable_pythons(vendor, candidates):
    """Returns, in the given order, the (python, versions) pairs that pass the vendor engine version
    check (plan.inspect_runtime).
    """
    passed = []
    for python in candidates:
        try:
            passed.append((python, inspect_runtime(python, vendor, False)))
        except UnifiedVLLMError:
            continue
    return passed


def python_path(value):
    """Turns the path given by the user into an absolute path. For an environment directory it
    points at the interpreter inside.

    Symlinks are not resolved. Resolving them would give the base interpreter instead of the venv.
    """
    path = os.path.abspath(os.path.expanduser(str(value)))
    return os.path.join(path, "bin", "python") if os.path.isdir(path) else path


def packages(versions):
    return ", ".join(f"{name} {version}" for name, version in versions.items())


def select_python(vendor, configured, requested, discovered, choose, lines):
    """Decides (python, versions, reason) for the vendor engine. If it cannot, it writes why to
    lines and returns None.

    When several environments pass, it does not guess by version or discovery order. Which vLLM runs
    the engine changes the measurements, so the environment must be one the user chose (PC2 has
    0.11.2, 0.13.0 and 0.28.0 environments side by side). Order: explicit choice (requested) ->
    value already recorded -> environment running setup -> the only candidate -> ask the user.
    """
    if requested:
        python = python_path(requested)
        try:
            return python, inspect_runtime(python, vendor, False), "직접 지정"
        except UnifiedVLLMError as exc:
            # If the chosen environment fails, no other environment is substituted.
            lines.append(f"  Python: 지정한 환경으로는 이 벤더의 엔진을 띄울 수 없습니다. {exc}")
            return None
    if configured:
        kept = usable_pythons(vendor, [configured])
        if kept:
            return *kept[0], "기존 설정 유지"
        lines.append(f"  Python: 적혀 있던 {configured}로는 이 벤더의 엔진을 띄울 수 없어 다시 찾습니다.")
    running = usable_pythons(vendor, [sys.executable])
    if running:
        return *running[0], "setup을 실행한 환경"
    if not discovered:
        lines.append("  Python: 이 벤더의 vLLM 런타임이 있는 환경을 찾지 못했습니다. `--search 디렉터리`로 환경이 있는 "
                     f"위치를 알려 주거나 `--python {vendor}=경로`로 지정하세요.")
        return None
    if len(discovered) == 1:
        return *discovered[0], "하나뿐인 후보"
    picked = choose(vendor, discovered) if choose else None
    if picked is not None:
        return *picked, "직접 선택"
    lines.append(f"  Python: 쓸 수 있는 환경이 {len(discovered)}개라서 고르지 않았습니다. 하나를 지정해 다시 실행하세요.")
    lines.extend(f"    unified_vllm setup --python {vendor}={python}    # {packages(versions)}"
                 for python, versions in discovered)
    return None


def original_model_name(directory, known):
    """Finds which original model a compiled artifact belongs to.

    If config.json still has the hub name, that is used. Otherwise it checks whether the directory
    name starts with a known model name (e.g. qwen3-0.6b-ca22-b1-l16384, Qwen--Qwen3-0.6B__L16384).
    None if not found.
    """
    try:
        recorded = json.loads((directory / "config.json").read_text(encoding="utf-8")).get("_name_or_path")
    except (OSError, ValueError, AttributeError):
        recorded = None
    if (isinstance(recorded, str) and re.fullmatch(r"[\w\-][\w.\-]*/[\w.\-]+", recorded)
            and not Path(recorded).exists()):
        return recorded
    lowered = directory.name.lower()
    best = None
    for name in known:
        organization, _, base = name.rpartition("/")
        forms = {base} | ({f"{organization}{joint}{base}" for joint in ("--", "__", "_")} if organization else set())
        for form in forms:
            form = form.lower()
            # Check that a separator follows the name so that "qwen3-8b" does not match
            # "qwen3-8bit-...".
            if lowered.startswith(form) and not lowered[len(form):len(form) + 1].isalnum():
                if best is None or len(name) > len(best):
                    best = name
    return best


def read_artifact(directory):
    try:
        compiled = json.loads((directory / RBLN_CONFIG_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(compiled, dict):
        return None
    batch, length = (value if type(value) is int and value > 0 else 0
                     for value in (compiled.get("batch_size"), compiled.get("max_seq_len")))
    try:
        boards = rbln_board_count(compiled)
    except UnifiedVLLMError:
        return None
    return {"path": directory, "batch": batch, "length": length, "boards": boards}


def describe(artifact):
    return f"{artifact['path'].name}(배치 {artifact['batch']}, 길이 {artifact['length']})"


def rebellions_models(artifact_dirs, known, current, requested, target, lines):
    """Picks one single-board artifact per original model and records it in target. A setting that
    is already valid is kept.
    """
    by_model, unnamed = {}, []
    for directory in artifact_dirs:
        artifact = read_artifact(directory)
        if artifact is None:
            continue
        name = original_model_name(directory, known)
        if name is None:
            unnamed.append(directory)
        else:
            by_model.setdefault(name, []).append(artifact)
    for name in sorted({*by_model, *requested}):
        existing = current.get(name)
        if existing and (Path(existing) / RBLN_CONFIG_FILE).is_file():
            lines.append(f"  모델 {name}: {existing} [기존 설정 유지]")
            continue
        candidates = by_model.get(name, [])
        single = sorted((item for item in candidates if item["boards"] == 1),
                        # The server takes concurrent requests, so prefer the larger batch, then the
                        # longer context.
                        key=lambda item: (-item["batch"], -item["length"], str(item["path"])))
        if not single:
            reason = (f"보드 여러 장을 묶는 RSD 산출물만 있습니다({len(candidates)}개, 아직 미지원)"
                      if candidates else "컴파일 산출물을 찾지 못했습니다")
            lines.append(f"  모델 {name}: {reason}")
            continue
        target[name] = str(single[0]["path"])
        lines.append(f"  모델 {name}: {single[0]['path']} (배치 {single[0]['batch']}, 길이 {single[0]['length']}) [새로 기록]")
        if len(single) > 1:
            lines.append("    다른 후보: " + ", ".join(describe(item) for item in single[1:])
                         + ". 바꾸려면 파일의 경로를 고치세요.")
    for directory in unnamed:
        lines.append(f"  원본 모델명을 알 수 없는 산출물: {directory}. `--model 원본모델명`을 주고 다시 실행하세요.")


def run_setup(config=DEFAULT_CONFIG, output=None, search=None, models=(), dry_run=False, pythons=None, choose=None):
    """pythons is the {vendor: Python path} chosen by the user, and choose is a function that picks
    one of several candidates.

    choose(vendor, [(python, versions), ...]) returns the picked item or None.
    """
    requested = dict(pythons or {})
    if set(requested) - set(VENDORS):
        raise invalid(f"Python을 지정할 수 있는 벤더는 {', '.join(VENDORS)}입니다: {sorted(set(requested) - set(VENDORS))}")
    base_path = Path(config)
    output = Path(output) if output else base_path.with_name(Path(LOCAL_CONFIG).name)
    base = read_yaml(base_path)
    if "BASE" in base:
        raise invalid("setup의 --config에는 BASE가 없는 저장소 설정을 지정하세요.")
    local = read_yaml(output) if output.is_file() else {}
    local.pop("BASE", None)
    merged = merge_config(base, local)
    profiles = parse_profiles(merged) if merged.get("PROFILES") else {}
    runtimes = merged["RUNTIMES"]
    # Start from the values already in the per-PC file and add only the newly found ones.
    local_runtimes = {vendor: {key: dict(value) if isinstance(value, dict) else value
                               for key, value in runtime.items()}
                      for vendor, runtime in local.get("RUNTIMES", {}).items()}
    local_profiles = list(local.get("PROFILES", []))

    inventory = discover_devices()
    devices = sorted((device for device in inventory.devices if device.usable),
                     key=lambda device: (device.kind, VENDORS.index(device.vendor), int(device.index)))
    # The configuration is in <repository>/configs, so the parent of the repository is three levels
    # above the file.
    roots = [Path(item) for item in search] if search else [Path.home(), base_path.resolve().parent.parent.parent]
    environments, artifact_dirs = scan(roots)
    known = {*models, *(name for runtime in runtimes.values() for name in runtime.get("models", {}))}
    lines = [f"검색 위치: {', '.join(str(root) for root in roots)} (Python 환경 {len(environments)}개, "
             f"Rebellions 산출물 {len(artifact_dirs)}개)"]
    ready = bool(devices)
    if not devices:
        lines.append("사용할 수 있는 장치를 찾지 못했습니다: " + "; ".join(
            f"{probe.vendor}: {probe.status} {probe.detail}".strip() for probe in inventory.probes))

    for vendor in VENDORS:
        found = [device for device in devices if device.vendor == vendor]
        if not found:
            continue
        lines.append(f"[{vendor}] 장치 {len(found)}개: " + ", ".join(f"{device.name}(index {device.index})" for device in found))
        current = runtimes.get(vendor, {})
        configured = current.get("python")
        # To avoid counting an environment twice, the recorded value and the environment running
        # setup are left out of the discovered list.
        own = {os.path.dirname(path) for path in (configured, sys.executable) if path}
        discovered = usable_pythons(vendor, [path for path in environments if os.path.dirname(path) not in own])
        selected = select_python(vendor, configured, requested.pop(vendor, None), discovered, choose, lines)
        if selected is None:
            ready = False
        else:
            python, versions, reason = selected
            if python != configured:
                local_runtimes.setdefault(vendor, {})["python"] = python
            lines.append(f"  Python: {python} ({packages(versions)}) [{reason}]")
            others = [item for item in discovered if os.path.dirname(item[0]) != os.path.dirname(python)]
            if others:
                lines.append("    다른 후보: " + ", ".join(f"{path} (vllm {found.get('vllm')})" for path, found in others)
                             + f". 바꾸려면 `unified_vllm setup --python {vendor}=경로`")
        if vendor == "rebellions":
            target = {}
            rebellions_models(artifact_dirs, known, current.get("models", {}), models, target, lines)
            if target:
                local_runtimes.setdefault(vendor, {}).setdefault("models", {}).update(target)
        elif vendor == "mobilint":
            ready_models = len(current.get("models", {}))
            lines.append(f"  모델: RUNTIMES.mobilint.models의 {ready_models}개 매핑을 그대로 씁니다(허브의 변환 모델명).")

    for vendor in requested:
        ready = False
        lines.append(f"[{vendor}] Python을 지정했지만 이 PC에서 이 벤더의 장치를 찾지 못해 기록하지 않았습니다.")

    if devices:
        # For product names, the declaration checked and written by the user (device_names) comes
        # first.
        names = [runtimes.get(device.vendor, {}).get("device_names", {}).get(device.identifier, device.name)
                 for device in devices]
        signature = Counter((device.kind, canonical_name(name)) for device, name in zip(devices, names))
        same = sorted(idx for idx, profile in profiles.items() if not profile.pd_disaggregation and Counter(
            (logical[:3], canonical_name(request.name)) for logical, request in profile.devices.items()) == signature)
        if same:
            lines.append(f"프로파일: 이 PC의 장치 구성과 같은 프로파일이 이미 있습니다(IDX {', '.join(map(str, same))}). "
                         "새 IDX는 추가하지 않습니다.")
        else:
            entry = {"IDX": max([LOCAL_IDX_START - 1, *profiles]) + 1, "PD_DISAGGREGATION": False}
            counts = Counter()
            for device, name in zip(devices, names):
                entry[f"{device.kind}{counts[device.kind]}"] = product_alias(name) or name
                counts[device.kind] += 1
            local_profiles.append(entry)
            lines.append(f"프로파일: 같은 장치 구성이 없어 새로 추가했습니다(IDX {entry['IDX']}): " + ", ".join(
                f"{key}={value}" for key, value in entry.items() if key not in {"IDX", "PD_DISAGGREGATION"}))

    content = {"BASE": os.path.relpath(base_path.resolve(), output.resolve().parent)}
    local_runtimes = {vendor: runtime for vendor, runtime in local_runtimes.items() if runtime}
    if local_runtimes:
        content["RUNTIMES"] = local_runtimes
    if local_profiles:
        content["PROFILES"] = local_profiles
    # Before writing, check that the result merged with the repository configuration can be read
    # back.
    check = merge_config(base, {key: value for key, value in content.items() if key != "BASE"})
    if check.get("PROFILES"):
        parse_profiles(check)
    if dry_run:
        lines.append(f"저장하지 않았습니다(--dry-run). 기록할 내용:\n{yaml.safe_dump(content, allow_unicode=True, sort_keys=False)}".rstrip())
    else:
        temporary = output.with_name(output.name + ".tmp")
        temporary.write_text(HEADER + yaml.safe_dump(content, allow_unicode=True, sort_keys=False), encoding="utf-8")
        os.replace(temporary, output)
        lines.append(f"저장: {output.resolve()}")
        lines.append("다음: configs 디렉터리의 상위 디렉터리에서 `unified_vllm serve --model <모델명>` "
                     "(--config와 --idx 없이 이 PC용 설정과 발견한 장치를 씁니다)" if ready else
                     "아직 끝나지 않았습니다. 위에서 정하지 못한 항목을 해결하고 setup을 다시 실행하세요.")
    return SetupResult(output, content, lines, ready)
