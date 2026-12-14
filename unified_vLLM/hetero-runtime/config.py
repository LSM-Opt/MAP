"""1. Read the YAML. 2. Validate every profile. 3. Select only the requested IDX.

With AUTO instead of an IDX, PROFILES is ignored and only RUNTIMES is read (load_runtimes). Per-PC
values live in a small file (meta_local.yaml) that points at the repository configuration with BASE,
and the two are merged when read.
"""

from dataclasses import dataclass
from pathlib import Path
import re

import yaml

from .devices import VENDORS
from .errors import ConfigurationError

# Value used in place of an IDX. The profile is built from the discovered devices
# (plan.auto_profile).
AUTO = "auto"
# The configuration tracked by the repository, and the per-PC one written by `unified_vllm setup`
# (git-ignored). Both are in configs/, relative to the directory the command runs in.
DEFAULT_CONFIG = "configs/meta_demo.yaml"
LOCAL_CONFIG = "configs/meta_local.yaml"


@dataclass(frozen=True)
class DeviceRequest:
    name: str
    identifier: str | None = None


@dataclass(frozen=True)
class Profile:
    idx: int | str  # IDX in PROFILES, or AUTO
    pd_disaggregation: bool
    devices: dict[str, DeviceRequest]
    prefill: str | None
    decode: str | None
    runtimes: dict


class UniqueKeyLoader(yaml.SafeLoader):
    """Rejects a YAML key written twice, which would silently drop the earlier value."""


def unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str):
            raise ValueError("YAML 키는 문자열이어야 합니다.")
        if key in result:
            raise ValueError(f"중복 YAML 키: {key}")
        result[key] = loader.construct_object(value_node)
    return result


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)


def invalid(message):
    return ConfigurationError(message, stage="config",
                              action="meta_demo.yaml의 PROFILES, IDX, 장치 설정을 확인하세요.")


def parse_device(value, label):
    # Either the name alone, or the name with an ID to pick one of several devices of the same
    # model.
    if isinstance(value, str) and value.strip():
        return DeviceRequest(value.strip())
    if isinstance(value, dict) and set(value) <= {"NAME", "ID"}:
        name = value.get("NAME")
        identifier = value.get("ID")
        if not isinstance(name, str) or not name.strip():
            raise invalid(f"{label}.NAME은 비어 있지 않은 문자열이어야 합니다.")
        if identifier is not None and (not isinstance(identifier, str) or not identifier.strip()):
            raise invalid(f"{label}.ID는 문자열이어야 합니다. 숫자 ID에도 따옴표를 쓰세요.")
        return DeviceRequest(name.strip(), identifier)
    raise invalid(f"{label}: 장치명 또는 NAME/ID 매핑이 필요합니다.")


def default_config():
    """The file used when --config is not given. The per-PC configuration is used if it exists."""
    return LOCAL_CONFIG if Path(LOCAL_CONFIG).is_file() else DEFAULT_CONFIG


def read_yaml(path):
    try:
        data = yaml.load(Path(path).read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise invalid(f"설정 읽기 실패: {Path(path).resolve()}: {exc}") from exc
    if not isinstance(data, dict):
        raise invalid(f"설정의 최상위는 매핑이어야 합니다: {path}")
    return data


def validate_runtimes(runtimes):
    if not isinstance(runtimes, dict) or set(runtimes) - set(VENDORS):
        raise invalid(f"RUNTIMES에는 {'/'.join(VENDORS)} 설정만 쓸 수 있습니다.")
    for vendor, runtime in runtimes.items():
        if not isinstance(runtime, dict) or set(runtime) - {"python", "models", "artifacts", "engine_args", "device_names"}:
            raise invalid(f"RUNTIMES.{vendor}: python, models, artifacts, engine_args, device_names를 확인하세요.")
        names = runtime.get("device_names", {})
        if not isinstance(names, dict) or any(
            not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
            for k, v in names.items()
        ):
            raise invalid(f"RUNTIMES.{vendor}.device_names는 실제 장치 ID: 제품명 매핑이어야 합니다.")
        python = runtime.get("python")
        if python is not None and (not isinstance(python, str) or not python.strip()):
            raise invalid(f"RUNTIMES.{vendor}.python은 실행 파일 경로여야 합니다.")
        models = runtime.get("models", {})
        if not isinstance(models, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v.strip() for k, v in models.items()):
            raise invalid(f"RUNTIMES.{vendor}.models는 모델명: 변환모델경로 매핑이어야 합니다.")
        artifacts = runtime.get("artifacts", {})
        if not isinstance(artifacts, dict):
            raise invalid(f"RUNTIMES.{vendor}.artifacts는 모델명: {{registry, id}} 매핑이어야 합니다.")
        for model, reference in artifacts.items():
            if (not isinstance(model, str) or not model.strip() or not isinstance(reference, dict)
                    or set(reference) != {"registry", "id"}
                    or not isinstance(reference["registry"], str) or not reference["registry"].strip()
                    or not isinstance(reference["id"], str) or not re.fullmatch(r"[0-9a-f]{64}", reference["id"])):
                raise invalid(f"RUNTIMES.{vendor}.artifacts: registry 경로와 SHA-256 id가 필요합니다.")
        if models.keys() & artifacts.keys():
            raise invalid(f"RUNTIMES.{vendor}: 같은 모델을 models와 artifacts에 동시에 지정할 수 없습니다.")
        if not isinstance(runtime.get("engine_args", {}), dict):
            raise invalid(f"RUNTIMES.{vendor}.engine_args는 매핑이어야 합니다.")


def merge_config(base, local):
    """Layers the per-PC configuration (local) over the repository configuration (base).

    In RUNTIMES, local wins per vendor and per item (mappings such as models are merged key by key).
    PROFILES entries are appended.
    """
    for data in (base, local):
        if set(data) - {"PROFILES", "RUNTIMES"}:
            raise invalid("최상위에는 PROFILES와 RUNTIMES만 쓸 수 있습니다. (PC용 설정은 BASE도)")
        validate_runtimes(data.get("RUNTIMES", {}))
        if not isinstance(data.get("PROFILES", []), list):
            raise invalid("PROFILES는 목록이어야 합니다.")
    runtimes = {vendor: dict(runtime) for vendor, runtime in base.get("RUNTIMES", {}).items()}
    for vendor, runtime in local.get("RUNTIMES", {}).items():
        target = runtimes.setdefault(vendor, {})
        for key, value in runtime.items():
            target[key] = {**target.get(key, {}), **value} if isinstance(value, dict) else value
    merged = {"RUNTIMES": runtimes}
    # Each file can be valid while the merged result maps one model twice (models and artifacts).
    validate_runtimes(runtimes)
    if "PROFILES" in base or "PROFILES" in local:
        merged["PROFILES"] = [*base.get("PROFILES", []), *local.get("PROFILES", [])]
    return merged


def read_config(config):
    """Reads the YAML (merged with BASE if present) and validates the top-level keys and RUNTIMES.
    load_profiles validates PROFILES.
    """
    if not isinstance(config, (str, Path)):
        raise invalid("config는 파일 경로 문자열 또는 Path여야 합니다.")
    path = Path(config)
    data = read_yaml(path)
    if "BASE" in data:
        reference = data.pop("BASE")
        if not isinstance(reference, str) or not reference.strip():
            raise invalid("BASE는 저장소 설정 파일의 경로여야 합니다.")
        base = read_yaml(path.parent / reference)
        if "BASE" in base:
            raise invalid("BASE가 가리키는 설정에는 BASE를 다시 쓸 수 없습니다.")
        return merge_config(base, data)
    return merge_config(data, {})


def load_runtimes(config=DEFAULT_CONFIG):
    """Per-vendor runtime settings used by auto configuration. Devices are chosen by discovery, not
    by PROFILES.
    """
    return read_config(config)["RUNTIMES"]


def load_profile(config=DEFAULT_CONFIG, idx=0):
    if type(idx) is not int or idx < 0:
        raise invalid(f"idx는 0 이상의 정수 또는 '{AUTO}'여야 합니다.")
    profiles = load_profiles(config)
    if idx not in profiles:
        raise invalid(f"IDX {idx}가 없습니다. 가능한 IDX: {sorted(profiles)}")
    return profiles[idx]


def load_profiles(config=DEFAULT_CONFIG):
    """Validates every profile and returns them as IDX: Profile."""
    return parse_profiles(read_config(config))


def parse_profiles(data):
    runtimes = data["RUNTIMES"]
    if "PROFILES" not in data:
        raise invalid("최상위에는 PROFILES 목록이 필요합니다.")
    if not isinstance(data["PROFILES"], list) or not data["PROFILES"]:
        raise invalid("PROFILES는 비어 있지 않은 목록이어야 합니다.")

    profiles = {}
    for raw in data["PROFILES"]:
        if not isinstance(raw, dict):
            raise invalid("각 프로파일은 매핑이어야 합니다.")
        profile_idx = raw.get("IDX")
        if type(profile_idx) is not int or profile_idx < 0:
            raise invalid("IDX는 0 이상의 정수여야 합니다.")
        if profile_idx in profiles:
            raise invalid(f"중복 IDX: {profile_idx}")
        if type(raw.get("PD_DISAGGREGATION")) is not bool:
            raise invalid(f"IDX {profile_idx}: PD_DISAGGREGATION은 true/false여야 합니다.")

        devices = {}
        for key, value in raw.items():
            if key in {"IDX", "PD_DISAGGREGATION", "PREFILL", "DECODE"}:
                continue
            if not re.fullmatch(r"(?:GPU|NPU)(?:0|[1-9][0-9]*)", key):
                raise invalid(f"알 수 없는 설정 키: {key}")
            devices[key] = parse_device(value, key)
        if not devices:
            raise invalid(f"IDX {profile_idx}: 장치를 하나 이상 지정하세요.")
        if raw["PD_DISAGGREGATION"] and len(devices) != 2:
            raise invalid(f"IDX {profile_idx}: 이 프로토타입의 PD 구성은 장치 두 개가 필요합니다.")
        prefill, decode = raw.get("PREFILL"), raw.get("DECODE")
        if raw["PD_DISAGGREGATION"]:
            if not isinstance(prefill, str) or not isinstance(decode, str) or prefill == decode:
                raise invalid(f"IDX {profile_idx}: 서로 다른 PREFILL/DECODE 논리 장치를 지정하세요.")
            if prefill not in devices or decode not in devices:
                raise invalid(f"IDX {profile_idx}: PREFILL/DECODE가 장치 목록에 없습니다.")
        elif prefill is not None or decode is not None:
            raise invalid(f"IDX {profile_idx}: PD가 false이면 PREFILL/DECODE를 지정하지 않습니다.")
        profiles[profile_idx] = Profile(profile_idx, raw["PD_DISAGGREGATION"], devices, prefill, decode, runtimes)

    return profiles
