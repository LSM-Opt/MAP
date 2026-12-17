"""Initialization rules shared by Offline and Online. There is no automatic relocation or fallback
execution.
"""

from dataclasses import asdict, dataclass, field, replace
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

from .config import AUTO, DeviceRequest, Profile, default_config, load_profile, load_runtimes
from .conversion.binding import check_artifact_device, check_artifact_runtime, resolve_artifacts
from .cost import OBJECTIVES, accuracy_from_artifact, board_profiles, evaluate, match_engine_profile
from .devices import VENDORS, Device, Inventory, discover_devices, map_devices
from .errors import (ConfigurationError, DeviceNotFoundError, RuntimeMissingError,
                     UnsupportedConfigurationError)
from .processes import child_environment, free_port

logger = logging.getLogger(__name__)

# The NVML path of these versions converts each CUDA_VISIBLE_DEVICES entry with int()
# (device_id_to_physical_device_id in vllm/platforms/interface.py, checked in the 0.11.2 and 0.13.0
# sources).
# A UUID fails during startup, so an index is passed and it is verified separately that the index is
# the intended UUID.
NVIDIA_NUMERIC_MASK = {"0.11.2", "0.13.0"}
# 0.13.0 is the version of the measurement environment on PC2 (H100+A100).
NVIDIA_VERSIONS = NVIDIA_NUMERIC_MASK | {"0.27.1", "0.28.0"}
NVIDIA_PD_VERSIONS = {"0.28.0"}
# The (vllm, vllm-rbln) pair confirmed in the PC3 measurements. Each Rebellions SDK release pins a
# different vLLM, so other pairs are not blocked and only get an unverified warning.
REBELLIONS_VERIFIED = {("0.13.0", "0.10.1")}
# CPU threads of one CA22 engine. The model runs on the board, so a few are enough.
CA22_HOST_THREADS = "4"
# Configuration file that optimum-rbln stores in the compiled artifact directory.
RBLN_CONFIG_FILE = "rbln_config.json"


@dataclass
class EngineSpec:
    logical: str
    device: Device
    python: str
    model: str
    engine_args: dict
    env: dict
    role: str = "full"
    artifact_id: str | None = None
    runtime_versions: dict = field(default_factory=dict)
    # What the engine enforces regardless of engine_args (effective_limits).
    effective: dict = field(default_factory=dict)


@dataclass
class Plan:
    model: str
    profile: Profile
    inventory: Inventory
    engines: list[EngineSpec]
    selection: dict | None = None

    def to_dict(self):
        return asdict(self)


def inspect_runtime(python, vendor, pd):
    packages = ["vllm"]
    if vendor == "mobilint":
        packages += ["vllm-mblt"]
    if vendor == "rebellions":
        packages += ["vllm-rbln", "optimum-rbln", "rebel-compiler", "torch", "transformers"]
    if pd:
        packages += ["nixl"]
    script = "import importlib.metadata as m,json; print(json.dumps({p:m.version(p) for p in " + repr(packages) + "}))"
    # The Rebellions engine starts with the user site disabled (rebellions_engine). The check uses
    # the same condition.
    command = [python, "-s", "-c", script] if vendor == "rebellions" else [python, "-c", script]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=True)
        versions = json.loads(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        detail = getattr(exc, "stderr", None) or str(exc)
        raise RuntimeMissingError(f"런타임 검사 실패 ({python}): {detail}", stage="runtime",
                                  action=f"해당 Python에 {', '.join(packages)}를 설치하거나, `unified_vllm setup`으로 "
                                         f"설치된 환경을 찾아 RUNTIMES.{vendor}.python에 적으세요.") from exc
    nvidia_versions = NVIDIA_PD_VERSIONS if pd else NVIDIA_VERSIONS
    if vendor == "nvidia" and versions["vllm"] not in nvidia_versions:
        raise UnsupportedConfigurationError(f"NVIDIA 지원 버전은 {sorted(nvidia_versions)}입니다: {versions}",
                                             stage="runtime", action="프로파일에 맞는 지원 버전의 vLLM 환경을 지정하세요.")
    if vendor == "mobilint" and versions["vllm"] != "0.11.2":
        raise UnsupportedConfigurationError(f"현재 공식 vllm-mblt 기준은 vLLM 0.11.2입니다: {versions}",
                                             stage="runtime", action="vLLM 0.11.2와 vllm-mblt가 설치된 Python 환경을 지정하세요.")
    if vendor == "rebellions" and (versions["vllm"], versions["vllm-rbln"]) not in REBELLIONS_VERIFIED:
        logger.warning("Rebellions 런타임 조합이 실측 검증 범위 %s 밖입니다: %s",
                       sorted(REBELLIONS_VERIFIED), versions)
    logger.info("runtime python=%s versions=%s", python, versions)
    return versions


def read_rbln_config(model):
    """Reads the fixed run shape (batch, length, KV block) of a compiled artifact. Nothing is
    compiled.
    """
    path = Path(model) / RBLN_CONFIG_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise UnsupportedConfigurationError(
            f"Rebellions 컴파일 산출물을 읽을 수 없습니다: {path}: {exc}", stage="model_compatibility",
            action="RUNTIMES.rebellions.models에 원본 모델명: optimum-rbln 컴파일 디렉터리를 지정하세요.",
        ) from exc
    if not isinstance(data, dict):
        raise UnsupportedConfigurationError(f"{path}의 최상위가 매핑이 아닙니다.", stage="model_compatibility")
    return data


def rbln_board_count(compiled):
    """Read the maximum RSD width in both Optimum-RBLN configuration formats."""
    configs = compiled.get("_compile_cfgs", [])
    if not isinstance(configs, list) or any(not isinstance(cfg, dict) for cfg in configs):
        raise UnsupportedConfigurationError("rbln_config.json의 _compile_cfgs는 객체 배열이어야 합니다.",
                                            stage="model_compatibility")
    width = 1
    for cfg in [compiled, *configs]:
        for key in ("num_devices", "tensor_parallel_size"):
            if key in cfg:
                value = cfg[key]
                if type(value) is not int or value < 1:
                    raise UnsupportedConfigurationError(f"rbln_config.json의 {key}는 양의 정수여야 합니다.",
                                                       stage="model_compatibility")
                width = max(width, value)
    return width


def effective_limits(vendor, args, compiled=None):
    """The limits the engine will really apply and where they come from.

    vllm-rbln on the optimum path replaces max_num_seqs, max_model_len and block_size with the
    compiled shape, also when a smaller value was requested. Other engines are taken to follow
    their options.
    """
    if vendor == "rebellions" and compiled is not None:
        limits = {"source": RBLN_CONFIG_FILE}
        for option, key in (("max_num_seqs", "batch_size"), ("max_model_len", "max_seq_len"),
                            ("block_size", "kvcache_block_size")):
            if type(compiled.get(key)) is int and compiled[key] > 0:
                limits[option] = compiled[key]
        return limits
    return {"source": "engine_args", **{option: args[option] for option in ("max_num_seqs", "max_model_len")
                                        if type(args.get(option)) is int}}


def rebellions_engine(device, model, args):
    """Pins one optimum-path engine to one board. It follows the startup environment verified on
    PC3.
    """
    compiled = read_rbln_config(model)
    boards = rbln_board_count(compiled)
    if boards != 1:
        raise UnsupportedConfigurationError(
            f"보드 {boards}장을 한 엔진으로 묶는 RSD 산출물은 아직 지원하지 않습니다: {model}",
            stage="model_compatibility", action="보드 한 장용으로 컴파일한 산출물을 지정하세요.")
    # The compiled shape is the limit. A smaller value is accepted, but the engine itself runs the
    # compiled shape (effective_limits).
    for option, key in (("max_num_seqs", "batch_size"), ("max_model_len", "max_seq_len")):
        limit = compiled.get(key)
        if type(limit) is not int or limit <= 0:
            continue
        if option in args and (type(args[option]) is not int or args[option] > limit):
            raise ConfigurationError(
                f"{option}={args[option]}은 컴파일된 {key}={limit}보다 클 수 없습니다: {model}", stage="config",
                action="값을 줄이거나 더 큰 형상으로 다시 컴파일한 산출물을 지정하세요.")
        args.setdefault(option, limit)
    if type(compiled.get("kvcache_block_size")) is int:
        args.setdefault("block_size", compiled["kvcache_block_size"])
    args.setdefault("enable_prefix_caching", False)
    return {
        "CUDA_VISIBLE_DEVICES": "",
        # Enable only the Rebellions entry points so that other platform plugins in the same
        # environment do not mix in.
        "VLLM_PLUGINS": "rbln,rbln_new_models,rbln_custom_ops",
        # The old SDK reads RBLN_DEVICES and the new vllm-rbln reads RBLN_VISIBLE_DEVICES. Both get
        # the same value.
        "RBLN_DEVICES": device.index, "RBLN_VISIBLE_DEVICES": device.index,
        # Pin the optimum path so that a value left in the shell does not turn on the torch.compile
        # path.
        "VLLM_RBLN_USE_VLLM_MODEL": "0",
        # PC3 still has an old SDK (0.9.1) in ~/.local. Disable the user site so that it does not
        # shadow the chosen environment.
        "PYTHONNOUSERSITE": "1",
        # All measurements used the CPU sampler (0). The vendor default is the RBLN sampler, so 0 is
        # set only when the shell did not choose.
        "VLLM_RBLN_SAMPLER": os.environ.get("VLLM_RBLN_SAMPLER", "0"),
        # Without a limit every engine spreads its CPU threads over all host cores, so engines that
        # work at the same time slow each other down. A value set in the shell wins.
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", CA22_HOST_THREADS),
    }


def validate_legacy_cuda_device(python, device, env):
    """Checks that the numeric mask given to NVIDIA_NUMERIC_MASK versions points at the intended GPU
    UUID.
    """
    script = ("import json,torch; "
              "print(json.dumps(str(torch.cuda.get_device_properties(0).uuid)))")
    try:
        result = subprocess.run([python, "-c", script], capture_output=True, text=True,
                                env=child_environment(env), timeout=30, check=True)
        actual = json.loads(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError) as exc:
        raise RuntimeMissingError(f"CUDA 장치 번호 {device.index} 검증 실패 ({python})", stage="runtime",
                                  action="GPU 드라이버와 해당 Python의 CUDA 동작을 확인하세요.") from exc
    if not actual.startswith("GPU-"):
        actual = "GPU-" + actual
    if actual != device.identifier:
        raise UnsupportedConfigurationError(
            f"CUDA 번호 {device.index}의 UUID가 일치하지 않습니다: "
            f"expected={device.identifier}, actual={actual}", stage="runtime",
            action="CUDA/NVML 장치 순서가 다른 환경에서는 UUID를 지원하는 별도 GPU 런타임을 사용하세요.")


def missing_model(vendor, runtime, model):
    """Returns (reason, remedy) if this vendor engine cannot serve model. An NPU needs a model
    converted in advance.
    """
    models = runtime.get("models", {})
    if vendor == "mobilint" and model not in models:
        return (f"Mobilint 변환 모델이 지정되지 않았습니다: {model}",
                "RUNTIMES.mobilint.models에 원본 모델명: NPU용 모델 경로를 지정하세요.")
    if vendor == "rebellions" and not (Path(models.get(model, model)) / RBLN_CONFIG_FILE).is_file():
        return (f"Rebellions 컴파일 산출물이 지정되지 않았습니다: {model}",
                "RUNTIMES.rebellions.models에 원본 모델명: optimum-rbln 컴파일 디렉터리를 지정하세요.")
    return None


def auto_profile(model, runtimes, inventory):
    """Without an IDX, uses every discovered device that can serve model as an independent engine.

    This is the path that lets the same command work on PCs with different device sets. Devices are
    chosen only by availability and by whether a converted model exists, and PD configurations are
    never chosen. Excluded devices are kept together with the reason.
    """
    devices, mapping, skipped, counts = {}, {}, [], {}
    # Logical names go GPU first, then NPU. Within a kind they follow vendor discovery order and
    # real index order.
    for device in sorted(inventory.devices,
                         key=lambda item: (item.kind, VENDORS.index(item.vendor), int(item.index))):
        runtime = runtimes.get(device.vendor, {})
        if device.usable:
            check_artifact_device(runtime, device)
        problem = missing_model(device.vendor, runtime, model)
        reason = None
        if not device.usable:
            reason = f"장치 상태 {device.status}"
        elif problem:
            reason = problem[0]
        if reason:
            skipped.append(f"{device.name}({device.identifier}): {reason}")
            logger.warning("auto skip %s %s: %s", device.name, device.identifier, reason)
            continue
        logical = f"{device.kind}{counts.get(device.kind, 0)}"
        counts[device.kind] = counts.get(device.kind, 0) + 1
        name = runtime.get("device_names", {}).get(device.identifier, device.name)
        devices[logical] = DeviceRequest(name, device.identifier)
        mapping[logical] = device
    if not mapping:
        probes = "; ".join(f"{probe.vendor}: {probe.status} {probe.detail}".strip() for probe in inventory.probes)
        raise DeviceNotFoundError(
            f"자동 구성: 이 모델을 띄울 수 있는 장치가 없습니다: {model}. 제외={skipped or '없음'} 탐색=[{probes}]",
            stage="mapping",
            action="드라이버 도구(nvidia-smi, mobilint-cli, rbln-stat)와 RUNTIMES.<vendor>.models의 변환 모델을 확인하세요. "
                   "`unified_vllm setup`이 이 PC의 Python 환경과 컴파일 산출물을 찾아 적어 줍니다.",
        )
    return Profile(AUTO, False, devices, None, None, runtimes), mapping


def candidate_profiles(model, mapping, runtimes, profiles):
    """Measurements made on each mapped board, for this model and build: the given ones and those
    stored with a pinned artifact. The accuracy of an artifact is read from its present validation,
    which may be newer than the measurement.
    """
    result = {}
    for logical, device in mapping.items():
        artifact = runtimes.get(device.vendor, {}).get("_artifact")
        if artifact is None:
            result[logical] = board_profiles(profiles, model, device, None)
            continue
        stored = artifact.get("cost_profiles", {}).values()
        accuracy = accuracy_from_artifact(artifact, device=device)
        result[logical] = [{**profile, "accuracy": accuracy} for profile in
                           board_profiles([*profiles, *stored], model, device, artifact["artifact_id"])]
    return result


def select_by_cost(engines, profile, candidates, missing, selection):
    """Rank compatible measurements only after effective engine options and SDKs are known."""
    keyed = []
    for engine in engines:
        found = match_engine_profile(candidates[engine.logical], engine)
        if found is None:
            missing.append(f"{engine.device.name}({engine.device.identifier}): 실행 설정·모델·SDK·환경 변수가 측정 때와 다름")
            continue
        cap = engine.engine_args.get("max_model_len")
        if type(cap) is int:
            performance = found["performance"]
            found = {**found, "performance": {**performance, "max_model_len": min(cap, performance["max_model_len"])}}
        keyed.append((engine, found))
    if not keyed:
        raise ConfigurationError(f"목표 기반 선택에 쓸 비용 프로파일이 없습니다: {missing}", stage="cost",
                                 action="각 장치에서 unified_vllm profile을 먼저 실행하세요.")
    result = evaluate([item for _, item in keyed], selection["workload"], objective=selection["objective"],
                      slo=selection.get("slo"), min_accuracy=selection.get("min_accuracy"),
                      candidate_ids=[engine.logical for engine, _ in keyed])
    chosen = set(result.get("selected_logical", []))
    selected = [engine for engine, _ in keyed if engine.logical in chosen]
    if not selected:
        raise DeviceNotFoundError(f"비용 모델이 선택한 장치가 없습니다: {result['reason']}", stage="cost",
                                  action="SLO, 정확도 하한, workload를 확인하세요.")
    result["excluded_without_profile"] = missing
    keep = {engine.logical for engine in selected}
    profile = replace(profile, devices={logical: request for logical, request in profile.devices.items() if logical in keep})
    logger.info("cost selection objective=%s workload=%s selected=%s reason=%s", result["objective"],
                result["workload"], result["selected"], result["reason"])
    return profile, selected, result


def check_selection(selection):
    """None when every device is kept, else the checked request for a choice by objective."""
    if selection is None:
        return None
    known = {"objective", "workload", "slo", "min_accuracy", "profiles"}
    if not isinstance(selection, dict) or set(selection) - known or selection.get("objective") not in OBJECTIVES:
        raise ConfigurationError(f"selection에는 {sorted(known)}를 쓰고 objective는 {OBJECTIVES} 중 하나입니다.", stage="config")
    if selection["objective"] == "all":
        return None
    return {"workload": (128, 128), "profiles": [], **selection}


def prepare_plan(model, config=None, idx=AUTO, engine_options=None, selection=None):
    """``selection`` lets the automatic configuration start only the device that the cost model
    chooses: ``objective`` (latency, energy or balanced), ``workload`` (input, output tokens),
    ``slo`` in seconds, ``min_accuracy`` and ``profiles`` (cost.load_profiles).
    """
    if not isinstance(model, str) or not model.strip():
        raise ConfigurationError("model은 비어 있지 않은 문자열이어야 합니다.", stage="config")
    if engine_options is not None and not isinstance(engine_options, dict):
        raise ConfigurationError("engine_options는 딕셔너리여야 합니다.", stage="config")
    selection = check_selection(selection)
    if selection and not (type(idx) is str and idx == AUTO):
        raise ConfigurationError("목표 기반 장치 선택은 자동 구성(--idx auto)에서만 씁니다. IDX는 장치를 직접 고정합니다.",
                                 stage="config")
    if config is None:
        config = default_config()
    logger.info("config=%s", config)
    # Configuration errors are reported before device discovery.
    automatic = type(idx) is str and idx == AUTO
    profile = None if automatic else load_profile(config, idx)
    runtimes = load_runtimes(config) if automatic else profile.runtimes
    # Resolve pinned artifacts before automatic selection can skip an NPU: a bad pin is an error.
    runtimes = resolve_artifacts(runtimes, model)
    if profile is not None:
        profile = replace(profile, runtimes=runtimes)
    inventory = discover_devices()
    logger.info("discovery=%s", json.dumps(inventory.to_dict(), ensure_ascii=False))
    if automatic:
        profile, mapping = auto_profile(model, runtimes, inventory)
    else:
        mapping = map_devices(profile, inventory)
    logger.info("profile model=%s idx=%s pd=%s devices=%s", model, idx, profile.pd_disaggregation,
                {logical: device.name for logical, device in mapping.items()})
    candidates = candidate_profiles(model, mapping, runtimes, selection["profiles"]) if selection else None
    engines, missing = [], []
    checked = {}
    for logical, device in mapping.items():
        logger.info("mapping %s -> %s %s index=%s", logical, device.name, device.identifier, device.index)
        if candidates is not None and not candidates[logical]:
            missing.append(f"{device.name}({device.identifier}): 이 보드·모델의 비용 프로파일 없음")
            continue
        runtime = profile.runtimes.get(device.vendor, {})
        check_artifact_device(runtime, device)
        python = runtime.get("python") or sys.executable
        actual_model = runtime.get("models", {}).get(model, model)
        problem = missing_model(device.vendor, runtime, model)
        if problem:
            raise UnsupportedConfigurationError(problem[0], stage="model_compatibility", action=problem[1])
        if profile.pd_disaggregation and device.vendor != "nvidia":
            raise UnsupportedConfigurationError("PD는 NVIDIA GPU 두 개에서만 지원합니다.", stage="plan")
        key = (python, device.vendor, profile.pd_disaggregation)
        if key not in checked:
            checked[key] = inspect_runtime(*key)
        args = {**runtime.get("engine_args", {}), **(engine_options or {})}
        check_artifact_runtime(runtime, checked[key], args)
        reserved = {"model", "served_model_name", "kv_transfer_config", "tensor_parallel_size",
                    "pipeline_parallel_size", "data_parallel_size", "distributed_executor_backend"}
        if reserved & args.keys():
            raise ConfigurationError(f"프로파일이 관리하는 옵션을 덮어쓸 수 없습니다: {sorted(reserved & args.keys())}", stage="config")
        args["tensor_parallel_size"] = 1
        args["disable_log_stats"] = False
        env = {}
        if device.vendor == "nvidia":
            env = {"CUDA_VISIBLE_DEVICES": device.identifier, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                   "VLLM_USE_FLASHINFER_SAMPLER": "0",
                   # Keep a Mobilint platform installed in the same environment from taking over
                   # CUDA.
                   "VLLM_PLUGINS": ""}
            if checked[key].get("vllm") in NVIDIA_NUMERIC_MASK:
                env["CUDA_VISIBLE_DEVICES"] = device.index
                validate_legacy_cuda_device(python, device, env)
            args.setdefault("enforce_eager", True)
            args.setdefault("max_model_len", 4096)
            args.setdefault("gpu_memory_utilization", 0.8)
        elif device.vendor == "rebellions":
            env = rebellions_engine(device, actual_model, args)
        else:
            # The real NPU number is passed through the model loader config of the official
            # vllm-mblt.
            extra = args.get("model_loader_extra_config", {})
            if not isinstance(extra, dict):
                raise ConfigurationError("model_loader_extra_config는 매핑이어야 합니다.", stage="config")
            args["model_loader_extra_config"] = {**extra, "dev_no": int(device.index)}
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["VLLM_PLUGINS"] = "mblt,mblt_models"
        compiled = read_rbln_config(actual_model) if device.vendor == "rebellions" else None
        engines.append(EngineSpec(logical, device, python, actual_model, args, env,
                                  artifact_id=runtime.get("_artifact", {}).get("artifact_id"),
                                  runtime_versions=checked[key],
                                  effective=effective_limits(device.vendor, args, compiled)))

    report = None
    if selection:
        profile, engines, report = select_by_cost(engines, profile, candidates, missing, selection)
    if profile.pd_disaggregation:
        if len({spec.model for spec in engines}) != 1 or len({spec.python for spec in engines}) != 1:
            raise UnsupportedConfigurationError("PD에는 같은 모델과 같은 Python 환경이 필요합니다.", stage="plan")
        ports = set()
        for spec in engines:
            spec.role = "prefill" if spec.logical == profile.prefill else "decode"
            port = free_port()
            while port in ports:
                port = free_port()
            ports.add(port)
            spec.env.update(VLLM_NIXL_SIDE_CHANNEL_HOST="127.0.0.1", VLLM_NIXL_SIDE_CHANNEL_PORT=str(port))
            spec.engine_args["enable_prefix_caching"] = False
            spec.engine_args["kv_transfer_config"] = {
                "kv_connector": "NixlConnector", "kv_buffer_device": "cuda",
                "kv_role": "kv_producer" if spec.role == "prefill" else "kv_consumer",
                "kv_load_failure_policy": "fail",
                "kv_connector_extra_config": {"kv_lease_duration": 120},
            }
            logger.info("pd role=%s logical=%s device=%s connector=NIXL", spec.role, spec.logical, spec.device.identifier)
    return Plan(model, profile, inventory, engines, report)
