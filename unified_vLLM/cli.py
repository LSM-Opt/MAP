"""CLI entry point. After reading the arguments it calls the same prepare_plan as the Python API."""

import argparse
import json
import logging
import math
from pathlib import Path
import signal
import sys

import uvicorn

from hetero_scheduler import RoundRobinSelector

from hetero_runtime.config import AUTO, DEFAULT_CONFIG, LOCAL_CONFIG
from hetero_runtime.conversion import compile_model, validate_artifact
from hetero_runtime.conversion.registry import Registry, write_json
from hetero_runtime.conversion.spec import read_json
from hetero_runtime.cost import OBJECTIVES, evaluate, load_profiles, parse_workload
from hetero_runtime.devices import VENDORS, discover_devices
from hetero_runtime.errors import ConfigurationError, UnifiedVLLMError
from hetero_runtime.local_setup import run_setup
from hetero_runtime.online import OnlineRuntime, engine_slots
from hetero_runtime.plan import prepare_plan
from hetero_runtime.processes import bind_listener
from hetero_runtime.profiler import profile_engine
from .dispatch import POLICIES, Dispatcher, slots_of
from .policy import PROFILE_POLICIES, GpuFirstPolicy, ProfilePolicy, engine_profiles, parse_slo_class
from .server import create_app


class ManagedServer(uvicorn.Server):
    def __init__(self, config, runtime):
        super().__init__(config)
        self.runtime = runtime

    def handle_exit(self, sig, frame):
        if not self.started:
            self.runtime.cancel_startup()
        super().handle_exit(sig, frame)


def profile_index(value):
    """--idx value: auto, which configures from the discovered devices, or an IDX number in
    PROFILES.
    """
    if value == AUTO:
        return AUTO
    if not value.isdecimal():
        raise argparse.ArgumentTypeError(f"0 이상의 정수 또는 {AUTO}여야 합니다: {value}")
    return int(value)


def vendor_python(value):
    """--python value: VENDOR=PATH, the Python (or environment directory) that runs that vendor's
    engine.
    """
    vendor, _, path = value.partition("=")
    if vendor not in VENDORS or not path:
        raise argparse.ArgumentTypeError(f"{'|'.join(VENDORS)}=경로 형식이어야 합니다: {value}")
    return vendor, path


def interactive():
    return sys.stdin.isatty() and sys.stdout.isatty()


def ask_python(vendor, candidates):
    """Lets the user pick by number in a terminal when several environments can run the engine. None
    if nothing is picked.
    """
    print(f"[{vendor}] 엔진을 띄울 수 있는 Python 환경이 {len(candidates)}개입니다. 어느 환경으로 띄울지 골라 주세요.")
    for number, (python, versions) in enumerate(candidates, 1):
        print(f"  {number}) {python} ({', '.join(f'{name} {version}' for name, version in versions.items())})")
    while True:
        try:
            answer = input(f"번호(1~{len(candidates)}, 지금 고르지 않으려면 Enter): ").strip()
        except EOFError:
            return None
        if not answer:
            return None
        if answer.isdecimal() and 1 <= int(answer) <= len(candidates):
            return candidates[int(answer) - 1]
        print(f"1부터 {len(candidates)} 사이의 번호를 입력하세요.")


def positive_number(value):
    """A finite number above zero, for targets given on the command line."""
    number = float(value)
    if not 0 < number < math.inf:
        raise argparse.ArgumentTypeError(f"양수여야 합니다: {value}")
    return number


def ratio(value):
    number = float(value)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError(f"0~1 사이여야 합니다: {value}")
    return number


def add_objective_arguments(command, default_objective):
    group = command.add_argument_group("비용 모델")
    group.add_argument("--objective", choices=OBJECTIVES, default=default_objective,
                       help="latency: 가장 빠른 장치, energy: 토큰당 에너지가 가장 적은 장치, balanced: 둘의 합, "
                            f"all: 고르지 않고 모두 (기본: {default_objective})")
    group.add_argument("--workload", default="128:128", help="대표 요청의 입력:출력 토큰 수")
    group.add_argument("--slo-ttft-ms", type=positive_number, help="첫 토큰까지의 시간 목표")
    group.add_argument("--slo-tpot-ms", type=positive_number, help="토큰 간 시간 목표")
    group.add_argument("--min-accuracy", type=ratio, help="기준 모델과의 토큰 일치율 하한 (0~1). 측정값이 없는 장치도 제외")


def slo_targets(args):
    return {name: value / 1000 for name, value in (("ttft_s", args.slo_ttft_ms), ("tpot_s", args.slo_tpot_ms))
            if value is not None}


def objective_options(args):
    """The options of cost.evaluate chosen on the command line."""
    return {"objective": args.objective, "workload": parse_workload(args.workload), "slo": slo_targets(args),
            "min_accuracy": args.min_accuracy}


def selection_from(args):
    """The device choice for prepare_plan. None keeps every usable device."""
    if args.objective == "all":
        return None
    return {**objective_options(args), "profiles": load_profiles(args.cost_profiles) if args.cost_profiles else []}


def slo_class(value):
    try:
        return parse_slo_class(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def add_routing_arguments(command):
    group = command.add_argument_group("요청 배정 (요청마다 엔진 선택)")
    group.add_argument("--policy", choices=POLICIES + PROFILE_POLICIES, default="round_robin",
                       help="자리가 있는 엔진이 여럿일 때 고르는 기준. round_robin: 차례대로, "
                            "least_load: 진행 중인 요청이 가장 적은 엔진, "
                            "fastest_first: 실제로 잰 토큰당 시간이 짧은 엔진부터, gpu_first: GPU부터(비용 프로파일과 시간 목표를 "
                            "주면 GPU에서 늦어질 요청만 다른 엔진으로), earliest_finish: 가장 먼저 끝날 것으로 예측한 엔진, "
                            "slo_energy: 시간 목표를 지키면서 에너지가 가장 적게 드는 엔진. earliest_finish와 slo_energy는 모든 엔진의 "
                            "비용 프로파일이 필요하고 목표는 --slo-ttft-ms, --slo-tpot-ms입니다. (기본: round_robin)")
    group.add_argument("--slo-class", action="append", default=[], type=slo_class, metavar="NAME=TTFT_MS:TPOT_MS",
                       help="요청 헤더 x-unified-vllm-slo-class로 고르는 시간 목표. '-'는 제한 없음 "
                            "(예: chat=500:30, batch=-:-, 여러 번 가능)")
    group.add_argument("--default-max-tokens", type=int, default=256, metavar="N",
                       help="max_tokens가 없는 요청의 출력 길이로 예측에 쓸 값 (기본: 256)")
    group.add_argument("--calibrate", action="store_true", help="끝난 요청의 실측값으로 이후 예측을 보정")
    group.add_argument("--freeze-depth", type=int, default=0, metavar="N",
                       help="동시 처리 수를 넘어 엔진에 미리 넘기는 요청 수. 0: 자리가 날 때 배정(기본), -1: 도착 즉시 배정")
    group.add_argument("--max-queue", type=int, default=1024, metavar="N",
                       help="기다릴 수 있는 요청 수. 넘으면 503 queue_full (기본: 1024)")
    group.add_argument("--decision-log", metavar="FILE",
                       help="끝난 요청마다 고른 엔진과 이유, 측정값을 한 줄씩 덧붙일 JSONL 파일 (요청 내용은 쓰지 않음)")


def routing_policy(args, plan, runtime):
    """The policy name, or a policy object for the policies that predict from cost profiles. gpu_first
    predicts only if profiles or something that needs them are given.
    """
    slo = slo_targets(args)
    if args.policy not in PROFILE_POLICIES and not (
            args.policy == "gpu_first" and (args.cost_profiles or slo or args.slo_class or args.calibrate)):
        return args.policy
    slots = {engine.spec.logical: slots_of(engine) for engine in runtime.engines}
    profiles = engine_profiles(plan, slots, load_profiles(args.cost_profiles) if args.cost_profiles else [])
    options = {"slo": slo, "classes": dict(args.slo_class), "default_max_tokens": args.default_max_tokens,
               "calibrate": args.calibrate}
    return GpuFirstPolicy(profiles, **options) if args.policy == "gpu_first" else ProfilePolicy(args.policy, profiles, **options)


def make_dispatcher(args, plan, runtime):
    if args.decision_log:
        try:
            open(args.decision_log, "a", encoding="utf-8").close()
        except OSError as exc:
            raise ConfigurationError(f"배정 기록 파일에 쓸 수 없습니다: {exc}", stage="config",
                                     action="--decision-log에 쓸 수 있는 경로를 지정하세요.") from exc
    return Dispatcher(runtime, policy=routing_policy(args, plan, runtime), freeze_depth=None if args.freeze_depth < 0 else args.freeze_depth,
                      max_queue=args.max_queue, decision_log=args.decision_log)


def run_cost(args):
    """Ranks measured devices for one workload. Needs the profile files only, not the devices."""
    profiles = load_profiles(args.profiles)
    models = sorted({profile["model"] for profile in profiles})
    if args.model:
        profiles = [profile for profile in profiles if profile["model"] == args.model]
        if not profiles:
            raise ConfigurationError(f"이 모델의 프로파일이 없습니다: {args.model}", stage="cost", action=f"측정된 모델: {models}")
    elif len(models) > 1:
        raise ConfigurationError(f"여러 모델의 프로파일이 있습니다: {models}", stage="cost",
                                 action="--model로 비교할 모델을 선택하세요.")
    options = objective_options(args)
    result = evaluate(profiles, options.pop("workload"), **options)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["selected"] else 1


def run_profile(args):
    """Starts the engines of a plan, measures them one at a time and writes one JSON per engine."""
    grid = [parse_workload(item) for item in args.grid.split(",") if item.strip()]
    if not grid or args.repeats < 1 or not 0 <= args.idle_seconds < math.inf:
        raise ConfigurationError("grid는 하나 이상, repeats는 1 이상, idle-seconds는 0 이상이어야 합니다.", stage="cost")
    if args.concurrency not in ("auto", "off") and not (args.concurrency.isdecimal() and int(args.concurrency) > 0):
        raise ConfigurationError("concurrency는 auto, off 또는 양의 정수입니다.", stage="cost")
    concurrency_workload = parse_workload(args.concurrency_workload)
    if concurrency_workload[1] < 2:
        raise ConfigurationError("concurrency-workload의 출력은 2토큰 이상이어야 합니다.", stage="cost")
    plan = prepare_plan(args.model, args.config, args.idx)
    if plan.profile.pd_disaggregation:
        raise ConfigurationError("PD 프로파일의 엔진은 단독으로 요청을 처리하지 않아 측정할 수 없습니다.", stage="cost",
                                 action="장치마다 독립 엔진을 띄우는 프로파일이나 --idx auto를 사용하세요.")
    levels = {}
    for spec in plan.engines:
        limit = spec.engine_args.get("max_model_len")
        longest = max([*grid, *([] if args.concurrency == "off" else [concurrency_workload])], key=sum)
        if type(limit) is int and sum(longest) > limit:
            raise ConfigurationError(f"{spec.logical}의 max_model_len={limit}보다 긴 측정 길이입니다: {longest[0]}:{longest[1]}",
                                     stage="cost")
        # auto: up to the number of sequences this engine runs at once.
        slots = engine_slots(spec)
        levels[spec.logical] = {"auto": slots, "off": None}.get(args.concurrency, args.concurrency)
        if slots and levels[spec.logical] and int(levels[spec.logical]) > slots:
            raise ConfigurationError(f"{spec.logical}은 동시에 {slots}개까지 처리합니다. concurrency를 줄이세요.", stage="cost")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    runtime = OnlineRuntime(plan, args.startup_timeout)
    written = []
    try:
        runtime.start()
        for engine in runtime.engines:
            level = levels[engine.spec.logical]
            artifact = plan.profile.runtimes.get(engine.spec.device.vendor, {}).get("_artifact")
            result = profile_engine(engine, plan.model, grid, repeats=args.repeats,
                                    idle_seconds=args.idle_seconds, artifact=artifact,
                                    slots=engine_slots(engine.spec), concurrency=None if level is None else int(level),
                                    concurrency_workload=concurrency_workload)
            device = engine.spec.device
            name = f"{plan.model}__{device.name}__{device.index}.json"
            path = output / name.replace("/", "--").replace(" ", "-")
            write_json(path, result)
            written.append(str(path))
            if artifact is not None:
                reference = plan.profile.runtimes[device.vendor]["artifacts"][plan.model]
                Registry(reference["registry"]).record_cost(artifact["artifact_id"], result)
    finally:
        runtime.close()
    print(json.dumps({"profiles": written}, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] == "all-smi":
        # Every later argument belongs to all-smi itself, --help included.
        from .all_smi import run
        return run(argv[1:])
    parser = argparse.ArgumentParser(prog="unified_vllm", description="이종 장치용 vLLM 프로토타입 (장치 자동 구성 또는 YAML 프로파일)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("all-smi", help="all-smi 장치 관측 화면 (tools/all-smi-npu를 빌드했으면 NPU 상세 행·패널 포함판)")
    commands.add_parser("devices", help="장치 목록 및 탐지 상태 출력 (모델 로딩 없음)")
    setup = commands.add_parser(
        "setup", help=f"이 PC의 벤더 Python 환경·컴파일 모델·장치 구성을 찾아 {LOCAL_CONFIG}에 기록 (설치·컴파일은 하지 않음)")
    setup.add_argument("--config", default=DEFAULT_CONFIG, help="저장소 설정. 읽기만 하고 고치지 않습니다.")
    setup.add_argument("--output", help=f"기록할 파일. 기본: --config 옆의 {Path(LOCAL_CONFIG).name}")
    setup.add_argument("--search", action="append", metavar="DIR",
                       help="Python 환경과 컴파일 산출물을 찾을 디렉터리(여러 번 가능). 기본: 홈과 저장소의 상위 디렉터리")
    setup.add_argument("--model", action="append", default=[], metavar="NAME",
                       help="디렉터리 이름으로 컴파일 산출물과 짝지을 원본 모델명(여러 번 가능)")
    setup.add_argument("--python", action="append", default=[], type=vendor_python, metavar="VENDOR=PATH",
                       help="이 벤더의 엔진을 띄울 Python 또는 환경 디렉터리(벤더마다 한 번). "
                            "주지 않으면 적혀 있는 값, setup을 실행한 환경, 하나뿐인 후보 순으로 쓰고 여럿이면 묻습니다.")
    setup.add_argument("--dry-run", action="store_true", help="찾은 내용만 출력하고 저장하지 않습니다.")
    compile_command = commands.add_parser("compile", help="사양 JSON을 별도 Python에서 변환·컴파일하고 산출물 등록")
    compile_command.add_argument("--spec", required=True, help="버전·대상·형상을 지정한 빌드 JSON")
    compile_command.add_argument("--registry", required=True, help="산출물 저장소 디렉터리")
    compile_command.add_argument("--python", help="PyTorch 또는 벤더 SDK가 설치된 Python 실행 파일")
    compile_command.add_argument("--timeout", type=float, default=7200)
    validate = commands.add_parser("validate-artifact", help="CA22 전체 모델을 장치에서 실행해 CPU 모델 또는 변환 전 모델과 비교")
    validate.add_argument("--id", required=True, help="compile 결과의 artifact_id")
    validate.add_argument("--registry", required=True)
    validate.add_argument("--python", help="컴파일과 같은 SDK 및 장치를 사용할 Python")
    validate.add_argument("--validation", help="prompts, max_new_tokens, atol, rtol, device, criterion(exact|hardware-delta)과 그 한도를 지정한 JSON")
    validate.add_argument("--baseline-id", help="CPU 모델 대신 같은 참조 프로파일로 만든 변환 규칙 없는 산출물과 같은 보드에서 비교 "
                                                "(변환 규칙이 만든 차이만 측정)")
    validate.add_argument("--timeout", type=float, default=7200)
    artifacts = commands.add_parser("artifacts", help="산출물 목록 또는 지정 ID의 manifest 출력 (무결성 검사 포함)")
    artifacts.add_argument("--registry", required=True)
    artifacts.add_argument("--id")
    profile = commands.add_parser("profile", help="엔진을 띄워 장치별 비용 프로파일(TTFT·TPOT·보드 전력·정확도) 측정")
    profile.add_argument("--model", required=True)
    profile.add_argument("--config")
    profile.add_argument("--idx", type=profile_index, default=AUTO)
    profile.add_argument("--output", required=True, help="프로파일 JSON을 쓸 디렉터리")
    profile.add_argument("--grid", default="128:128,512:128,128:512", help="입력:출력 토큰 수 목록 (쉼표 구분)")
    profile.add_argument("--repeats", type=int, default=3)
    profile.add_argument("--idle-seconds", type=float, default=10.0, help="유휴 전력을 재는 시간")
    profile.add_argument("--startup-timeout", type=float, default=600)
    profile.add_argument("--concurrency", default="auto",
                         help="동시 실행 측정 수준. auto(기본): 엔진의 max_num_seqs까지(정해져 있지 않으면 측정 안 함), "
                              "off: 측정 안 함, N: 1~N")
    profile.add_argument("--concurrency-workload", default="128:512", help="동시 실행 측정에 쓰는 입력:출력 토큰 수")
    cost = commands.add_parser("cost", help="측정한 비용 프로파일로 요청 길이·목표에 맞는 장치 순위 계산 (장치 불필요)")
    cost.add_argument("--profiles", required=True, help="profile이 만든 JSON 파일 또는 디렉터리")
    cost.add_argument("--model", help="여러 모델을 측정한 디렉터리에서 비교할 모델")
    add_objective_arguments(cost, "energy")
    plan_command = commands.add_parser("plan", help="호환성 검사를 거친 실행 계획 출력 (엔진 기동 없음)")
    plan_command.add_argument("--model", required=True)
    plan_command.add_argument("--config")
    plan_command.add_argument("--idx", type=profile_index, default=AUTO)
    serve = commands.add_parser("serve", help="OpenAI 호환 서버 실행")
    serve.add_argument("--model", required=True)
    serve.add_argument("--config", help=f"기본: {LOCAL_CONFIG}이 있으면 그 파일, 없으면 {DEFAULT_CONFIG}")
    serve.add_argument("--idx", type=profile_index, default=AUTO,
                       help=f"{AUTO}(기본): 발견한 장치 가운데 모델을 띄울 수 있는 것을 모두 사용. 숫자: --config의 PROFILES IDX")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--startup-timeout", type=float, default=300)
    serve.add_argument("--request-timeout", type=float, default=600)
    add_routing_arguments(serve)
    for command in (plan_command, serve):
        add_objective_arguments(command, "all")
        command.add_argument("--cost-profiles", metavar="PATH",
                             help="장치 선택(--objective)과 예측 기반 요청 배정(serve --policy)에 쓸 profile 결과 파일 또는 디렉터리. "
                                  "산출물에 기록된 측정값은 주지 않아도 씁니다.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    runtime = None
    listener = None
    previous_sigterm = None
    try:
        if args.command == "devices":
            print(json.dumps(discover_devices().to_dict(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "compile":
            result = compile_model(args.spec, registry=args.registry, python=args.python, timeout=args.timeout)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "validate-artifact":
            result = validate_artifact(args.id, registry=args.registry, python=args.python,
                                       validation=read_json(args.validation) if args.validation else None,
                                       timeout=args.timeout, baseline_id=args.baseline_id)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            report = result["baseline_validation" if args.baseline_id else "validation"]
            return 0 if report["status"] == "passed" else 1
        if args.command == "artifacts":
            store = Registry(args.registry)
            result = store.load(args.id) if args.id else store.list()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.command == "plan":
            plan = prepare_plan(args.model, args.config, args.idx, selection=selection_from(args))
            print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))
            return 0
        if args.command == "cost":
            return run_cost(args)
        if args.command == "profile":
            return run_profile(args)
        if args.command == "setup":
            if len(dict(args.python)) != len(args.python):
                parser.error("--python에 같은 벤더를 두 번 줄 수 없습니다.")
            # Ask only when run directly in a terminal. In a script it prints the candidates with
            # their commands and exits.
            choose = ask_python if interactive() else None
            result = run_setup(args.config, args.output, args.search, args.model, args.dry_run,
                               dict(args.python), choose)
            print("\n".join(result.lines))
            return 0 if result.ready else 1
        if not 0 < args.port < 65536 or args.startup_timeout <= 0 or args.request_timeout <= 0 or not all(math.isfinite(v) for v in (args.startup_timeout, args.request_timeout)):
            parser.error("port는 1~65535, timeout은 양수여야 합니다.")
        if args.freeze_depth < -1 or args.max_queue < 0 or args.default_max_tokens < 1:
            parser.error("--freeze-depth는 -1 이상, --max-queue는 0 이상, --default-max-tokens는 1 이상이어야 합니다.")
        predicting = (*PROFILE_POLICIES, "gpu_first")
        if args.policy not in predicting and (args.slo_class or args.calibrate):
            parser.error(f"--slo-class와 --calibrate는 예측할 수 있는 정책({', '.join(predicting)})에서만 씁니다.")
        listener = bind_listener(args.host, args.port)
        plan = prepare_plan(args.model, args.config, args.idx, selection=selection_from(args))
        runtime = OnlineRuntime(plan, args.startup_timeout, selector=RoundRobinSelector())

        def terminate(signum, frame):
            raise KeyboardInterrupt

        previous_sigterm = signal.signal(signal.SIGTERM, terminate)
        dispatcher = make_dispatcher(args, plan, runtime)
        app = create_app(runtime, args.request_timeout, dispatcher)
        logging.info("online address=http://%s:%s model=%s idx=%s policy=%s slots=%s (준비 완료 후 요청 처리)",
                     args.host, args.port, args.model, args.idx, dispatcher.policy, dispatcher.slots)
        server = ManagedServer(uvicorn.Config(app, host=args.host, port=args.port, log_level="info"), runtime)
        server.run(sockets=[listener])
        return 0 if server.started else 1
    except UnifiedVLLMError as exc:
        logging.error("%s", json.dumps(exc.to_dict(), ensure_ascii=False))
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if runtime is not None:
            runtime.close()
        if listener is not None:
            listener.close()
        if previous_sigterm is not None:
            signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    raise SystemExit(main())
