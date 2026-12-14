"""Build and compare the original and rewritten first MLP on one identified CA22.

The source is a locally built torch-hf artifact in the same registry. Both
TorchScript programs are loaded with their saved trace inputs, as required by
rebel.compile_from_torchscript (RBLN Python API, v0.10.4).
"""

from pathlib import Path

from .graph import _timings, _validate_comparisons, _version, _write_json
from .registry import Registry
from .spec import read_json, validate_spec


def source_probe(store, artifact_id):
    manifest = store.load(artifact_id)
    source = manifest["spec"]
    directory = store.artifact_path(artifact_id)
    if source["backend"] != "torch-hf" or source["kind"] != "model-graph" or source["dtype"] != "float32":
        raise ValueError("the source must be a float32 torch-hf model-graph artifact")
    if manifest["validation"]["status"] != "passed":
        raise ValueError("the source artifact has not passed CPU validation")
    report = read_json(directory / "pass_report.json")
    evidence = read_json(directory / "validation.json")
    if not report.get("mlp_probe") or not evidence.get("serialized_roundtrip") or evidence["status"] != "passed":
        raise ValueError("rebuild the torch-hf source with checkpoint round-trip and MLP exports enabled")
    return source, report["mlp_probe"]


def make_spec(registry, artifact_id, device):
    source, probe = source_probe(Registry(registry), artifact_id)
    return validate_spec({"schema_version": 1, "kind": "subgraph", "target": "CA22",
                          "backend": "rbln-hf-mlp", "model": source["model"], "revision": source["revision"],
                          "dtype": source["dtype"], "passes": source["passes"], "shapes": {"input": probe["shape"]},
                          "options": {"source_artifact": artifact_id, "module": probe["module"], "device": device}})


def _inspect(rebel, path):
    inspect = getattr(getattr(rebel, "RBLNCompiledModel", None), "inspect", None)
    if not callable(inspect):
        return {"available": False, "reason": "SDK does not expose RBLNCompiledModel.inspect"}
    try:
        info = inspect(str(path))
        stats = info.get("subgraph", {}).get("stats")
        if not isinstance(stats, list) or not stats:
            return {"available": False, "reason": "SDK did not report subgraph.stats"}
        return {"available": True, "npu": info.get("npu"), "compiler_version": info.get("compiler_version"),
                "subgraphs": [{key: s.get(key) for key in ("compile_id", "device_func_count", "host_op_reason")}
                              for s in stats]}
    except Exception as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}


def compile_pair(spec, output_dir, registry):
    spec = validate_spec(spec)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    options = spec["options"]
    source_id, device = options["source_artifact"], options["device"]
    if spec != make_spec(registry, source_id, device):
        raise ValueError("the requested model, rewrite, module or fixed input differs from the source artifact")
    import rebel
    import torch

    if not rebel.npu_is_available(device) or rebel.get_npu_name(device) != "RBLN-CA22":
        raise ValueError(f"CA22 validation device {device} is unavailable or has a different product")
    probe_dir = Registry(registry).artifact_path(source_id) / "probe"
    runtime = {}
    cpu = {}
    placement = {}
    for name in ("original", "transformed"):
        cpu[name] = torch.jit.load(str(probe_dir / (name + ".pt")), map_location="cpu", _restore_shapes=True).eval()
        built = rebel.compile_from_torchscript(cpu[name], npu="RBLN-CA22")
        path = output_dir / (name + ".rbln")
        built.save(str(path))
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"compiler produced no program for {name}")
        placement[name] = _inspect(rebel, path)
        runtime[name] = rebel.Runtime(str(path), device=device, tensor_type="pt")

    shape = spec["shapes"]["input"]
    settings = {"seed": 2026, "validation_samples": 5, "atol": 1e-3, "rtol": 1e-3,
                "warmup": 5, "iterations": 40}
    runners = {"original_cpu": cpu["original"], "transformed_cpu": cpu["transformed"],
               "original_npu": runtime["original"].run, "transformed_npu": runtime["transformed"].run}
    pairs = {"transformed_cpu": ("original_cpu", "transformed_cpu"),
             "original_npu": ("original_cpu", "original_npu"),
             "transformed_npu": ("original_cpu", "transformed_npu"),
             "rewrite_on_npu": ("original_npu", "transformed_npu")}
    checks = _validate_comparisons(torch, runners, pairs, shape, torch.float32, settings)
    for name, check in checks.items():
        check["scope"] = "cpu-numerical" if name == "transformed_cpu" else "npu-mlp-numerical"
        check["reference"], check["candidate"] = pairs[name]

    passed = all(check["status"] == "passed" for check in checks.values())
    metrics = None
    if passed:
        example = torch.randn(shape, generator=torch.Generator().manual_seed(settings["seed"]))
        times = _timings(torch, runtime["original"].run, runtime["transformed"].run, example, settings)
        metrics = {"scope": "synchronous single-board MLP wall time including host transfer",
                   "unit": "ms", "warmup": times["warmup"], "iterations": times["iterations"],
                   "original": times["baseline_reference"], "transformed": times["transformed_fx"]}
    validation = {"status": "passed" if passed else "failed", "scope": "npu-mlp-numerical", "device": device,
                  "target": "RBLN-CA22", "checks": checks}
    result = {"kind": "subgraph", "entrypoint": "transformed.rbln", "validation": validation,
              "versions": {"rebel-compiler": _version("rebel-compiler", rebel), "torch": str(torch.__version__)},
              "details": {"source_artifact": source_id, "module": options["module"], "shape": shape,
                          "baseline_program": "original.rbln", "metrics": metrics,
                          "compiler_placement": placement, "served": False}}
    _write_json(output_dir / "mlp_result.json", result)
    return result
