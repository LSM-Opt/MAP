"""A small, auditable graph-conversion experiment, not a whole-model compiler.

The reference computes the mathematical SiLU-and-multiply operation used by
gated MLPs.  The FX pass really replaces SiLU with sigmoid and multiplication.
It does not import vLLM or claim to convert arbitrary CUDA/Triton programs.

SDK boundary: https://docs.rbln.ai/v0.10.4/software/api/python/python_api.html
Torch and the optional RBLN SDK are imported only inside the worker operation.
"""

import copy
from importlib import metadata
import json
import math
from pathlib import Path
import statistics
import time


_DTYPES = {"float32", "float16", "bfloat16"}
_LIMIT_ELEMENTS = 16_777_216
_OPTION_NAMES = {"validation_samples", "seed", "atol", "rtol", "warmup", "iterations",
                 "validate_device", "device"}
_TOLERANCES = {"float32": (1e-6, 1e-5), "float16": (2e-3, 2e-3),
               "bfloat16": (2e-2, 2e-2)}


def _integer(value, name, minimum, maximum):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _validate_spec(spec):
    """Validate before allocating tensors or importing a hardware SDK."""
    if not isinstance(spec, dict):
        raise ValueError("graph conversion spec must be an object")
    if type(spec.get("schema_version")) is not int or spec["schema_version"] != 1:
        raise ValueError("graph conversion requires schema_version=1")
    if spec.get("kind") != "subgraph":
        raise ValueError("SiLU conversion only produces kind='subgraph'")
    backend = spec.get("backend")
    if backend not in ("torch-silu", "rbln-silu"):
        raise ValueError("unsupported SiLU backend")
    target = "cpu" if backend == "torch-silu" else "CA22"
    if spec.get("target") != target:
        raise ValueError(f"{backend} requires target={target!r}")
    if spec.get("model") != "builtin:silu-and-mul" or spec.get("revision") != "1":
        raise ValueError("only builtin:silu-and-mul revision '1' is supported")
    dtype = spec.get("dtype")
    if not isinstance(dtype, str) or dtype not in _DTYPES:
        raise ValueError("dtype must be float32, float16 or bfloat16")
    shapes = spec.get("shapes")
    if not isinstance(shapes, dict) or set(shapes) != {"input"}:
        raise ValueError("shapes must contain only the fixed 'input' shape")
    shape = shapes["input"]
    if not isinstance(shape, list) or not 1 <= len(shape) <= 6:
        raise ValueError("input shape must be a list with one to six dimensions")
    for dimension in shape:
        _integer(dimension, "input dimension", 1, _LIMIT_ELEMENTS)
    if shape[-1] % 2:
        raise ValueError("SiLU-and-multiply requires a positive, even last dimension")
    if math.prod(shape) > _LIMIT_ELEMENTS:
        raise ValueError("input exceeds the subgraph experiment's element limit")
    passes = spec.get("passes")
    if not isinstance(passes, list) or passes not in ([], ["decompose-silu-mul"]):
        raise ValueError("passes must be [] or ['decompose-silu-mul']")
    options = spec.get("options", {})
    if not isinstance(options, dict) or set(options) - _OPTION_NAMES:
        raise ValueError("unsupported graph conversion option")
    options = dict(options)
    for name, default, lower, upper in (
        ("validation_samples", 5, 2, 100), ("seed", 2026, 0, 2**63 - 1),
        ("warmup", 3, 0, 100), ("iterations", 20, 1, 1000),
        ("device", 0, 0, 1023),
    ):
        options[name] = _integer(options.get(name, default), name, lower, upper)
    atol, rtol = _TOLERANCES[dtype]
    for name, default in (("atol", atol), ("rtol", rtol)):
        value = options.get(name, default)
        try:
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{name} must be finite and nonnegative")
        options[name] = float(value)
    validate_device = options.get("validate_device", False)
    if type(validate_device) is not bool:
        raise ValueError("validate_device must be a boolean")
    options["validate_device"] = validate_device
    if backend == "torch-silu" and (validate_device or "device" in spec.get("options", {})):
        raise ValueError("device options apply only to rbln-silu")
    return list(shape), dtype, list(passes), options


def _capture(torch):
    class SiluAndMul(torch.nn.Module):
        def forward(self, x):
            halves = torch.chunk(x, 2, dim=-1)
            return torch.nn.functional.silu(halves[0]) * halves[1]

    reference = SiluAndMul().eval()
    return reference, torch.fx.symbolic_trace(reference)


def _decompose_silu(graph_module, torch):
    replacements = 0
    graph = graph_module.graph
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target is not torch.nn.functional.silu:
            continue
        inplace = node.kwargs.get("inplace", node.args[1] if len(node.args) > 1 else False)
        if inplace:
            raise ValueError("the decomposition does not support in-place SiLU")
        value = node.args[0]
        with graph.inserting_before(node):
            sigmoid = graph.call_function(torch.sigmoid, args=(value,))
            product = graph.call_function(torch.mul, args=(value, sigmoid))
        node.replace_all_uses_with(product)
        graph.erase_node(node)
        replacements += 1
    graph.lint()
    graph_module.recompile()
    return replacements


def _inputs(torch, shape, dtype, options):
    # Fixtures cover zero, both signs, saturation and a reproducible random set.
    yield "zeros", torch.zeros(shape, dtype=dtype, device="cpu")
    count = math.prod(shape)
    for name, extent in (("signed_range", 12.0), ("saturation", 80.0)):
        value = torch.linspace(-extent, extent, count, dtype=torch.float32).reshape(shape)
        yield name, value.to(dtype=dtype)
    generator = torch.Generator(device="cpu").manual_seed(options["seed"])
    for index in range(options["validation_samples"]):
        value = torch.randn(shape, generator=generator, dtype=torch.float32, device="cpu")
        yield f"random_{index}", (value * (1.0 if index % 2 == 0 else 4.0)).to(dtype=dtype)


def _comparison_case(torch, name, expected, actual, options):
    reference_finite = bool(torch.isfinite(expected).all())
    finite = reference_finite and bool(torch.isfinite(actual).all())
    same_shape = actual.shape == expected.shape
    same_dtype = actual.dtype == expected.dtype
    elements = expected.numel()
    reference = expected.double()
    case = {"case": name, "passed": False, "finite": finite,
            "shape_matches": same_shape, "dtype_matches": same_dtype, "elements": elements,
            "max_abs_reference": float(reference.abs().max()) if elements and reference_finite else None,
            "max_abs_error": None, "relative_l2_error": None, "violating_elements": None}
    if not same_shape:
        return case

    # Keep torch.allclose's dtype-specific pass criterion and count its failing elements.
    if same_dtype:
        close = torch.isclose(actual, expected, atol=options["atol"], rtol=options["rtol"])
        if not finite:
            close &= torch.isfinite(actual) & torch.isfinite(expected)
        case["violating_elements"] = int((~close).sum())
        case["passed"] = finite and case["violating_elements"] == 0
    if finite:
        difference = actual.double() - reference
        case["max_abs_error"] = float(difference.abs().max()) if elements else 0.0
        if case["max_abs_error"] == 0:
            case["relative_l2_error"] = 0.0
        elif case["max_abs_reference"]:
            case["relative_l2_error"] = float(torch.linalg.vector_norm(difference) /
                                              torch.linalg.vector_norm(reference))
    return case


def _validate_comparisons(torch, runners, pairs, shape, dtype, options):
    """Run each implementation once per fixture and compare those same outputs in every pair."""
    cases = {name: [] for name in pairs}
    with torch.inference_mode():
        for case_name, value in _inputs(torch, shape, dtype, options):
            outputs = {}
            for name, run in runners.items():
                output = run(value)
                if isinstance(output, (tuple, list)) and len(output) == 1:
                    output = output[0]
                if not isinstance(output, torch.Tensor):
                    raise ValueError(f"{name} validation output must be a torch.Tensor")
                outputs[name] = output.detach().to(device="cpu", copy=True)
            for name, (reference, candidate) in pairs.items():
                cases[name].append(_comparison_case(torch, case_name, outputs[reference], outputs[candidate], options))
    return {name: {"status": "passed" if all(case["passed"] for case in items) else "failed",
                   "scope": "cpu-numerical", "sample_count": len(items),
                   "random_samples": options["validation_samples"], "seed": options["seed"],
                   "atol": options["atol"], "rtol": options["rtol"], "cases": items}
            for name, items in cases.items()}


def _validate_candidate(torch, reference, candidate, shape, dtype, options):
    runners = {"reference": reference, "candidate": candidate}
    return _validate_comparisons(torch, runners, {"candidate": ("reference", "candidate")},
                                 shape, dtype, options)["candidate"]


def _timings(torch, reference, candidate, value, options):
    # Alternating order avoids always assigning the first/warmest slot to one side.
    times = {"baseline_reference": [], "transformed_fx": []}
    functions = {"baseline_reference": reference, "transformed_fx": candidate}
    with torch.inference_mode():
        for _ in range(options["warmup"]):
            reference(value)
            candidate(value)
        for iteration in range(options["iterations"]):
            order = list(functions) if iteration % 2 == 0 else list(reversed(functions))
            for name in order:
                start = time.perf_counter_ns()
                functions[name](value)
                times[name].append((time.perf_counter_ns() - start) / 1_000_000)
    return {"scope": "cpu-python-module-wall-time", "unit": "ms",
            "warmup": options["warmup"], "iterations": options["iterations"],
            "torch_threads": torch.get_num_threads(),
            "note": "CPU eager/FX timings only; no NPU measurement or speedup claim.",
            **{name: {"median_ms": statistics.median(values),
                      "mean_ms": statistics.mean(values), "min_ms": min(values)}
               for name, values in times.items()}}


def _version(distribution, module=None):
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return str(getattr(module, "__version__", "unknown"))


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def run_graph(spec: dict, output_dir: Path) -> dict:
    """Write a validated partial graph artifact; raise on any validation failure.

    Caller owns transaction staging/publication. A successful CPU validation is
    not authorization to serve this artifact as a language model or on an NPU.
    """
    shape, dtype_name, passes, options = _validate_spec(spec)
    import torch

    dtype = getattr(torch, dtype_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference, before = _capture(torch)
    transformed = copy.deepcopy(before)
    replacements = _decompose_silu(transformed, torch) if passes else 0
    if passes and replacements != 1:
        raise ValueError(f"expected exactly one SiLU rewrite, got {replacements}")
    for name, module in (("before", before), ("after", transformed)):
        (output_dir / f"graph_{name}.txt").write_text(str(module.graph) + "\n", encoding="utf-8")
        (output_dir / f"graph_{name}.py").write_text(module.code, encoding="utf-8")

    validation = _validate_candidate(torch, reference, transformed, shape, dtype, options)
    validation["checks"] = {"fx": copy.deepcopy(validation)}
    _write_json(output_dir / "validation.json", validation)
    if validation["status"] != "passed":
        raise ValueError("CPU graph numerical validation failed; see validation.json")

    generator = torch.Generator(device="cpu").manual_seed(options["seed"])
    example = torch.randn(shape, generator=generator, dtype=torch.float32).to(dtype=dtype)
    if callable(getattr(getattr(torch, "export", None), "save", None)):
        exported = torch.export.export(transformed, (example,))
        entrypoint = "model.pt2"
        torch.export.save(exported, output_dir / entrypoint)
        restored = torch.export.load(output_dir / entrypoint).module()
        artifact_format = "torch-export"
    else:
        # Compatibility path for older PyTorch only; real export errors fail loudly.
        exported = torch.jit.trace(transformed, (example,), check_trace=True)
        entrypoint = "model.pt"
        torch.jit.save(exported, str(output_dir / entrypoint))
        restored = torch.jit.load(str(output_dir / entrypoint), map_location="cpu")
        artifact_format = "torchscript"
    restored_check = _validate_candidate(torch, reference, restored, shape, dtype, options)
    validation["checks"]["serialized_roundtrip"] = restored_check
    validation["status"] = restored_check["status"]
    _write_json(output_dir / "validation.json", validation)
    if restored_check["status"] != "passed":
        raise ValueError("serialized graph numerical validation failed; see validation.json")

    versions = {"torch": str(torch.__version__)}
    metrics = _timings(torch, reference, transformed, example, options)
    details = {"artifact_kind": "subgraph", "whole_model": False,
               "operation": "silu(first_half(x)) * second_half(x)",
               "input_shape": shape, "output_shape": [*shape[:-1], shape[-1] // 2],
               "dtype": dtype_name, "passes": passes,
               "pass_counts": {"decompose-silu-mul": replacements},
               "graphs": {"before": "graph_before.txt", "after": "graph_after.txt"},
               "portable_artifact": entrypoint, "portable_format": artifact_format,
               "metrics": metrics, "device_validation_requested": options["validate_device"]}

    if spec["backend"] == "rbln-silu":
        import rebel

        versions["rebel-compiler"] = _version("rebel-compiler", rebel)
        started = time.perf_counter()
        compiled = rebel.compile_from_torch(
            transformed, [("x", shape, dtype_name)], npu="RBLN-CA22", tensor_parallel_size=1)
        entrypoint = "subgraph.rbln"
        compiled.save(str(output_dir / entrypoint))
        if not (output_dir / entrypoint).is_file() or (output_dir / entrypoint).stat().st_size == 0:
            raise ValueError("RBLN compiler did not write a nonempty subgraph artifact")
        details["compile_seconds"] = time.perf_counter() - started
        details["compile_target"] = "RBLN-CA22"
        details["npu_execution_verified"] = False
        if options["validate_device"]:
            device = options["device"]
            if not rebel.npu_is_available(device):
                raise ValueError(f"RBLN validation device {device} is unavailable")
            detected = rebel.get_npu_name(device)
            if detected != "RBLN-CA22":
                raise ValueError(f"device validation requires RBLN-CA22, found {detected!r}")
            runtime = rebel.Runtime(str(output_dir / entrypoint), device=device, tensor_type="pt")
            device_check = _validate_candidate(torch, reference, runtime.run, shape, dtype, options)
            device_check.update(scope="npu-subgraph-numerical", device=device, target=detected)
            validation["checks"]["npu"] = device_check
            validation["status"] = device_check["status"]
            validation["scope"] = "npu-subgraph-numerical"
            _write_json(output_dir / "validation.json", validation)
            if device_check["status"] != "passed":
                raise ValueError("NPU subgraph numerical validation failed; see validation.json")
            details["npu_execution_verified"] = True

    result = {"kind": "subgraph", "entrypoint": entrypoint, "versions": versions,
              "validation": validation, "details": details}
    _write_json(output_dir / "graph_result.json", result)
    return result
