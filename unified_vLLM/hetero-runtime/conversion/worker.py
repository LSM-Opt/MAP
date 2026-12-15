"""One-shot JSON worker; accelerator imports stay outside the control process."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def _load_runtime_package() -> None:
    # The source directory has a hyphen; its installed distribution is hetero_runtime.
    runtime_dir = Path(__file__).resolve().parents[1]
    if "hetero_runtime" not in sys.modules:
        package_spec = importlib.util.spec_from_file_location(
            "hetero_runtime", runtime_dir / "__init__.py", submodule_search_locations=[str(runtime_dir)])
        if package_spec is None or package_spec.loader is None:
            raise RuntimeError("Cannot locate hetero_runtime package beside conversion worker")
        module = importlib.util.module_from_spec(package_spec)
        sys.modules["hetero_runtime"] = module
        package_spec.loader.exec_module(module)


def dispatch(operation: str, request: dict) -> dict:
    _load_runtime_package()
    spec = request["spec"]
    backend = spec.get("backend")
    if backend in {"rbln-hf-mlp", "mobilint-hf-mlp"}:
        if operation != "compile":
            raise ValueError(f"{backend} supports only the compile operation")
        output_dir = Path(request["output_dir"])
        if not output_dir.is_absolute() or not Path(request["registry"]).is_absolute():
            raise ValueError("output_dir and registry must be absolute")
        if backend == "rbln-hf-mlp":
            module = importlib.import_module("hetero_runtime.conversion.ca22_mlp")
            return module.compile_pair(spec, output_dir, request["registry"])
        module = importlib.import_module("hetero_runtime.conversion.mobilint_mlp")
        return module.compile_probe(spec, output_dir, request["registry"])
    if backend in ("torch-silu", "rbln-silu"):
        if operation != "compile":
            raise ValueError("Graph validation runs during compile; separate graph validation is unsupported")
        output_dir = Path(request["output_dir"])
        if not output_dir.is_absolute():
            raise ValueError("output_dir must be absolute")
        graph = importlib.import_module("hetero_runtime.conversion.graph")
        return graph.run_graph(spec, output_dir)
    if backend == "torch-hf":
        if operation != "compile":
            raise ValueError("torch-hf validation runs during compile")
        output_dir = Path(request["output_dir"])
        if not output_dir.is_absolute():
            raise ValueError("output_dir must be absolute")
        return importlib.import_module("hetero_runtime.conversion.hf_graph").run_hf_graph(spec, output_dir)
    if backend != "rbln-optimum":
        raise ValueError(f"Unsupported conversion backend: {backend!r}")
    vendor = importlib.import_module("hetero_runtime.conversion.vendor")
    if operation == "compile":
        output_dir = Path(request["output_dir"])
        if not output_dir.is_absolute():
            raise ValueError("output_dir must be absolute")
        return vendor.compile_model(spec, output_dir)
    if operation == "validate-baseline":
        artifact_dir, baseline_dir = Path(request["artifact_dir"]), Path(request["baseline_dir"])
        if not artifact_dir.is_absolute() or not baseline_dir.is_absolute():
            raise ValueError("artifact_dir and baseline_dir must be absolute")
        return vendor.validate_against_baseline(spec, artifact_dir, request["baseline_spec"], baseline_dir,
                                                request.get("validation", {}))
    if operation == "validate":
        artifact_dir = Path(request["artifact_dir"])
        if not artifact_dir.is_absolute():
            raise ValueError("artifact_dir must be absolute")
        return vendor.validate_model(spec, artifact_dir, request.get("validation", {}))
    raise ValueError(f"Unsupported worker operation: {operation!r}")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print("Usage: worker.py {compile|validate|validate-baseline} REQUEST.json RESPONSE.json", file=sys.stderr)
        return 2
    operation, request_path, response_path = args
    try:
        request = json.loads(Path(request_path).read_text(encoding="utf-8"))
        if not isinstance(request, dict):
            raise ValueError("Worker request must be a JSON object")
        result = dispatch(operation, request)
        if not isinstance(result, dict):
            raise RuntimeError("Backend returned a non-object result")
        response, exit_code = {"ok": True, "result": result}, 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        response, exit_code = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 1
    try:
        Path(response_path).write_text(json.dumps(response, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
