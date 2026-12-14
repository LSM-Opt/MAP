"""Optimum whole-model AOT export.

This module imports no accelerator SDK until called inside the isolated worker.
API references: docs.rbln.ai/v0.10.1/software/optimum/model_api/main_class/auto_class.html
and docs.rbln.ai/v0.10.2/software/optimum/model_api/transformers/common/common.html.
"""

from __future__ import annotations

import importlib
from importlib import metadata
import json
from pathlib import Path
import re
from typing import Any


_DISTRIBUTIONS = ("rebel-compiler", "optimum-rbln", "torch", "transformers", "vllm", "vllm-rbln")
_REQUIRED = _DISTRIBUTIONS[:4]
_SOURCE_FILE = "conversion_source.json"


def installed_versions() -> dict[str, str]:
    """Read package metadata without importing torch, vLLM, or vendor modules."""
    versions = {}
    for name in _DISTRIBUTIONS:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return versions


def _release(value: str) -> tuple[int, int, int]:
    match = re.match(r"^(\d+)\.(\d+)\.(\d+)(?:[.+-]|$)", value)
    if match is None:
        raise RuntimeError(f"Cannot determine supported SDK API from version {value!r}")
    return tuple(int(part) for part in match.groups())


def _capabilities() -> tuple[dict[str, str], Any, Any, Any]:
    versions = installed_versions()
    missing = [name for name in _REQUIRED if name not in versions]
    if missing:
        raise RuntimeError("Missing packages in the selected worker environment: " + ", ".join(missing))
    release = _release(versions["optimum-rbln"])
    if not (0, 10, 1) <= release < (0, 13, 0):
        raise RuntimeError("This backend supports the documented Optimum APIs 0.10.1 through 0.12.x; "
                           f"installed optimum-rbln is {versions['optimum-rbln']}. No packages were changed.")
    if _release(versions["rebel-compiler"]) != release:
        raise RuntimeError("rebel-compiler and optimum-rbln must have matching SDK release versions")
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    optimum = importlib.import_module("optimum.rbln")
    for module, names in ((transformers, ("AutoConfig", "AutoTokenizer", "AutoModelForCausalLM", "GenerationConfig")),
                          (optimum, ("RBLNAutoModelForCausalLM",))):
        for name in names:
            if not hasattr(module, name):
                raise RuntimeError(f"Installed SDK lacks required API {module.__name__}.{name}")
    return versions, torch, transformers, optimum


def _positive_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _check_spec(spec: dict) -> None:
    if spec.get("schema_version") != 1 or spec.get("kind") != "llm" or spec.get("backend") != "rbln-optimum":
        raise ValueError("Expected schema_version=1, kind='llm', backend='rbln-optimum'")
    for key in ("model", "revision"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(f"An explicit nonempty {key} is required")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?", spec["model"]) or Path(spec["model"]).exists():
        raise ValueError("This backend accepts Hugging Face Hub model IDs only; local checkpoints need content-hash provenance")
    if spec.get("target") != "CA22" or spec.get("dtype") != "float32":
        raise ValueError("The initial whole-model backend supports only target='CA22', dtype='float32'")
    shapes = spec.get("shapes")
    if not isinstance(shapes, dict) or set(shapes) != {"batch_size", "max_seq_len"}:
        raise ValueError("shapes must contain exactly batch_size and max_seq_len")
    _positive_int(shapes["batch_size"], "batch_size")
    _positive_int(shapes["max_seq_len"], "max_seq_len")
    options = spec.get("options", {})
    passes = spec.get("passes", [])
    if passes != []:
        raise ValueError("The whole-model backend does not apply conversion passes yet")
    if shapes["batch_size"] != 1:
        raise ValueError("The whole-model backend supports batch_size=1")
    allowed = {"tensor_parallel_size", "attn_impl", "kvcache_partition_len"}
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError("Supported options: tensor_parallel_size, attn_impl, kvcache_partition_len")
    if _positive_int(options.get("tensor_parallel_size", 1), "tensor_parallel_size") != 1:
        raise ValueError("The initial CA22 runtime integration supports tensor_parallel_size=1")
    if "attn_impl" in options and options["attn_impl"] not in ("eager", "flash_attn"):
        raise ValueError("attn_impl must be 'eager' or 'flash_attn'")
    if "kvcache_partition_len" in options:
        length = _positive_int(options["kvcache_partition_len"], "kvcache_partition_len")
        if options.get("attn_impl") != "flash_attn":
            raise ValueError("kvcache_partition_len requires explicit attn_impl='flash_attn'")
        if length > shapes["max_seq_len"]:
            raise ValueError("kvcache_partition_len must not exceed max_seq_len")


def _dtype_kw(versions: dict, torch: Any) -> dict:
    # Transformers 5 renamed the loader argument; leave the installed stack intact.
    key = "dtype" if int(versions["transformers"].split(".", 1)[0]) >= 5 else "torch_dtype"
    return {key: torch.float32}


def _compiled_files(model_dir: Path) -> list[str]:
    if not (model_dir / "rbln_config.json").is_file():
        raise RuntimeError("Optimum output is missing rbln_config.json")
    paths = sorted(model_dir.rglob("*.rbln"))
    if not paths or any(not path.is_file() or path.stat().st_size == 0 for path in paths):
        raise RuntimeError("Optimum output has no nonempty compiled .rbln programs")
    if not (model_dir / "tokenizer_config.json").is_file():
        raise RuntimeError("Optimum output is missing the saved tokenizer configuration")
    return [path.relative_to(model_dir).as_posix() for path in paths]


def compile_model(spec: dict, output_dir: Path) -> dict:
    """Compile a complete HF causal LM; never mark compilation as device validation."""
    _check_spec(spec)
    output_dir = Path(output_dir)
    model_dir = output_dir / "model"
    if model_dir.exists():
        raise ValueError(f"Refusing to overwrite existing model output: {model_dir}")
    versions, torch, transformers, optimum = _capabilities()

    config = transformers.AutoConfig.from_pretrained(
        spec["model"], revision=spec["revision"], trust_remote_code=False)
    resolved_revision = getattr(config, "_commit_hash", None)
    if not isinstance(resolved_revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", resolved_revision):
        if re.fullmatch(r"[0-9a-fA-F]{40}", spec["revision"]):
            resolved_revision = spec["revision"]
        else:
            raise RuntimeError("Could not resolve the model revision to an immutable Hub commit; "
                               "provide a full 40-character commit revision")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        spec["model"], revision=resolved_revision, trust_remote_code=False)
    options = spec.get("options", {})
    kwargs = {
        "revision": resolved_revision, "trust_remote_code": False,
        "export": True, "rbln_create_runtimes": False,
        "rbln_npu": "RBLN-CA22", "rbln_dtype": "float32",
        "rbln_batch_size": 1, "rbln_max_seq_len": spec["shapes"]["max_seq_len"],
        **_dtype_kw(versions, torch),
    }
    parallel_key = "rbln_num_devices" if _release(versions["optimum-rbln"]) >= (0, 11, 0) else "rbln_tensor_parallel_size"
    kwargs[parallel_key] = 1
    for key in ("attn_impl", "kvcache_partition_len"):
        if key in options:
            kwargs["rbln_" + key] = options[key]
    model = optimum.RBLNAutoModelForCausalLM.from_pretrained(spec["model"], **kwargs)
    model_dir.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    programs = _compiled_files(model_dir)
    provenance = {"schema_version": 1, "spec": spec, "resolved_revision": resolved_revision, "versions": versions}
    (model_dir / _SOURCE_FILE).write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "entrypoint": "model", "versions": versions,
        "validation": {"status": "unverified", "scope": "none"},
        "details": {"sdk_target": "RBLN-CA22", "compiled_programs": programs,
                    "resolved_revision": resolved_revision, "runtime_created": False,
                    "custom_passes_applied": [], "conversion": "whole-model-optimum-aot"},
    }
