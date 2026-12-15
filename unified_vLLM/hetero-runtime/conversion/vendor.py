"""Optimum whole-model AOT export and explicit, measured device validation.

This module imports no accelerator SDK until called inside the isolated worker.

A build with ``options.reference_profile`` exports the original model or a pass-rewritten one
from a recorded compile profile (profiled_build), so that both can be compared on one board.

Validation has two references. Against the CPU model (``validate_model``) it measures what the
hardware changes; against a rule-free baseline build on the same board
(``validate_against_baseline``) it measures what the conversion rules change.
API references: docs.rbln.ai/v0.10.1/software/optimum/model_api/main_class/auto_class.html
and docs.rbln.ai/v0.10.2/software/optimum/model_api/transformers/common/common.html.
"""

from __future__ import annotations

import hashlib
import importlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import re
import subprocess
from typing import Any
from uuid import UUID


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
    if passes != [] or (isinstance(options, dict) and "reference_profile" in options):
        # Profiled build: the original (no pass) and every rule variant come from one compile profile.
        if not isinstance(options, dict) or set(options) != {"reference_profile"}:
            raise ValueError("A build with passes or a reference profile requires options.reference_profile only")
        if not isinstance(options["reference_profile"], str) or not Path(options["reference_profile"]).is_absolute():
            raise ValueError("reference_profile must be the absolute path to the reference model directory")
        from .passes import PASSES as registered
        if not isinstance(passes, list) or len(set(passes)) != len(passes) or set(passes) - registered.keys():
            raise ValueError(f"passes must be distinct registered passes: {sorted(registered)}")
        if not re.fullmatch(r"[0-9a-f]{40}", spec["revision"]):
            raise ValueError("A profiled build needs the 40-character commit of its reference profile as revision")
        return
    if shapes["batch_size"] != 1:
        raise ValueError("Without a reference profile the whole-model backend supports batch_size=1")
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


def _match_reference(spec: dict, plan: dict, config: dict) -> None:
    """The build specification must describe the same model and shape as its reference profile."""
    wanted = (plan.get("model"), plan.get("revision"), config.get("batch_size"), config.get("max_seq_len"))
    actual = (spec["model"], spec["revision"], spec["shapes"]["batch_size"], spec["shapes"]["max_seq_len"])
    if wanted != actual:
        raise ValueError(f"The specification differs from its reference profile (model, revision, batch_size, "
                         f"max_seq_len): {actual} != {wanted}")


def describe_profiled_build(spec: dict, model_dir: Path) -> dict:
    """Check an exported bundle against its reference profile and add the standard unverified build provenance."""
    from . import profiled_build
    from .registry import sha256_file, write_json
    from .spec import read_json

    _check_spec(spec)
    if "reference_profile" not in spec.get("options", {}):
        raise ValueError("Expected a build specification with a reference profile")
    passes = spec.get("passes", [])
    model_dir = Path(model_dir)
    reference = Path(spec["options"]["reference_profile"]).resolve()
    plan, config, build_versions = profiled_build.reference_profile(reference)
    _match_reference(spec, plan, config)
    built_plan = read_json(model_dir / "compile-plan.json")
    if ({k: v for k, v in built_plan.items() if k != "output"} !=
            {k: v for k, v in plan.items() if k != "output"} or
            read_json(model_dir / "rbln_config.json") != config or
            read_json(model_dir / "versions.json") != build_versions):
        raise ValueError("Compiled plan, configuration or package versions differ from the reference profile")
    evidence = read_json(model_dir / profiled_build.EVIDENCE_FILE)
    expected = {"variant": "rewritten" if passes else "original", "reference_profile": str(reference), "model": spec["model"],
                "revision": spec["revision"], "passes": passes,
                "observed_projection": "gate_up_proj" if "fuse-gate-up" in passes else "gate_proj"}
    if (evidence.get("compile_complete") is not True or evidence.get("rbln_config_equal_to_reference") is not True
            or any(evidence.get(k) != v for k, v in expected.items())):
        raise ValueError("Completed whole-model export evidence must match the requested model, revision, and passes")

    # Every MLP of the model must have been traced by the vendor export, once in the prefill
    # shape and once in the decode shape; with passes, every one must carry the rewritten graph.
    calls = evidence["compile_time_calls_by_module_and_sequence_length"]
    layers = [f"model.layers.{i}.mlp" for i in range(len(calls))]
    hidden = model_dir / "config.json"
    count = read_json(hidden).get("num_hidden_layers") if hidden.is_file() else None
    shapes = ("1", str(config.get("prefill_chunk_size", 128)))
    if (not layers or set(calls) != set(layers) or (count is not None and count != len(layers))
            or any(type(calls[layer].get(length)) is not int or calls[layer][length] < 1
                   for layer in layers for length in shapes)):
        raise ValueError("Expected trace evidence for prefill and decode in every MLP of the model")
    if passes:
        recipe = evidence["rewrite"]
        graph_digest = sha256_file(model_dir / "first-mlp-after.txt")
        if (recipe["modules"] != layers or recipe["pass_counts"] != dict.fromkeys(passes, len(layers))
                or recipe["graph_sha256"] != dict.fromkeys(layers, graph_digest)):
            raise ValueError("Expected every requested pass in every MLP of the model")
    elif "rewrite" in evidence:
        raise ValueError("A build without passes must not contain rewritten modules")
    cpu = evidence["cpu_last_position_logits"]
    if (cpu["atol"] != 1e-4 or cpu["rtol"] != 1e-4 or
            [case["prompt"] for case in cpu["cases"]] != profiled_build.PROMPTS or
            any(case["allclose"] is not True or case["original_next_id"] != case["candidate_next_id"]
                for case in cpu["cases"])):
        raise ValueError("Whole-model CPU comparison evidence missing or failed")
    programs = _compiled_files(model_dir)
    if (set(programs) != set(profiled_build.program_names(config)) or
            evidence["programs"] != {name: sha256_file(model_dir / name) for name in programs}):
        raise ValueError("The compiled programs differ from the export evidence")

    versions = installed_versions()
    if any(versions.get(key) != value for key, value in build_versions.items()):
        raise RuntimeError("Installed SDK differs from the recorded build")
    provenance = {"schema_version": 1, "spec": spec, "resolved_revision": spec["revision"], "versions": versions}
    write_json(model_dir / _SOURCE_FILE, provenance)
    return {"entrypoint": "model", "versions": versions, "validation": {"status": "unverified", "scope": "none"},
            "details": {"sdk_target": "RBLN-CA22", "compiled_programs": programs,
                        "resolved_revision": spec["revision"], "runtime_created": False,
                        "custom_passes_applied": passes, "conversion": "whole-model-optimum-aot",
                        "rewrite_evidence": f"model/{profiled_build.EVIDENCE_FILE}"}}


def compile_model(spec: dict, output_dir: Path) -> dict:
    """Compile a complete HF causal LM; never mark compilation as device validation."""
    _check_spec(spec)
    output_dir = Path(output_dir)
    model_dir = output_dir / "model"
    if model_dir.exists():
        raise ValueError(f"Refusing to overwrite existing model output: {model_dir}")
    if "reference_profile" in spec.get("options", {}):
        from . import profiled_build
        passes = spec.get("passes", [])
        # Read the profile first: a mismatch should not cost a compilation of some minutes.
        plan, config, _ = profiled_build.reference_profile(spec["options"]["reference_profile"])
        _match_reference(spec, plan, config)
        profiled_build.compile_full(spec["options"]["reference_profile"], model_dir, passes)
        return describe_profiled_build(spec, model_dir)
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


CRITERIA = ("exact", "hardware-delta")
_REQUEST_KEYS = {"prompts", "max_new_tokens", "atol", "rtol", "device", "criterion", "max_abs_error",
                 "min_top1_agreement"}


def _validation_request(request: dict) -> dict:
    if not isinstance(request, dict) or set(request) - _REQUEST_KEYS:
        raise ValueError(f"Validation supports {sorted(_REQUEST_KEYS)} only")
    prompts = request.get("prompts", ["Hello", "The capital of France is"])
    if not isinstance(prompts, list) or not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
        raise ValueError("prompts must be a nonempty list of nonempty strings")
    device = request.get("device", 0)
    if type(device) is not int or device < 0:
        raise ValueError("device must be a nonnegative integer")
    result = {"prompts": prompts, "device": device,
              "max_new_tokens": _positive_int(request.get("max_new_tokens", 8), "max_new_tokens")}
    for name in ("atol", "rtol"):
        value = request.get(name, 1e-3)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
        result[name] = float(value)
    criterion = request.get("criterion", "exact")
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}")
    result["criterion"] = criterion
    limits = {"max_abs_error": (0.0, math.inf), "min_top1_agreement": (0.0, 1.0)}
    if criterion == "hardware-delta":
        # How much a board may differ from the CPU is a decision of the user. It has no default.
        for name, (low, high) in limits.items():
            value = request.get(name)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"criterion 'hardware-delta' needs an explicit {name}")
            result[name] = float(value)
    elif set(request) & set(limits):
        raise ValueError("max_abs_error and min_top1_agreement belong to criterion 'hardware-delta'")
    return result


def _device_target(device: int) -> str:
    rebel = importlib.import_module("rebel")
    if not callable(getattr(rebel, "npu_is_available", None)) or not callable(getattr(rebel, "get_npu_name", None)):
        raise RuntimeError("Installed rebel SDK lacks the documented device discovery APIs")
    if not rebel.npu_is_available(device):
        raise RuntimeError(f"RBLN device {device} is unavailable for validation")
    target = rebel.get_npu_name(device)
    if target != "RBLN-CA22":
        raise RuntimeError(f"Validation requires RBLN-CA22; device {device} reports {target!r}")
    return target


def _validation_board(device_index: int, target: str) -> dict | None:
    """Identify the unmasked SDK index in the driver's physical-device inventory."""
    from hetero_runtime.devices import canonical_name, rebellions_json

    if any(name in os.environ for name in ("RBLN_DEVICES", "RBLN_VISIBLE_DEVICES")):
        return None
    try:
        rows = json.loads(rebellions_json())["devices"]
        matches = [row for row in rows if row.get("npu") == device_index]
        if len(matches) != 1 or canonical_name(matches[0]["name"]) != canonical_name(target):
            return None
        identifier = str(UUID(matches[0]["uuid"]))
        duplicate_count = sum(str(row.get("uuid", "")).lower() == identifier for row in rows)
        if duplicate_count != 1 or UUID(identifier).int == 0:
            return None
    except (OSError, subprocess.SubprocessError, RuntimeError, ValueError, TypeError, KeyError, AttributeError):
        return None
    return {"source": "driver-uuid", "vendor": "rebellions", "identifier": identifier,
            "device_index": device_index, "target": target}


def validate_model(spec: dict, artifact_dir: Path, request: dict) -> dict:
    """Execute on NPU and CPU, comparing greedy output and first-step scores.

    The report is a bounded generation smoke test, not a full model accuracy,
    throughput, concurrent-serving, or universal shape certification.
    """
    _check_spec(spec)
    settings = _validation_request(request)
    if settings["criterion"] == "exact" and spec["shapes"]["batch_size"] != 1:
        raise ValueError("criterion 'exact' runs single prompts and needs a batch_size=1 build; "
                         "use criterion 'hardware-delta' for larger batches")
    versions, torch, transformers, optimum = _capabilities()
    model_dir = Path(artifact_dir) / "model"
    provenance = _provenance(spec, model_dir, versions)
    revision = provenance.get("resolved_revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError("Compiled model lacks a resolved immutable source revision")
    target = _device_target(settings["device"])
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer needs a pad token or eos token for generation validation")
        tokenizer.pad_token = tokenizer.eos_token
    baseline = transformers.AutoModelForCausalLM.from_pretrained(
        spec["model"], revision=revision, trust_remote_code=False, **_dtype_kw(versions, torch))
    baseline.to("cpu")
    baseline.eval()
    candidate = optimum.RBLNAutoModelForCausalLM.from_pretrained(
        str(model_dir), export=False, rbln_create_runtimes=True,
        rbln_device=settings["device"], local_files_only=True, trust_remote_code=False)
    if settings["criterion"] == "hardware-delta":
        return _hardware_delta(spec, settings, versions, torch, transformers, tokenizer, baseline, candidate,
                               target, revision)
    generation = transformers.GenerationConfig(
        do_sample=False, num_beams=1, num_return_sequences=1,
        max_new_tokens=settings["max_new_tokens"], use_cache=True,
        return_dict_in_generate=True, output_scores=True,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        bos_token_id=tokenizer.bos_token_id)
    cases = []
    with torch.inference_mode():
        for prompt in settings["prompts"]:
            encoded = tokenizer(prompt, return_tensors="pt", padding=False, truncation=False)
            inputs = {key: encoded[key] for key in ("input_ids", "attention_mask") if key in encoded}
            input_len = int(inputs["input_ids"].shape[1])
            if input_len < 1 or input_len + settings["max_new_tokens"] > spec["shapes"]["max_seq_len"]:
                raise ValueError("Validation prompt plus requested generation exceeds the compiled max_seq_len")
            # Models may supply sampling defaults even when GenerationConfig has default-valued fields.
            reference = baseline.generate(**inputs, generation_config=generation, do_sample=False, num_beams=1)
            actual = candidate.generate(**inputs, generation_config=generation, do_sample=False, num_beams=1)
            for result in (reference, actual):
                if not hasattr(result, "sequences") or not getattr(result, "scores", None):
                    raise RuntimeError("SDK generate did not provide sequences and output_scores; validation cannot be certified")
            expected_scores = reference.scores[0].detach().float().cpu()
            actual_scores = actual.scores[0].detach().float().cpu()
            same_shape = tuple(expected_scores.shape) == tuple(actual_scores.shape)
            finite = bool(torch.isfinite(expected_scores).all().item() and torch.isfinite(actual_scores).all().item())
            close = bool(same_shape and finite and torch.allclose(
                actual_scores, expected_scores, atol=settings["atol"], rtol=settings["rtol"]))
            max_error = float((actual_scores - expected_scores).abs().max().item()) if same_shape and finite else None
            if max_error is not None and not math.isfinite(max_error):
                max_error, finite, close = None, False, False
            expected_ids = reference.sequences[:, input_len:].detach().cpu()
            actual_ids = actual.sequences[:, input_len:].detach().cpu()
            nonempty = int(expected_ids.numel()) > 0 and int(actual_ids.numel()) > 0
            identical = bool(nonempty and torch.equal(expected_ids, actual_ids))
            cases.append({
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(), "input_tokens": input_len,
                "reference_token_ids": expected_ids.tolist(), "device_token_ids": actual_ids.tolist(),
                "token_ids_equal": identical, "first_step_scores_allclose": close,
                "scores_finite": finite, "score_shapes_equal": same_shape, "max_abs_error": max_error,
                "passed": identical and close,
            })
    passed = all(case["passed"] for case in cases)
    return {
        "status": "passed" if passed else "failed", "scope": "device-generation", "versions": versions,
        "device": settings["device"], "device_target": target, "resolved_revision": revision,
        "validation_board": _validation_board(settings["device"], target),
        "comparison": "CPU float32 HF vs NPU: exact greedy token IDs and first-step generation score allclose",
        "criterion": "exact",
        "atol": settings["atol"], "rtol": settings["rtol"], "max_new_tokens": settings["max_new_tokens"],
        "cases": cases,
        "limitations": "Bounded batch-1 generation smoke only; does not certify full accuracy, speed, other shapes, or vLLM serving.",
    }


def _raw_generation(transformers: Any, tokenizer: Any, max_new_tokens: int) -> Any:
    """Greedy generation that returns the unprocessed logits of every step.

    It does not stop at an end-of-sequence token, so every prompt contributes the same number of
    compared positions and the rows of a batch stay aligned.
    """
    return transformers.GenerationConfig(
        do_sample=False, num_beams=1, use_cache=True, max_new_tokens=max_new_tokens,
        return_dict_in_generate=True, output_logits=True, pad_token_id=tokenizer.pad_token_id,
        eos_token_id=None, bos_token_id=tokenizer.bos_token_id)


def _generate(model: Any, torch: Any, generation: Any, ids: Any, processors: Any = None) -> tuple[list, list]:
    """Token IDs per row and one [rows, vocabulary] logit tensor per generated position.

    ``use_model_defaults=False`` and the explicit ``do_sample=False`` keep the sampling settings a
    checkpoint ships in generation_config.json out of the run (transformers >= 4.50 merges them).
    """
    extra = {} if processors is None else {"logits_processor": processors}
    result = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=generation,
                            use_model_defaults=False, do_sample=False, num_beams=1, **extra)
    tokens = result.sequences[:, ids.shape[-1]:].detach().cpu()
    logits = getattr(result, "logits", None)
    if not logits or len(logits) != tokens.shape[-1] or tokens.shape[-1] < 1:
        raise RuntimeError("SDK generate did not return one raw logit vector per generated token; validation cannot be certified")
    return tokens.tolist(), [step.detach().float().cpu() for step in logits]


def _forcing(transformers: Any, torch: Any, rows: list, prompt_len: int) -> Any:
    """Makes greedy generation follow the given tokens, so that every step sees the reference prefix."""
    class Forced(transformers.LogitsProcessor):
        def __call__(self, input_ids, scores):
            step = input_ids.shape[-1] - prompt_len
            forced = torch.full_like(scores, float("-inf"))
            for row, tokens in enumerate(rows):
                forced[row, tokens[min(step, len(tokens) - 1)]] = 0.0
            return forced
    return transformers.LogitsProcessorList([Forced()])


def _step_errors(torch: Any, expected: list, actual: list) -> tuple[list, bool]:
    """Largest absolute logit difference per compared step and whether every value was finite."""
    errors, finite = [], True
    for left, right in zip(expected, actual):
        if tuple(left.shape) != tuple(right.shape) or not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
            finite = False
            errors.append(None)
        else:
            errors.append(float((right - left).abs().max()))
    return errors, finite and len(expected) == len(actual)


def _input_groups(prompts: list, size: int) -> list:
    """Token rows per generation call. optimum-rbln's generate() only runs the decoder of the
    compiled batch size (its block table always has that many rows), so a batch-N build is driven
    with N prompts at a time, cut to one length; prompts repeat when there are fewer than N.
    """
    if size == 1:
        return [[tokens] for tokens in prompts]
    groups = []
    for start in range(0, len(prompts), size):
        rows = [prompts[(start + index) % len(prompts)] for index in range(size)]
        shortest = min(len(tokens) for tokens in rows)
        groups.append([tokens[:shortest] for tokens in rows])
    return groups


def _hardware_delta(spec: dict, settings: dict, versions: dict, torch: Any, transformers: Any, tokenizer: Any,
                    baseline: Any, candidate: Any, target: str, revision: str) -> dict:
    """How far the board is from the CPU model, position by position, under a declared limit.

    The CPU model generates greedily. The board is then made to follow the CPU tokens (teacher
    forcing), so every position is compared on the same prefix and one early difference does not
    hide the rest. The board also generates freely, which gives the tokens a user would see.
    """
    generation = _raw_generation(transformers, tokenizer, settings["max_new_tokens"])
    size = spec["shapes"]["batch_size"]
    prompts = [tokenizer(prompt, return_tensors="pt", padding=False, truncation=False)["input_ids"][0].tolist()
               for prompt in settings["prompts"]]
    if any(not 1 <= len(tokens) <= spec["shapes"]["max_seq_len"] - settings["max_new_tokens"] for tokens in prompts):
        raise ValueError("Validation prompt plus requested generation exceeds the compiled max_seq_len")
    cases, positions, matches, worst, free_matches = [], 0, 0, 0.0, 0
    with torch.inference_mode():
        for rows in _input_groups(prompts, size):
            ids = torch.tensor(rows, dtype=torch.long)
            input_len = int(ids.shape[1])
            expected_ids, expected_logits = _generate(baseline, torch, generation, ids)
            free_ids, free_logits = _generate(candidate, torch, generation, ids)
            forced_ids, forced_logits = _generate(candidate, torch, generation, ids,
                                                  _forcing(transformers, torch, expected_ids, input_len))
            errors, finite = _step_errors(torch, expected_logits, forced_logits)
            top1 = [int(step[row].argmax()) == token
                    for row, tokens in enumerate(expected_ids) for step, token in zip(forced_logits, tokens)]
            case_error = max((error for error in errors if error is not None), default=None)
            first, _ = _step_errors(torch, expected_logits[:1], free_logits[:1])
            close = finite and first[0] is not None and bool(torch.allclose(
                free_logits[0], expected_logits[0], atol=settings["atol"], rtol=settings["rtol"]))
            passed = finite and forced_ids == expected_ids and case_error is not None and case_error <= settings["max_abs_error"]
            cases.append({
                "prompt_sha256": [hashlib.sha256(json.dumps(tokens).encode()).hexdigest() for tokens in rows],
                "batch": len(rows), "input_tokens": input_len,
                "reference_token_ids": expected_ids, "device_token_ids": free_ids,
                "token_ids_equal": free_ids == expected_ids, "first_step_scores_allclose": close,
                "scores_finite": finite, "score_shapes_equal": finite, "max_abs_error": first[0],
                "teacher_forced": {"positions": len(top1), "top1_matches": sum(top1), "max_abs_error": case_error,
                                   "step_max_abs_error": errors},
                "passed": passed})
            positions += len(top1)
            matches += sum(top1)
            free_matches += sum(a == b for left, right in zip(expected_ids, free_ids) for a, b in zip(left, right))
            worst = max(worst, case_error if case_error is not None else math.inf)
    agreement = matches / positions if positions else 0.0
    delta = {"max_abs_error": worst if math.isfinite(worst) else None, "top1_agreement": agreement,
             "positions": positions, "free_running_token_match_rate": free_matches / positions if positions else 0.0}
    passed = all(case["passed"] for case in cases) and agreement >= settings["min_top1_agreement"]
    return {
        "status": "passed" if passed else "failed", "scope": "device-generation", "versions": versions,
        "device": settings["device"], "device_target": target, "resolved_revision": revision,
        "validation_board": _validation_board(settings["device"], target),
        "comparison": "CPU float32 HF vs NPU on the CPU token prefix: raw logits of every generated position "
                      "within a declared absolute error, and a declared share of positions with the same top token",
        "criterion": "hardware-delta",
        "limits": {"max_abs_error": settings["max_abs_error"], "min_top1_agreement": settings["min_top1_agreement"]},
        "hardware_delta": delta, "decoder_batches": [size],
        "atol": settings["atol"], "rtol": settings["rtol"], "max_new_tokens": settings["max_new_tokens"],
        "cases": cases,
        "limitations": "Bounded generation on the given prompts with the decoder of the compiled batch size; the "
                       "limits are the user's, not a general accuracy guarantee. Smaller decoder programs of a "
                       "multi-batch build, speed, other shapes and vLLM serving are not covered.",
    }


def _decoder_coverage(config: dict) -> tuple[list, list]:
    """Compiled programs that generate() exercises and those it cannot reach (smaller decoders,
    which only vLLM-RBLN selects when fewer sequences are running).
    """
    size = config["batch_size"]
    others = sorted(set(config.get("decoder_batch_sizes") or [size]) - {size})
    return ["prefill", f"decoder_batch_{size}"], [f"decoder_batch_{other}" for other in others]


def _provenance(spec: dict, model_dir: Path, versions: dict) -> dict:
    """The build record of a model directory, checked against its specification and the installed SDK."""
    _compiled_files(model_dir)
    provenance = json.loads((model_dir / _SOURCE_FILE).read_text(encoding="utf-8"))
    if provenance.get("schema_version") != 1 or provenance.get("spec") != spec:
        raise ValueError(f"Compiled model provenance does not match its specification: {model_dir}")
    for name in _REQUIRED:
        if provenance.get("versions", {}).get(name) != versions[name]:
            raise RuntimeError(f"Validation environment differs from compilation for {name}")
    return provenance


def validate_against_baseline(spec: dict, artifact_dir: Path, baseline_spec: dict, baseline_dir: Path, request: dict) -> dict:
    """Run a build and its rule-free baseline on the same board and compare tokens and raw logits.

    Both come from one compile profile and differ only in the applied passes, so a difference
    here is caused by the conversion rules, not by the hardware. The prefill program and the
    decoder of the compiled batch size take part; the smaller decoders of a multi-batch build
    cannot be reached through generate() and are listed as not exercised. The models are loaded
    one after the other, because two of them may not fit on one board.
    """
    import gc

    _check_spec(spec)
    _check_spec(baseline_spec)
    settings = _validation_request(request)
    if settings["criterion"] != "exact":
        raise ValueError("A baseline comparison uses exact tokens and atol/rtol on the logits")
    if baseline_spec.get("passes", []) != []:
        raise ValueError("The baseline must be a build without conversion passes")
    same = ("model", "revision", "target", "dtype", "shapes", "options")
    if any(spec.get(key) != baseline_spec.get(key) for key in same):
        raise ValueError("The build and its baseline must share model, revision, shapes and compile profile")
    versions, torch, transformers, optimum = _capabilities()
    directories = {"baseline": Path(baseline_dir) / "model", "candidate": Path(artifact_dir) / "model"}
    _provenance(baseline_spec, directories["baseline"], versions)
    _provenance(spec, directories["candidate"], versions)
    configs = {name: json.loads((path / "rbln_config.json").read_text(encoding="utf-8")) for name, path in directories.items()}
    if configs["baseline"] != configs["candidate"]:
        raise ValueError("The build and its baseline were compiled with different configurations")
    size = configs["candidate"]["batch_size"]
    exercised, unreached = _decoder_coverage(configs["candidate"])
    target = _device_target(settings["device"])
    tokenizers = {name: transformers.AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
                  for name, path in directories.items()}
    prompts = [tokenizers["candidate"].encode(prompt) for prompt in settings["prompts"]]
    if prompts != [tokenizers["baseline"].encode(prompt) for prompt in settings["prompts"]]:
        raise ValueError("The build and its baseline tokenize the prompts differently")
    tokenizer = tokenizers["candidate"]
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise RuntimeError("Tokenizer needs a pad token or eos token for generation validation")
        tokenizer.pad_token = tokenizer.eos_token
    limit = spec["shapes"]["max_seq_len"] - settings["max_new_tokens"]
    if any(not 1 <= len(tokens) <= limit for tokens in prompts):
        raise ValueError("Validation prompt plus requested generation exceeds the compiled max_seq_len")
    inputs = _input_groups(prompts, size)
    generation = _raw_generation(transformers, tokenizer, settings["max_new_tokens"])
    outputs = {}
    for name, path in directories.items():
        model = optimum.RBLNAutoModelForCausalLM.from_pretrained(
            str(path), export=False, rbln_create_runtimes=True, rbln_device=settings["device"],
            local_files_only=True, trust_remote_code=False)
        with torch.inference_mode():
            outputs[name] = [_generate(model, torch, generation, torch.tensor(rows, dtype=torch.long)) for rows in inputs]
        del model
        gc.collect()
    cases, worst, identical = [], 0.0, True
    for rows, (base_ids, base_logits), (new_ids, new_logits) in zip(inputs, outputs["baseline"], outputs["candidate"]):
        errors, finite = _step_errors(torch, base_logits, new_logits)
        close = finite and all(bool(torch.allclose(right, left, atol=settings["atol"], rtol=settings["rtol"]))
                               for left, right in zip(base_logits, new_logits))
        case_error = max((error for error in errors if error is not None), default=None)
        same_tokens = base_ids == new_ids
        cases.append({"batch": size, "input_tokens": len(rows[0]),
                      "prompt_sha256": [hashlib.sha256(json.dumps(tokens).encode()).hexdigest() for tokens in rows],
                      "baseline_token_ids": base_ids, "device_token_ids": new_ids, "token_ids_equal": same_tokens,
                      "steps_compared": len(errors), "logits_allclose": close, "scores_finite": finite,
                      "max_abs_error": case_error, "bit_identical": finite and case_error == 0.0,
                      "passed": same_tokens and close})
        worst = max(worst, case_error if case_error is not None else math.inf)
        identical = identical and cases[-1]["bit_identical"]
    return {
        "status": "passed" if all(case["passed"] for case in cases) else "failed", "scope": "device-baseline",
        "versions": versions, "device": settings["device"], "device_target": target,
        "validation_board": _validation_board(settings["device"], target),
        "comparison": "Rule-free baseline build vs this build on the same board: identical greedy token IDs and "
                      "raw logits of every generated position allclose",
        "programs": exercised, "programs_not_exercised": unreached,
        "decoder_batches": [size], "atol": settings["atol"], "rtol": settings["rtol"],
        "max_new_tokens": settings["max_new_tokens"], "max_abs_error": worst if math.isfinite(worst) else None,
        "bit_identical": identical, "cases": cases,
        "limitations": "Shows that the conversion rules did not change the result on this board for these prompts. "
                       "How far the board is from the CPU model is the baseline's own validation.",
    }
