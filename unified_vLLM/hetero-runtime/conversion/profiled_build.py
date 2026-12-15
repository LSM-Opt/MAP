"""Whole-model CA22 export with conversion passes, from a recorded compile profile.

A *reference profile* is the directory of an earlier Optimum-RBLN build with its compile request
(compile-plan.json), effective configuration (rbln_config.json) and SDK versions (versions.json).
Building the original model and every rule variant from the same profile is what makes them
comparable on a board: they differ only in the registered passes applied to the gated MLPs.
tools/make_ca22_reference.py creates one for a decoder-only model on a single board.
"""

from collections import Counter
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import time

from .hf_graph import _rewrite
from .registry import sha256_file, write_json


PROMPTS = ["The capital of France is", "서울의 수도권 지하철은", "Write a Python function that adds two integers."]
VERSIONED = ("rebel-compiler", "optimum-rbln", "vllm-rbln", "transformers", "torch")
EVIDENCE_FILE = "rewrite-evidence.json"


def program_names(config):
    """Compiled programs a profile produces: one prefill and one decoder per decode batch size."""
    sizes = config.get("decoder_batch_sizes") or [config["batch_size"]]
    return ["prefill.rbln", *[f"decoder_batch_{size}.rbln" for size in sorted(sizes)]]


def reference_profile(reference_dir):
    """Read and check a recorded single-board CA22 compile request and its effective configuration."""
    reference_dir = Path(reference_dir)
    plan = json.loads((reference_dir / "compile-plan.json").read_text())
    config = json.loads((reference_dir / "rbln_config.json").read_text())
    versions = json.loads((reference_dir / "versions.json").read_text())
    if set(versions) != set(VERSIONED) or any(not isinstance(value, str) for value in versions.values()):
        raise ValueError(f"Reference profile must record the versions of {sorted(VERSIONED)}: {versions}")
    if plan.get("dtype") != "float32" or not all(isinstance(plan.get(key), str) and plan[key] for key in ("model", "revision")):
        raise ValueError("Expected a pinned float32 compile plan with model and revision")
    requested = plan.get("rbln_config") or {}
    if (requested.get("npu"), requested.get("tensor_parallel_size"), requested.get("create_runtimes")) != ("RBLN-CA22", 1, False):
        raise ValueError("Expected a single-board RBLN-CA22 compile request that opens no device")
    sizes = sorted(requested.get("decoder_batch_sizes") or [])
    if type(requested.get("batch_size")) is not int or not sizes or sizes[-1] != requested["batch_size"]:
        raise ValueError("Expected decoder_batch_sizes that end at batch_size")
    expected = {"dtype": "float32", "batch_size": requested["batch_size"], "max_seq_len": requested.get("max_seq_len"),
                "prefill_chunk_size": requested.get("prefill_chunk_size"), "phases": ["prefill", "decode"]}
    if any(config.get(key) != value for key, value in expected.items()) or sorted(config.get("decoder_batch_sizes", [])) != sizes:
        raise ValueError("The effective configuration differs from the compile request of the reference profile")
    programs = {(s["compiled_model_name"], s["npu"], s["tensor_parallel_size"], tuple(s["input_info"][0][1]))
                for s in config["_compile_cfgs"]}
    wanted = {("prefill", "RBLN-CA22", 1, (1, requested["prefill_chunk_size"])),
              *[(f"decoder_batch_{size}", "RBLN-CA22", 1, (size, 1)) for size in sizes]}
    if programs != wanted:
        raise ValueError("Expected one CA22 prefill program and one decoder program per decode batch size")
    return plan, config, versions


def model_class(config):
    """The Optimum-RBLN model class that produced the profile (RBLNQwen3ForCausalLM for Qwen3)."""
    import optimum.rbln
    name = str(config.get("cls_name", ""))
    if not name.startswith("RBLN") or not name.endswith("Config") or not hasattr(optimum.rbln, name[:-len("Config")]):
        raise ValueError(f"Unsupported model class in the reference profile: {name!r}")
    return getattr(optimum.rbln, name[:-len("Config")])


def compile_full(reference_dir, output, passes):
    """Write one ready-to-serve bundle and its export evidence under a fresh output path.

    Without ``passes`` the original model is exported in the same way.
    """
    passes = list(passes)
    variant = "rewritten" if passes else "original"
    reference_dir = Path(reference_dir).resolve()
    output = Path(output).resolve()
    import torch
    from transformers import AutoTokenizer

    plan, config, recorded_versions = reference_profile(reference_dir)
    versions = {name: version(name) for name in recorded_versions}
    if versions != recorded_versions:
        raise ValueError(f"SDK versions differ from the reference profile: {versions} vs {recorded_versions}")
    model_id, revision = plan["model"], plan["revision"]
    exporter = model_class(config)
    chunk = config["prefill_chunk_size"]

    staging = output.with_name(output.name + ".partial")
    if output.exists() or staging.exists():
        raise FileExistsError(f"Choose a fresh destination: {output}")
    staging.mkdir(parents=True)
    plan["output"] = str(output)
    write_json(staging / "compile-plan.json", plan)
    write_json(staging / "versions.json", versions)
    report = {"variant": variant, "reference_profile": str(reference_dir), "model": model_id, "revision": revision,
              "passes": passes, "compile_complete": False}
    evidence = staging / EVIDENCE_FILE
    write_json(evidence, report)
    kwargs = {"local_files_only": True, "revision": revision, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
    rbln_config, _ = exporter.prepare_rbln_config(rbln_config=plan["rbln_config"])
    model = exporter.get_pytorch_model(
        model_id, torch_dtype=plan["dtype"], rbln_config=rbln_config, **kwargs).eval()
    if model.config._commit_hash != revision or model.dtype != torch.float32:
        raise ValueError("CPU source revision or dtype mismatch")
    token_ids = [tokenizer.encode(prompt, return_tensors="pt") for prompt in PROMPTS]

    def final_logits():
        with torch.inference_mode():
            return [model(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[0, -1].clone()
                    for tokens in token_ids]

    before = final_logits()
    layers = [f"model.layers.{i}.mlp" for i in range(model.config.num_hidden_layers)]
    if passes:
        recipe, graph_before, graph_after = _rewrite(model, passes, torch)
        if recipe["modules"] != layers or recipe["pass_counts"] != dict.fromkeys(passes, len(layers)):
            raise ValueError("Expected every requested pass in every MLP")
        report["rewrite"] = recipe
        (staging / "first-mlp-before.txt").write_text(graph_before)
        (staging / "first-mlp-after.txt").write_text(graph_after)
    report["mlp_module_type"] = type(model.get_submodule(layers[0])).__name__
    cases = []
    for prompt, ids, expected, actual in zip(PROMPTS, token_ids, before, final_logits()):
        cases.append({"prompt": prompt, "input_ids": ids[0].tolist(),
                      "allclose": torch.allclose(expected, actual, atol=1e-4, rtol=1e-4),
                      "max_abs_error": float((expected - actual).abs().max()),
                      "original_next_id": int(expected.argmax()), "candidate_next_id": int(actual.argmax())})
    report["cpu_last_position_logits"] = {"atol": 1e-4, "rtol": 1e-4, "cases": cases}
    write_json(evidence, report)
    if not all(c["allclose"] and c["original_next_id"] == c["candidate_next_id"] for c in cases):
        raise ValueError(f"CPU whole-model comparison failed: {evidence}")

    # Observe the actual projection modules invoked during the vendor's full-model graph capture.
    # Only Python-side metadata is touched; callbacks return None and leave tensor values unchanged.
    lengths = {name: Counter() for name in layers}
    def observe(name):
        def count(module, args):
            lengths[name][int(args[0].shape[-2])] += 1
        return count

    t0 = time.monotonic()
    with ExitStack() as hooks:
        # The fused projection exists only after fuse-gate-up; every other variant keeps gate_proj.
        projection = "gate_up_proj" if "fuse-gate-up" in passes else "gate_proj"
        for name in layers:
            handle = model.get_submodule(f"{name}.{projection}").register_forward_pre_hook(observe(name))
            hooks.callback(handle.remove)
        try:
            exporter.from_model(
                model, rbln_config=rbln_config, model_save_dir=staging, preprocessors=[tokenizer])
        finally:
            report["compile_seconds"] = time.monotonic() - t0
            report["observed_projection"] = projection
            report["compile_time_calls_by_module_and_sequence_length"] = {
                name: {str(k): n for k, n in counts.items()} for name, counts in lengths.items()}
            write_json(evidence, report)
    if not all(counts[1] > 0 and counts[chunk] > 0 for counts in lengths.values()):
        raise ValueError(f"Missing decode or prefill projection observation: {evidence}")
    new_config = json.loads((staging / "rbln_config.json").read_text())
    if new_config != config:
        changed = [k for k in set(config) | set(new_config) if new_config.get(k) != config.get(k)]
        raise ValueError(f"The compiled configuration differs from the reference profile: {changed}")
    report["rbln_config_equal_to_reference"] = True
    report["programs"] = {name: sha256_file(staging / name) for name in program_names(config)}
    report["compile_complete"] = True
    write_json(evidence, report)
    staging.rename(output)
    print(f"Compiled {variant} full model: {output}", flush=True)


def evidence_summary(model_dir):
    """What the registry shows as conversion evidence: which rules reached the compiler input.

    Derived from the export evidence inside the (content-addressed) payload. None for a build
    that has no such file, such as a plain Optimum export.
    """
    path = Path(model_dir) / EVIDENCE_FILE
    if not path.is_file():
        return None
    evidence = json.loads(path.read_text(encoding="utf-8"))
    calls = evidence.get("compile_time_calls_by_module_and_sequence_length", {})
    lengths = sorted({int(length) for counts in calls.values() for length in counts})
    rewrite = evidence.get("rewrite") or {}
    cpu = evidence.get("cpu_last_position_logits", {}).get("cases", [])
    return {
        "source": f"model/{EVIDENCE_FILE}", "variant": evidence.get("variant"), "passes": evidence.get("passes", []),
        "reference_profile": evidence.get("reference_profile"),
        "modules": len(calls), "module_class": rewrite.get("module_class"),
        "rewritten_modules": len(rewrite.get("modules", [])), "pass_counts": rewrite.get("pass_counts", {}),
        "distinct_graphs": len(set(rewrite.get("graph_sha256", {}).values())),
        "observed_projection": evidence.get("observed_projection"),
        # Sequence lengths at which the observed projection of every MLP was traced by the vendor
        # export: the prefill chunk and the single decode token.
        "traced_sequence_lengths": lengths,
        "modules_traced_at_every_length": sum(all(counts.get(str(length), 0) > 0 for length in lengths)
                                              for counts in calls.values()),
        "cpu_equivalence": {"cases": len(cpu), "all_close": all(case.get("allclose") for case in cpu) if cpu else None,
                            "max_abs_error": max((case.get("max_abs_error", 0.0) for case in cpu), default=None)},
        "programs": evidence.get("programs", {}), "compile_seconds": evidence.get("compile_seconds"),
        "compile_complete": evidence.get("compile_complete"),
    }
