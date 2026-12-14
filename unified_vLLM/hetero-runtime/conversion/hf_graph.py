"""Applies registered graph passes to every gated MLP of a real Hugging Face causal LM on CPU.

The CPU experiment reloads the transformed weights and repeats the reference comparison.
An original/rewritten MLP pair is exported for a separate CA22 experiment.

Torch and transformers are imported only inside the worker process.
"""

import copy
import hashlib
from importlib import metadata
import json
from pathlib import Path
import time

from .passes import apply_passes
from .spec import validate_spec

TINY_MODELS = {
    # Random-weight model with the real Qwen3 architecture. Lets the pipeline be tested offline;
    # it says nothing about the accuracy of a trained checkpoint.
    "builtin:qwen3-tiny": dict(vocab_size=512, hidden_size=64, intermediate_size=192, num_hidden_layers=2,
                               num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                               max_position_embeddings=512),
}


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def _load(spec, torch, transformers):
    dtype = getattr(torch, spec["dtype"])
    if spec["model"] in TINY_MODELS:
        torch.manual_seed(spec["options"].get("seed", 2026))
        config = transformers.Qwen3Config(**TINY_MODELS[spec["model"]], torch_dtype=spec["dtype"])
        model = transformers.Qwen3ForCausalLM(config).to(dtype)
        revision = spec["revision"]
    else:
        key = "dtype" if int(_version("transformers").split(".", 1)[0]) >= 5 else "torch_dtype"
        model = transformers.AutoModelForCausalLM.from_pretrained(
            spec["model"], revision=spec["revision"], trust_remote_code=False, **{key: dtype})
        revision = getattr(model.config, "_commit_hash", None)
        if revision != spec["revision"]:
            raise ValueError("the loaded Hub checkpoint did not confirm the requested immutable revision")
    return model.eval(), revision


def _is_gated_mlp(module):
    return all(hasattr(module, name) for name in ("gate_proj", "up_proj", "down_proj", "act_fn"))


def _rewrite(model, passes, torch):
    """Replaces each gated MLP with its traced, rewritten GraphModule. Returns a report."""
    targets = [(name, module) for name, module in model.named_modules() if _is_gated_mlp(module)]
    if not targets:
        raise ValueError("no gated MLP (gate_proj/up_proj/down_proj/act_fn) found in the model")
    totals = {name: 0 for name in passes}
    signatures = {}
    first_before = first_after = None
    for qualified, module in targets:
        traced = torch.fx.symbolic_trace(module)
        if first_before is None:
            first_before = str(traced.graph)
        counts = apply_passes(traced, passes, torch)
        signatures[qualified] = hashlib.sha256(str(traced.graph).encode("utf-8")).hexdigest()
        if first_after is None:
            first_after = str(traced.graph)
        for name, value in counts.items():
            totals[name] += value
        parent_name, _, child = qualified.rpartition(".")
        setattr(model.get_submodule(parent_name) if parent_name else model, child, traced)
    return {"modules": [name for name, _ in targets], "module_class": type(targets[0][1]).__name__,
            "pass_counts": totals, "graph_sha256": signatures}, first_before, first_after


def _save_checkpoint(directory, model, spec, report, torch):
    directory.mkdir()
    model.config.save_pretrained(directory)
    model.generation_config.save_pretrained(directory)
    torch.save(model.state_dict(), directory / "weights.pt")
    recipe = {"format": 1, "passes": spec["passes"], "dtype": spec["dtype"],
              "graph_sha256": report["graph_sha256"]}
    (directory / "recipe.json").write_text(json.dumps(recipe, indent=2), encoding="utf-8")


def load_transformed_model(directory):
    """Reconstruct the FX modules from a saved architecture, then strictly load transformed weights."""
    import torch
    import transformers

    directory = Path(directory)
    recipe = json.loads((directory / "recipe.json").read_text(encoding="utf-8"))
    if recipe["format"] != 1 or recipe["dtype"] not in {"float32", "bfloat16"}:
        raise ValueError("unsupported saved graph format or dtype")
    config = transformers.AutoConfig.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    model = transformers.AutoModelForCausalLM.from_config(config, trust_remote_code=False).to(getattr(torch, recipe["dtype"])).eval()
    report, _, _ = _rewrite(model, recipe["passes"], torch)
    if report["graph_sha256"] != recipe["graph_sha256"]:
        raise ValueError("reconstructed FX graphs differ from the saved graphs")
    weights = torch.load(directory / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    model.generation_config = transformers.GenerationConfig.from_pretrained(directory, local_files_only=True)
    return model


def _save_probe(directory, reference, restored, module_name, tokens, torch):
    original = reference.get_submodule(module_name)
    hidden = original.gate_proj.in_features
    shape = [1, tokens, hidden]
    if tokens * hidden > 16_777_216:
        raise ValueError("MLP probe input exceeds 16M elements")
    sample = torch.zeros(shape, dtype=original.gate_proj.weight.dtype)
    directory.mkdir()
    with torch.inference_mode():
        for name, mlp in (("original", original), ("transformed", restored.get_submodule(module_name))):
            traced = torch.jit.trace(mlp.eval(), (sample,), check_trace=True)
            torch.jit.save(traced, str(directory / (name + ".pt")))
    return {"module": module_name, "shape": shape}


def _prompts(torch, vocab, lengths, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    # Skip the lowest IDs, which are often special tokens.
    low = min(16, vocab - 1)
    return [torch.randint(low, vocab, (1, length), generator=generator) for length in lengths]


def _compare(torch, reference, candidate, prompts, options):
    cases = []
    with torch.inference_mode():
        for index, ids in enumerate(prompts):
            mask = torch.ones_like(ids)
            expected = reference(input_ids=ids, attention_mask=mask).logits[:, -1].float()
            actual = candidate(input_ids=ids, attention_mask=mask).logits[:, -1].float()
            finite = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
            close = finite and bool(torch.allclose(actual, expected, atol=options["atol"], rtol=options["rtol"]))
            error = float((actual - expected).abs().max()) if finite else None
            settings = dict(max_new_tokens=options["max_new_tokens"], do_sample=False, num_beams=1,
                            pad_token_id=0, eos_token_id=None)
            ref_tokens = reference.generate(ids, attention_mask=mask, **settings)[:, ids.shape[1]:]
            new_tokens = candidate.generate(ids, attention_mask=mask, **settings)[:, ids.shape[1]:]
            same = bool(torch.equal(ref_tokens, new_tokens))
            cases.append({"case": f"prompt_{index}", "input_tokens": int(ids.shape[1]),
                          "logits_allclose": close, "max_abs_logit_error": error,
                          "greedy_tokens_equal": same, "reference_tokens": ref_tokens.tolist(),
                          "transformed_tokens": new_tokens.tolist(), "passed": close and same})
    return cases


def _forward_ms(torch, model, ids, repeats):
    with torch.inference_mode():
        model(input_ids=ids)
        times = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            model(input_ids=ids)
            times.append((time.perf_counter_ns() - start) / 1e6)
    times.sort()
    return times[len(times) // 2]


def run_hf_graph(spec, output_dir):
    import torch
    import transformers

    spec = validate_spec(spec)
    options = {"seed": 2026, "atol": 1e-4, "rtol": 1e-4, "max_new_tokens": 8,
               "prompt_lengths": [5, 17, 33], "timing_repeats": 5, **spec["options"]}
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference, revision = _load(spec, torch, transformers)
    candidate = copy.deepcopy(reference)
    report, before, after = _rewrite(candidate, spec["passes"], torch)
    if any(count == 0 for count in report["pass_counts"].values()):
        raise ValueError(f"a requested pass matched nothing: {report['pass_counts']}")
    (output_dir / "graph_before.txt").write_text(before + "\n", encoding="utf-8")
    (output_dir / "graph_after.txt").write_text(after + "\n", encoding="utf-8")
    vocab = reference.config.vocab_size
    if max(options["prompt_lengths"]) + options["max_new_tokens"] > spec["shapes"]["max_seq_len"]:
        raise ValueError("prompt length plus max_new_tokens exceeds shapes.max_seq_len")
    prompts = _prompts(torch, vocab, options["prompt_lengths"], options["seed"])
    cases = _compare(torch, reference, candidate, prompts, options)
    if all(case["passed"] for case in cases):
        _save_checkpoint(output_dir / "checkpoint", candidate, spec, report, torch)
        del candidate
        candidate = load_transformed_model(output_dir / "checkpoint")
        reload_cases = _compare(torch, reference, candidate, prompts, options)
    else:
        reload_cases = []
    validation = {"status": "passed" if reload_cases and all(case["passed"] for case in reload_cases) else "failed",
                  "scope": "cpu-whole-model", "atol": options["atol"], "rtol": options["rtol"],
                  "comparison": "HF original vs pass-rewritten model on CPU: last-position logits allclose "
                                "and identical greedy tokens", "cases": cases, "serialized_roundtrip": reload_cases}
    (output_dir / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    if validation["status"] != "passed":
        raise ValueError("whole-model CPU validation failed; see validation.json")
    ids = prompts[-1]
    metrics = {"scope": "cpu-forward-wall-time", "unit": "ms", "input_tokens": int(ids.shape[1]),
               "baseline_median_ms": _forward_ms(torch, reference, ids, options["timing_repeats"]),
               "transformed_median_ms": _forward_ms(torch, candidate, ids, options["timing_repeats"]),
               "note": "CPU only; not an NPU speedup claim."}
    probe = _save_probe(output_dir / "probe", reference, candidate, report["modules"][0],
                        options.get("probe_tokens", min(8, spec["shapes"]["max_seq_len"])), torch)
    details = {"artifact_kind": "model-graph", "whole_model": True, "served": False, "mlp_probe": probe,
               "resolved_revision": revision, **report, "metrics": metrics,
               "graphs": {"before": "graph_before.txt", "after": "graph_after.txt"},
               "checkpoint": "checkpoint", "ca22_probe_backend": "rbln-hf-mlp"}
    result = {"kind": "model-graph", "entrypoint": "checkpoint",
              "versions": {"torch": str(torch.__version__), "transformers": _version("transformers")},
              "validation": validation, "details": details}
    (output_dir / "pass_report.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    return result
