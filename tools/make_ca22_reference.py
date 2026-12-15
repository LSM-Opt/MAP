"""Compile an original model for one CA22 and record the request as a reference profile.

Builds with ``options.reference_profile`` (the original model and every set of conversion passes)
repeat this request, so that they differ only in the passes. Run it with the Python that has
Optimum-RBLN; compilation needs no board. The output directory is also an ordinary compiled model.
"""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import re

PACKAGES = ("rebel-compiler", "optimum-rbln", "vllm-rbln", "transformers", "torch")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model ID")
    parser.add_argument("--revision", required=True, help="40-character commit of the model")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--batch-size", type=int, default=1, help="sequences the engine runs at once")
    parser.add_argument("--decoder-batches", help="comma-separated decoder batch sizes; default: powers of two up to batch-size")
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--block-size", type=int, default=4096, help="KV cache block and partition length")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("--revision must be a 40-character commit, so that later builds use the same weights")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.block_size < 1 or args.max_seq_len < 2 * args.block_size or args.max_seq_len % args.block_size:
        parser.error("--max-seq-len must be a multiple of --block-size and at least twice as long")
    return args


def compile_plan(args):
    """The compile request in the format that conversion.profiled_build reads."""
    sizes = ({int(size) for size in args.decoder_batches.split(",")} if args.decoder_batches
             else {2 ** power for power in range(args.batch_size.bit_length())})
    sizes = sorted(sizes | {args.batch_size})
    if sizes[0] < 1 or sizes[-1] > args.batch_size:
        raise SystemExit("decoder batch sizes must be between 1 and --batch-size")
    return {"model": args.model, "revision": args.revision, "output": str(args.out.resolve()), "dtype": "float32",
            "rbln_config": {"batch_size": args.batch_size, "decoder_batch_sizes": sizes, "max_seq_len": args.max_seq_len,
                            "tensor_parallel_size": 1, "npu": "RBLN-CA22", "create_runtimes": False,
                            "kvcache_partition_len": args.block_size, "kvcache_block_size": args.block_size,
                            "kvcache_num_blocks": 0, "prefill_chunk_size": 128}}


def main(argv=None):
    args = arguments(argv)
    plan = compile_plan(args)
    output = args.out.resolve()
    staging = output.with_name(output.name + ".partial")
    if output.exists() or staging.exists():
        raise SystemExit(f"Choose a new --out; this exists: {output if output.exists() else staging}")
    versions = {name: version(name) for name in PACKAGES}
    from optimum.rbln import RBLNAutoModelForCausalLM
    from transformers import AutoTokenizer
    staging.mkdir(parents=True)
    source = {"revision": args.revision, "local_files_only": args.local_files_only, "trust_remote_code": False}
    model = RBLNAutoModelForCausalLM.from_pretrained(
        args.model, export=True, torch_dtype="float32", rbln_config=dict(plan["rbln_config"]), **source)
    model.save_pretrained(staging)
    AutoTokenizer.from_pretrained(args.model, **source).save_pretrained(staging)
    for name, value in (("compile-plan.json", plan), ("versions.json", versions)):
        (staging / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    staging.rename(output)
    print(f"Reference profile: {output}")


if __name__ == "__main__":
    main()
