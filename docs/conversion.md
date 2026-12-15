<p align="right">
  <a href="conversion.md"><img alt="English" src="https://img.shields.io/badge/English-1f6feb?style=for-the-badge"></a>
  <a href="conversion.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-8c959f?style=for-the-badge"></a>
</p>

# Model conversion guide

Unified-vLLM can prepare a model for an NPU before serving it: convert → compile → validate → register → serve. Every step is explicit. Serving never compiles a model, and a build that has not been validated on a board cannot be served through this path.

- [What is supported](#what-is-supported)
- [How a build runs](#how-a-build-runs)
- [1. Convert on the CPU](#1-convert-on-the-cpu)
- [2. Try one MLP on an NPU](#2-try-one-mlp-on-an-npu)
- [3. Compile a whole model for CA22](#3-compile-a-whole-model-for-ca22)
- [4. Validate it on the board](#4-validate-it-on-the-board)
- [5. Serve the artifact](#5-serve-the-artifact)
- [Apply conversion passes to a whole model](#apply-conversion-passes-to-a-whole-model)
- [Python API](#python-api)
- [Adding a conversion pass](#adding-a-conversion-pass)
- [Limits](#limits)

## What is supported

| `backend` | Input | Result | Needs |
| --- | --- | --- | --- |
| `torch-silu` | Built-in SiLU-and-multiply operation | Rewritten graph, checked on the CPU | PyTorch |
| `rbln-silu` | The same operation | Program for CA22; optional check on the board | PyTorch, Rebellions SDK |
| `torch-hf` | Hugging Face causal LM | Model with rewritten MLPs, checked on the CPU | PyTorch, Transformers |
| `rbln-hf-mlp` | One MLP from a `torch-hf` artifact | Original and rewritten programs compared on one CA22 | PyTorch, Rebellions SDK |
| `mobilint-hf-mlp` | One MLP from a `torch-hf` artifact | MXQ file for MLA100; compilation only | PyTorch, qb Compiler 1.4 |
| `rbln-optimum` | Hugging Face causal LM | Whole model for one CA22 that can be served | Optimum-RBLN 0.10.1–0.12.x |

Two conversion passes are registered for the gated MLP of Llama, Qwen2 and Qwen3 models:

- `decompose-silu` replaces `silu(x)` with `x * sigmoid(x)`.
- `fuse-gate-up` merges the gate and up projections into one matrix multiplication.

`rbln-optimum` compiles the original model unless you give it a [reference profile](#apply-conversion-passes-to-a-whole-model), which is needed for passes and for batch sizes above one.

## How a build runs

A build is described by a JSON specification; examples are in [configs/](../configs). `--python` selects the interpreter that has PyTorch or the vendor SDK. The conversion runs there in a separate process, and the gateway environment needs neither. Without `--python`, the interpreter running the command is used. Nothing installs or upgrades an SDK.

Results go to the directory given by `--registry`:

- `artifacts/<ID>/` holds the files and `manifest.json`. The ID is the SHA-256 of the specification, versions and file hashes, so a changed file is detected when the artifact is used.
- `jobs/<job>/` holds the request, the response and `worker.log`. When a numerical check fails, its report (`validation.json` or `rewrite-evidence.json`) is kept here and nothing is registered.

## 1. Convert on the CPU

This needs PyTorch and Transformers but no accelerator. `builtin:qwen3-tiny` is a small random model with the Qwen3 architecture.

```bash
unified_vllm compile \
  --spec configs/conversion_qwen3_passes_cpu.json \
  --registry ./artifacts \
  --python /absolute/path/to/torch-env/bin/python
```

The converted model must give the same last-position logits within a tolerance and the same greedy tokens as the original, before and after it is saved and reloaded. For a model from the Hub, set `revision` to its 40-character commit.

List the registry, or check the files of one artifact and print its manifest:

```bash
unified_vllm artifacts --registry ./artifacts
unified_vllm artifacts --registry ./artifacts --id ARTIFACT_ID
```

## 2. Try one MLP on an NPU

On CA22, write a specification from the artifact of step 1 and compile it. Use the environment in which Unified-vLLM is installed for the first command:

```bash
python tools/make_ca22_mlp_spec.py --registry ./artifacts --source ARTIFACT_ID --device 0 --out mlp-ca22.json
unified_vllm compile --spec mlp-ca22.json --registry ./artifacts --python /absolute/path/to/rbln-env/bin/python
```

`validation.checks` in the result separates the causes of a difference:

| Check | Compares |
| --- | --- |
| `transformed_cpu` | The rewrite, on the CPU |
| `original_npu`, `transformed_npu` | Each program on the board with the original on the CPU |
| `rewrite_on_npu` | The rewrite, on the board |

CA22 computes in 16-bit precision, so the two comparisons with the float32 CPU result can fail while `rewrite_on_npu` passes. That pattern means that the difference comes from the board's precision, not from the conversion. The same applies to `rbln-silu` with `"validate_device": true`.

For MLA100, create the specification in Python:

```python
import json
from hetero_runtime.conversion.mobilint_mlp import make_spec

with open("mlp-mla100.json", "w") as stream:
    json.dump(make_spec("./artifacts", "ARTIFACT_ID"), stream, indent=2)
```

Then run `unified_vllm compile` with a Python that has qb Compiler 1.4. The compiler uses random calibration data, so the result only shows whether the graph compiles. It stays `unverified`.

## 3. Compile a whole model for CA22

```bash
unified_vllm compile \
  --spec configs/conversion_qwen3_ca22.json \
  --registry ./artifacts \
  --python /absolute/path/to/rbln-env/bin/python
```

Without a reference profile the supported shape is float32, batch size 1 and one board. A branch such as `main` is resolved to its commit when the build starts, and the commit is recorded. The artifact is registered as `unverified`.

## 4. Validate it on the board

```bash
unified_vllm validate-artifact \
  --id ARTIFACT_ID \
  --registry ./artifacts \
  --python /absolute/path/to/rbln-env/bin/python \
  --validation configs/conversion_validation_hardware.json
```

This loads the original model on the CPU and the compiled model on the board, so the host needs memory for both. Use the same SDK environment as for compilation. The command exits with `1` unless the result is `passed`.

| `criterion` | Passes when | Use |
| --- | --- | --- |
| `exact` (default) | Generated tokens are identical and first-step scores are within `atol`/`rtol` | Strict check for batch size 1; a 16-bit board normally does not meet it |
| `hardware-delta` | On the CPU's own token prefix, every logit is within `max_abs_error` and at least `min_top1_agreement` of the positions agree on the top token | Accept a stated difference from the CPU |

`hardware-delta` has no default limits. The values in the example file are a starting point for a trial, not an accuracy target; choose them for your model and task. The measured difference is stored in the manifest with the limits.

## 5. Serve the artifact

Copy [configs/meta_artifact.example.yaml](../configs/meta_artifact.example.yaml) to a local file and fill in the Python path, registry and ID:

```yaml
BASE: meta_demo.yaml
RUNTIMES:
  rebellions:
    python: /absolute/path/to/rbln-env/bin/python
    artifacts:
      Qwen/Qwen3-0.6B:
        registry: /absolute/path/to/artifacts
        id: ARTIFACT_ID
    engine_args:
      max_model_len: 4096
      max_num_seqs: 1
```

```bash
unified_vllm serve --model Qwen/Qwen3-0.6B --config configs/meta_artifact.local.yaml --idx 7
```

Profile `7` is one CA22. Before starting an engine, the runtime checks the file hashes, the validation result, the compiled shape, the board and the SDK versions. A failed check is an error, also with `--idx auto`: the model is not moved to another device. A model may be listed under `models` or `artifacts`, not both. `models` keeps working without these checks.

## Apply conversion passes to a whole model

To see what a conversion changes, build the original and the converted model with the same compiler settings and compare them on one board. A *reference profile* records those settings. Create it once, with the Python that has Optimum-RBLN; this compiles the original model and needs no board:

```bash
python tools/make_ca22_reference.py \
  --model Qwen/Qwen3-0.6B --revision 40-CHARACTER-COMMIT \
  --batch-size 4 --max-seq-len 8192 --out /absolute/path/to/reference
```

Then write one specification with `"passes": []` and one with the passes, and run `unified_vllm compile` for each. `model`, `revision`, `batch_size` and `max_seq_len` must match the profile:

```json
{
  "schema_version": 1,
  "kind": "llm",
  "backend": "rbln-optimum",
  "model": "Qwen/Qwen3-0.6B",
  "revision": "40-CHARACTER-COMMIT",
  "target": "CA22",
  "dtype": "float32",
  "shapes": {"batch_size": 4, "max_seq_len": 8192},
  "passes": ["fuse-gate-up", "decompose-silu"],
  "options": {"reference_profile": "/absolute/path/to/reference"}
}
```

Each build checks the model on the CPU before compiling and confirms that the compiler traced every MLP for prefill and decode. `conversion_evidence` in the manifest shows the result.

Validate the original build against the CPU, then the converted build against the original:

```bash
# Original build against the CPU model
unified_vllm validate-artifact --id ORIGINAL_ID --registry ./artifacts \
  --python /absolute/path/to/rbln-env/bin/python --validation configs/conversion_validation_hardware.json

# Converted build against the original build, on the same board
unified_vllm validate-artifact --id CONVERTED_ID --baseline-id ORIGINAL_ID --registry ./artifacts \
  --python /absolute/path/to/rbln-env/bin/python --validation configs/conversion_validation_baseline.json
```

The second command compares greedy tokens and raw logits. It passes when the tokens are identical and the logits are within `atol`/`rtol`, so a difference comes from the passes and not from the board's precision. The result is stored as `baseline_validation`, next to the CPU comparison. A converted build that passes may be served if its original build passed the CPU comparison.

Validation runs the decoder for the compiled batch size. The smaller decoders that vLLM uses when fewer requests are active are listed under `programs_not_exercised`.

## Python API

```python
from unified_vLLM import compile_model, validate_artifact

build = compile_model(
    "configs/conversion_qwen3_ca22.json",
    registry="/absolute/path/to/artifacts",
    python="/absolute/path/to/rbln-env/bin/python",
)
result = validate_artifact(
    build["artifact_id"],
    registry="/absolute/path/to/artifacts",
    python="/absolute/path/to/rbln-env/bin/python",
    validation={"criterion": "hardware-delta", "max_abs_error": 1.0, "min_top1_agreement": 0.9},
)
print(result["artifact_id"], result["validation"]["status"])
```

## Adding a conversion pass

Passes are in `unified_vLLM/hetero-runtime/conversion/passes.py`. Write a function that rewrites a `torch.fx` graph and returns the number of rewrites, and register it:

```python
@register("my-pass", description="what it replaces")
def my_pass(graph_module, torch):
    ...
    return count
```

A pass must keep the mathematical function and raise an error for graphs it cannot rewrite safely. Add a test that compares the rewritten module with the original.

## Limits

- The converted `torch-hf` model and the MLP programs are for checking a conversion. They cannot be served.
- Whole-model compilation supports CA22 only, with one board per model. Whole-model compilation for Mobilint is not implemented; use an already converted model with `models`.
- The passes rewrite PyTorch graphs. They do not translate CUDA or Triton kernels.
- The validation covers the given prompts. It does not certify model accuracy, speed or behavior under concurrent requests.
