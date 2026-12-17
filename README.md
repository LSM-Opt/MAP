<p align="right">
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-1f6feb?style=for-the-badge"></a>
  <a href="README.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-8c959f?style=for-the-badge"></a>
</p>

# MAP: Model Analysis & Planning Engine

MAP analyzes the structure and computational characteristics of very large AI models and plans the code conversion that lets them run efficiently on heterogeneous AI accelerators.

MAP is the **first stage** of the LSM-Opt pipeline. Its results set the direction for the later stages, computation graph optimization (GOP) and code generation (HCG).

**Key responsibilities**

- Analyze the structure of very large AI models
- Extract model characteristics independently of the framework
- Plan conversion strategies under hardware constraints

⬅️ [Back to LSM-Opt](https://github.com/LSM-Opt)

## Unified-vLLM

This repository holds MAP's implementation, Unified-vLLM. Unified-vLLM is a prototype for running large language model inference across NVIDIA GPUs, Mobilint NPUs, and Rebellions NPUs on a single Linux host. It discovers devices, starts isolated vendor engine processes, and routes requests through one command-line interface or a small Python API modeled on vLLM.

The package version in the source is **0.1.0**. The implementation provides a subset of vLLM-style functionality; it is not a complete replacement for vLLM or the OpenAI API.

> **License:** Apache License 2.0 ([LICENSE.md](LICENSE.md)). [NOTICE.md](NOTICE.md#release-metadata-to-finalize) lists attributions and the release items that are still open.

## Contents

- [Features and scope](#features-and-scope)
- [Requirements](#requirements)
- [Installation](#installation)
- [Local configuration](#local-configuration)
- [Online serving](#online-serving)
- [Python API](#python-api)
- [Prefill/decode disaggregation](#prefilldecode-disaggregation)
- [Device monitoring (all-smi)](#device-monitoring-all-smi)
- [Limitations and troubleshooting](#limitations-and-troubleshooting)
- [Source layout](#source-layout)
- [Contributing and license](#contributing-and-license)

## Features and scope

- **Device discovery:** Queries `nvidia-smi`, `mobilint-cli`, and `rbln-smi` (`rbln-stat` on older Rebellions drivers), reporting devices and probe failures without loading a model.
- **Automatic or explicit device selection:** Uses discovered, eligible devices by default (`--idx auto`), or a numbered YAML profile (`--idx N`). Automatic selection checks device availability and required NPU model mappings/artifacts; it does not predict memory fit or guarantee successful startup.
- **Process isolation:** Starts one engine process per selected device. The parent process does not import vLLM, PyTorch, or vendor accelerator libraries. Engine Python paths are configured per vendor; multiple device processes can share the same environment.
- **Request routing:** Queues requests in the gateway and assigns each one to an engine with room, by turn, load, measured pace, or predicted time and energy (`serve --policy`). See the [request routing guide](docs/request-routing.md).
- **HTTP gateway:** Exposes completion, chat completion, model listing, health, status, and per-engine metrics endpoints. Completion responses include the selected devices in `x-unified-vllm-devices`.
- **Offline text generation:** Provides `LLM.generate()` and a limited `SamplingParams` class. Prompts in a Python list are processed sequentially and returned in input order.
- **Model conversion:** Rewrites, compiles, validates, and registers models for NPUs with `compile`, `validate-artifact`, and `artifacts`, and serves only registered builds that passed validation on a board. See the [model conversion guide](docs/conversion.md).
- **Cost model:** Measures speed and board energy per device with `profile`, compares devices with `cost`, and can start only the device that fits an objective with `plan` and `serve --objective`. See the [cost model and scheduling guide](docs/cost-and-scheduling.md).
- **NVIDIA prefill/decode (P/D):** Supports an explicit two-GPU profile using vLLM's `NixlConnector`. Automatic selection never enables P/D.

In ordinary serving, each request goes to one engine: round-robin by default, or by the policy chosen with `--policy`. `LLM` always uses round-robin. The `live_load` policy works in the [offline simulator](docs/cost-and-scheduling.md#simulate-request-routing) only.

## Requirements

Use **Linux and Python 3.10 or later** for the gateway. Engine environments must also satisfy their vendor packages' Python, driver, and SDK requirements. Process management uses Linux/POSIX facilities; native Windows serving is not supported by this implementation.

The original draft reports these development systems. They are historical environment descriptions, not a complete compatibility matrix or a fresh hardware validation of this release:

| Devices | Reported OS | Reported Python |
| --- | --- | --- |
| NVIDIA RTX 5090 + Mobilint MLA100 | Ubuntu 24.04 | 3.12 |
| NVIDIA H100 + A100 | Ubuntu 24.04 | 3.12 |
| Two Rebellions ATOM / RBLN-CA22 boards | Ubuntu 22.04 | 3.10 |

### Gateway dependencies

The three local distributions are `unified-vllm`, `hetero-runtime`, and `hetero-scheduler`, all version `0.1.0`. Their external runtime requirements are:

| Package | Declared range |
| --- | --- |
| PyYAML | `>=6,<7` |
| HTTPX | `>=0.28,<1` |
| FastAPI | `>=0.115,<1` |
| Uvicorn | `>=0.30,<1` |
| AnyIO | `>=4,<5` |

The build backend requires `setuptools>=68`.

### Vendor engine environments

Install drivers, SDKs, and vendor engine packages separately. Unified-vLLM does not install or compile them. Use separate gateway and vendor environments to keep their dependencies manageable.

The following rules come from `unified_vLLM/hetero-runtime/plan.py`; they are checks in this source snapshot, not claims about the latest upstream compatibility.

| Vendor | Discovery tool | Packages checked in the engine environment | Version checks in this implementation |
| --- | --- | --- | --- |
| NVIDIA | `nvidia-smi` | `vllm`; also `nixl` for P/D | Ordinary mode accepts vLLM `0.11.2`, `0.13.0`, `0.27.1`, or `0.28.0`. P/D accepts only `0.28.0`. |
| Mobilint | `mobilint-cli` | `vllm`, `vllm-mblt` | Requires vLLM `0.11.2`; the plugin version is not pinned by the runtime check. |
| Rebellions | `rbln-smi`, or `rbln-stat` on older drivers | `vllm`, `vllm-rbln`, `optimum-rbln`, `rebel-compiler` | The source marks vLLM `0.13.0` + `vllm-rbln` `0.10.1` as verified. Other pairs produce a warning and continue. |

Package presence and an accepted version do not establish that a particular model, driver, or accelerator combination will work. Validate the complete environment on the target host.

### Models

- **NVIDIA:** Pass a model identifier or local model path supported by the selected vLLM environment.
- **Mobilint:** Configure an explicit mapping from the public model identifier to a converted model under `RUNTIMES.mobilint.models`. For example, the bundled configuration maps `Qwen/Qwen3-0.6B` to `mobilint/Qwen3-0.6B`. A mapping does not verify download access or model availability.
- **Rebellions:** Configure an existing optimum-rbln artifact directory containing `rbln_config.json` under `RUNTIMES.rebellions.models`, or pass that directory as the model. Only artifacts compiled for one board per engine are accepted. Multiple independent one-board engines are supported. The runtime reads compiled batch, sequence-length, and KV block settings; requested batch and sequence limits cannot exceed the compiled limits when those limits are present. To compile and validate an artifact with Unified-vLLM and pin it by ID, use `RUNTIMES.rebellions.artifacts` as described in the [model conversion guide](docs/conversion.md).

Model weights, tokenizers, converted models, and compiled artifacts are not included in this repository. Their licenses and access requirements are separate from this project's license.

## Installation

Clone the repository and run the commands below from its root, where `pyproject.toml`, `requirements.txt`, and `configs/` are located.

```bash
git clone https://github.com/LSM-Opt/MAP.git
cd MAP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

unified_vllm --help
unified_vllm devices
```

`requirements.txt` installs all three local distributions in editable mode. Run the installation from the repository root because its paths are relative. Keep the source checkout available after installation. The `devices` command prints a JSON inventory, including missing or failed vendor probes; a successful command exit does not mean an accelerator is ready for inference.

The distribution name is `unified-vllm`, the command is `unified_vllm`, and the Python import is **`unified_vLLM`** (case-sensitive). `python -m unified_vLLM` provides the same CLI.

## Local configuration

Run these commands from the repository root:

```bash
# Inspect the proposed configuration without writing a file.
unified_vllm setup --dry-run

# Record discovered settings in configs/meta_local.yaml.
unified_vllm setup
```

`setup` searches for existing Python environments and Rebellions artifacts. It does not install software, convert models, compile artifacts, or load a model. By default, it searches the home directory and the repository's parent directory, with a bounded search depth.

To restrict the search or select an engine environment explicitly, replace the illustrative paths below with existing paths on your host:

```bash
unified_vllm setup --search /path/to/environments --search /path/to/compiled-models
unified_vllm setup --python nvidia=/path/to/nvidia-venv
unified_vllm setup --python mobilint=/path/to/mobilint-venv
unified_vllm setup --python rebellions=/path/to/rebellions-venv --model Qwen/Qwen3-0.6B
```

`--python` accepts an environment directory or Python executable, once per vendor. The corresponding vendor's usable device must be detected for the choice to be recorded. If several environments remain eligible, an interactive terminal prompts for a selection. In a noninteractive session, unresolved candidates are printed and the command returns a nonzero status. Unless `--dry-run` is used, a partial local configuration can still be written. Exit status zero indicates that an engine Python was selected for each detected usable vendor; it does not certify model readiness or P/D requirements.

### Configuration selection and overrides

- With no `--config`, serving and `LLM` use `configs/meta_local.yaml` when it exists, otherwise `configs/meta_demo.yaml`. These paths are relative to the current working directory.
- A generated local file uses `BASE: meta_demo.yaml`. `BASE` is resolved relative to the local file. Nested `BASE` references are not supported.
- Local `RUNTIMES` mappings merge over the base settings. Local `PROFILES` entries are appended, so they need distinct `IDX` values.
- `RUNTIMES.<vendor>.python` selects the engine interpreter. If unset, the runtime falls back to the gateway's current interpreter; this normally fails when vendor packages are absent.
- For `setup`, `--config` selects the base configuration and `--output` selects the destination. Pass a base file without `BASE` to `setup`.
- Keep `configs/meta_local.yaml` private. The repository's `.gitignore` excludes it; check the staged diff before committing local settings.

A minimal NVIDIA override looks like this; replace the example path before using it:

```yaml
BASE: meta_demo.yaml
RUNTIMES:
  nvidia:
    python: /path/to/nvidia-venv/bin/python
```

The supplied configuration enables `trust_remote_code` for NVIDIA and Mobilint engines. Use model sources you trust and review that setting for your deployment.

## Online serving

```bash
# Automatic selection of eligible discovered devices.
unified_vllm serve --model Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000

# Explicit bundled profile: H100 + A100, ordinary serving.
unified_vllm serve --model Qwen/Qwen3-0.6B --idx 4
```

The bundled profiles are: `0` A100; `1` H100; `2` RTX 5090; `3` MLA100; `4` H100 + A100; `5` H100 prefill + A100 decode; `6` RTX 5090 + MLA100; `7` one CA22; `8` two CA22 boards; and `9` RTX 5090 + RTX 3090 + two CA22 boards. Use a profile only when the required devices and runtime environments are available. Logical names such as `GPU0` and `NPU0` are profile slots, not necessarily physical device indices.

Optional serving flags include `--config PATH`, `--startup-timeout SECONDS` (default `300`, per engine), and `--request-timeout SECONDS` (default `600`, HTTP client timeout configuration). The latter is not a single wall-clock deadline for an entire streaming or multi-stage P/D request.

By default `serve` starts every usable device. Use `--objective` with measured profiles to start only the best one for your requests; `unified_vllm plan` shows the configuration without starting an engine. See the [cost model and scheduling guide](docs/cost-and-scheduling.md).

With several engines, `--policy` decides which one gets a request, for example `--policy least_load`. Requests wait in the gateway until an engine has room. See the [request routing guide](docs/request-routing.md).

All selected engines must finish startup before the gateway serves requests. If an independent engine fails later, requests go to the remaining ones; a P/D profile needs a ready engine for both stages. `/status` then reports `"ready": false` and names the failed engine in `unavailable`. There is no automatic restart, and a request that was running on the failed engine is not retried.

In another terminal:

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models

curl -i http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","prompt":"Hello","max_tokens":32}'

curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-0.6B","messages":[{"role":"user","content":"Explain heterogeneous computing briefly."}],"max_tokens":64}'
```

The request's `model` must match the public identifier passed to `serve`. Chat requests require a usable chat template on every selected engine. Add `"stream": true` to a completion request and use `curl -N` for streaming. Request options beyond gateway validation are handled by the selected backend and may differ by vendor or version.

| Method and path | Behavior |
| --- | --- |
| `POST /v1/completions` | Text completion; ordinary mode forwards the whole request to one engine. |
| `POST /v1/chat/completions` | Chat completion using the backend's chat template. |
| `GET /v1/models` | Lists the single public model while requests can be served; otherwise returns `503`. |
| `GET /health`, `GET /status` | Actively checks backend health and returns engine details; `200` while requests can be served, otherwise `503`. |
| `GET /metrics/{logical}` | Forwards one engine's `/metrics`, for example `/metrics/GPU0`. |
| `GET /scheduler/decisions` | Returns the latest finished requests with the chosen engine, the reason, and the measured times. |
| `GET /requests/{request_id}/progress` | Returns an opt-in P/D progress record, or `404` when absent or expired. |

For forwarded completions, `x-unified-vllm-devices` contains an ASCII JSON array with logical device name, physical identifier, configured and detected product names, vendor, and role. A normal response reports one engine; a P/D response normally reports both stages. A prefill error reports the prefill engine. Gateway-generated errors may omit this header. The [request routing guide](docs/request-routing.md#4-check-the-decisions) describes the headers about waiting and routing.

The public gateway implements no authentication, TLS, or rate limiting. Its default binding is `127.0.0.1`. Provide appropriate access controls before exposing it beyond a trusted host; backend API keys protect the internal engine connections only.

## Python API

Run Python from the repository root, or pass an explicit configuration path:

```python
from unified_vLLM import LLM, SamplingParams

with LLM("Qwen/Qwen3-0.6B") as llm:
    outputs = llm.generate(
        ["Hello", "Explain what a GPU does."],
        SamplingParams(max_tokens=32, temperature=0),
    )
    for output in outputs:
        print(output.device, output.text)
        print(output.metrics)
```

`LLM` accepts `config`, `idx` (default `"auto"`), `engine_options`, `startup_timeout`, `request_timeout`, and `selection`. `selection` starts only the device chosen by the [cost model](docs/cost-and-scheduling.md#3-serve-on-the-chosen-device). `engine_options` applies to every selected engine and cannot override profile-managed options such as the model, parallelism settings, or KV transfer configuration. Use the context manager or call `close()` to release child processes.

`generate()` accepts a string or list of strings. Supply either a `SamplingParams` object or generation keyword arguments, not both. Supported sampling fields are `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, and `ignore_eos`; use this project's `SamplingParams`, not vLLM's class.

Results are `RequestOutput` objects with `request_id`, `prompt`, `prompt_token_ids`, `outputs`, `device`, `metrics`, and `num_cached_tokens`. `text` is a convenience property for the first completion. Metrics include elapsed time, generated-token count, tokens per second, and first-token latency when provided by the backend; first-token latency can be `None`. This API has no streaming or chat method, and a prompt list does not run in parallel across engines.

## Prefill/decode disaggregation

P/D requires exactly two NVIDIA devices, the same model and Python environment for both, vLLM `0.28.0`, and an installed, compatible `nixl` package. The runtime checks NIXL's presence but does not pin its version.

The bundled profile `5` assigns H100 to prefill and A100 to decode:

```bash
unified_vllm serve --model Qwen/Qwen3-0.6B --idx 5
```

For the Python API, use `LLM("Qwen/Qwen3-0.6B", idx=5)`. A successful offline result reports a device string such as `GPU0->GPU1`.

The prefill stage generates one token that is discarded. The gateway or offline coordinator passes KV location metadata to decode; NIXL moves the cache data. The implementation disables prefix caching for P/D and rejects missing or empty transfer metadata.

Online P/D supports a single text prompt or chat messages whose `content` values are strings. It rejects prompt lists, multiple requested completions (`n` other than `1`), `best_of` other than `1` or `null`, non-null `prompt_logprobs`, enabled `echo`, and caller-supplied nonempty `kv_transfer_params`.

To track a P/D request, send `x-unified-vllm-request-id` with a unique 32-character lowercase hexadecimal value, such as a newly generated UUID's `.hex` value. Poll `/requests/{request_id}/progress` using that same value. The recorded events are `prefill_done` and `kv_transfer_requested`; the latter reports entry into the transfer stage, not confirmed transfer completion. `done` means processing ended, including on error. Records are temporary and completed records expire after 60 seconds. Ordinary serving does not create these progress records.

## Device monitoring (all-smi)

`unified_vllm all-smi` opens the [all-smi](https://github.com/lablup/all-smi) live view of the host's GPUs and NPUs. Every argument after `all-smi` goes to all-smi unchanged, so `unified_vllm all-smi --help` shows all-smi's own options.

Upstream all-smi 0.28.1 lists a Rebellions NPU by name only and averages NPUs into its GPU panel. `tools/all-smi-npu/all-smi-npu.patch` adds, for the local view:

- Per-board NPU rows: utilization, memory, temperature and power, then P-state, status, serial number, firmware, KMD, PCIe link, bus, NUMA node and device node.
- An NPU Metrics panel next to GPU Metrics when a host has both kinds of accelerator; GPU Metrics then covers the GPUs only.
- One box per accelerator for two to four devices, such as two GPUs and two CA22 boards in a 2 x 2 grid, and a System box (host RAM, accelerator power) that fills the space under the CPU panel.
- A process-list fix: processes holding accelerator memory are no longer dropped between full refreshes.

Build it once; the script clones all-smi v0.28.1, applies the patch, runs the patched modules' unit tests and installs `tools/all-smi-npu/all-smi`. It needs git, Rust 1.96 or later and `protoc`:

```bash
tools/all-smi-npu/build.sh
unified_vllm all-smi
```

`unified_vllm all-smi` runs, in order, the executable named by `ALLSMI_BIN`, the binary built in `tools/all-smi-npu`, or an `all-smi` on `PATH`. The built binary is not part of the repository. all-smi is licensed under Apache-2.0; see [NOTICE.md](NOTICE.md).

## Limitations and troubleshooting

- One host and one public model per server or `LLM` instance. Each engine uses `tensor_parallel_size=1`; distributed multi-host serving and model sharding across vendors are not implemented.
- NVIDIA devices with MIG enabled are marked unusable. Rebellions multi-board RSD artifacts and cross-vendor P/D are unsupported.
- Numeric `CUDA_VISIBLE_DEVICES` masks trigger a separate PyTorch probe using the gateway's Python. In a lightweight gateway environment without PyTorch, use an unset mask or GPU UUIDs instead. Discovery diagnostics explain probe failures.
- Automatic selection may skip unavailable devices or missing NPU mappings/artifacts. If an included device's runtime check or model loading fails, startup fails; another engine is not substituted.
- For a missing runtime, check `RUNTIMES.<vendor>.python` and run `setup` with an explicit environment. For configuration errors, check the working directory, `BASE`, model mappings, and profile identifiers.
- Engine log paths appear in startup logs and `/status`. Inspect them for model loading, memory, or backend errors. Remove sensitive paths and content before sharing logs.
- Several CLI help strings and diagnostics are currently in Korean. These English documents do not imply that the program's messages have been localized.

## Source layout

```text
MAP/
├── README.md, README.ko.md, CONTRIBUTING.md, CONTRIBUTING.ko.md, LICENSE.md, NOTICE.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── meta_demo.yaml, meta_artifact.example.yaml
│   └── conversion_*.json     # Build and validation examples
├── docs/
│   ├── conversion.md, conversion.ko.md
│   ├── cost-and-scheduling.md, cost-and-scheduling.ko.md
│   └── request-routing.md, request-routing.ko.md
├── tests/                    # Unit tests; no accelerator needed
├── tools/
│   ├── all-smi-npu/          # all-smi NPU patch, build.sh, LICENSE.all-smi
│   └── make_ca22_mlp_spec.py, make_ca22_reference.py
└── unified_vLLM/
    ├── __init__.py, __main__.py
    ├── cli.py, server.py, llm.py, outputs.py, pd.py, progress.py, all_smi.py
    ├── dispatch.py, policy.py, metering.py  # Queue, routing policies, request measurement
    ├── hetero-runtime/       # Installed as hetero_runtime
    │   ├── pyproject.toml
    │   ├── config.py, devices.py, local_setup.py, plan.py
    │   ├── online.py, offline.py, processes.py
    │   ├── cost.py, profiler.py  # Cost model and measurement
    │   ├── worker.py, vllm_cli.py, errors.py, __init__.py, requirements.txt
    │   └── conversion/       # Model conversion, compilation, validation, registry
    └── hetero-scheduler/     # Installed as hetero_scheduler
        └── pyproject.toml, core.py, selectors.py, __init__.py, requirements.txt
```

Run the unit tests with `python -m unittest discover -s tests`; GitHub Actions runs them on every pull request and every push to `main`. They do not use an accelerator. See [CONTRIBUTING.md](CONTRIBUTING.md) for development checks and hardware validation guidance.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines and [NOTICE.md](NOTICE.md) for attributions and the release items that are still open. The project is licensed under the [Apache License 2.0](LICENSE.md). External engines, SDKs, dependencies, and models retain their own terms.
