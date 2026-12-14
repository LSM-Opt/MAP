<p align="right">
  <a href="CONTRIBUTING.md"><img alt="English" src="https://img.shields.io/badge/English-1f6feb?style=for-the-badge"></a>
  <a href="CONTRIBUTING.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-8c959f?style=for-the-badge"></a>
</p>

# Contributing to Unified-vLLM

Thank you for contributing to Unified-vLLM. Bug reports, documentation improvements, reproducible tests, and implementation changes are welcome. This guide describes the source layout, development workflow, and evidence to include with a change.

> **License:** Apache License 2.0 ([LICENSE.md](LICENSE.md)). Named maintainers and a release contact are not designated yet; see [NOTICE.md](NOTICE.md#release-metadata-to-finalize).

## Contribution workflow

1. Open an issue in [the repository](https://github.com/LSM-Opt/MAP/issues) describing the bug or proposed change. For a bug, include the expected result, actual result, and a minimal reproduction. Discuss substantial API or architecture changes before implementing them.
2. Fork the repository and create a working branch from its default branch.
3. Keep the change focused. Update examples and documentation when behavior changes, and add a targeted regression test when practical.
4. Perform the relevant checks below. Record what passed, what failed, and what could not be tested.
5. Submit a pull request explaining the problem, resulting behavior, and validation evidence. Link the related issue and respond to maintainer feedback.

The repository is <https://github.com/LSM-Opt/MAP>. Named maintainers and a release contact are not designated yet; see [NOTICE.md](NOTICE.md#release-metadata-to-finalize) for their status.

## Licensing and third-party material

Contribute only material you are authorized to submit, including any necessary employer authorization. Contribution terms follow [Section 5 of the Apache License 2.0](LICENSE.md): unless explicitly stated otherwise, contributions intentionally submitted for inclusion are submitted under that license, subject to any separate agreement.

Do not copy third-party source into the repository. When a dependency is needed, add it to the appropriate distribution's `pyproject.toml` and identify its origin, version range, license, and relevant redistribution notices in the pull request. Review any proposed exception with maintainers and preserve applicable upstream notices. Do not assume that execution in a separate process settles licensing or redistribution obligations.

No CLA or DCO/sign-off requirement is in place. Any additional contribution agreement must be published in this repository before it is required from contributors.

## Development environment

Use Linux and Python 3.10 or later. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the gateway, runtime, and scheduler as three editable distributions. Keep the gateway environment separate from vendor engine environments. Configure installed engine interpreters under `RUNTIMES.<vendor>.python` in `configs/meta_local.yaml` or another explicitly selected configuration. Unified-vLLM does not install drivers, SDKs, vendor vLLM packages, or model artifacts.

Do not commit `configs/meta_local.yaml`, virtual environments, model artifacts, credentials, private host paths, or raw measurement data. The repository's `.gitignore` excludes the usual cases; still check the staged diff before committing. See [README.md](README.md) for configuration and runtime prerequisites.

## Package boundaries and coding guidelines

| Source directory | Installed import | Responsibility |
| --- | --- | --- |
| `unified_vLLM/` | `unified_vLLM` | User API, CLI, HTTP gateway, output types, and P/D coordination. |
| `unified_vLLM/hetero-runtime/` | `hetero_runtime` | Device discovery, YAML configuration, setup, planning, and engine process lifecycle. |
| `unified_vLLM/hetero-scheduler/` | `hetero_scheduler` | CPU-only routing helpers and simulation policies. |

- Keep accelerator-library imports out of the parent gateway and scheduler processes. vLLM runs through the child entry points `worker.py` and `vllm_cli.py`; CUDA validation probes also run in child processes.
- Keep CLI and Python API initialization consistent through `hetero_runtime.plan.prepare_plan()`.
- Use the `UnifiedVLLMError` hierarchy for runtime and configuration failures, with an accurate `stage` and actionable `action`. Preserve normal `ValueError` or `TypeError` behavior where the public API uses it for argument validation.
- Write new comments and docstrings in English. Avoid introducing new undocumented options or promising functionality that is not connected to a user-facing execution path.
- Preserve cleanup on startup failure, timeout, interruption, and client cancellation. Never terminate processes that the runtime does not own.
- Keep changes to routing, readiness, backend versions, and P/D restrictions explicit. Round-robin serving and the simulator's other policies are distinct code paths.
- Sanitize examples and diagnostics shared publicly. Do not include authentication tokens, private prompts, usernames, private email addresses, hostnames, or machine-specific paths.

No formatter or linter is configured yet. Do not describe a new check as an existing project requirement until it has been added to the repository.

## Validation

### Checks that do not load a model

Run these from the repository root after installation:

```bash
python -m compileall -q unified_vLLM
unified_vllm --help
unified_vllm serve --help
unified_vllm setup --help
unified_vllm devices
unified_vllm setup --dry-run --search ./configs
```

The last command deliberately limits scanning to `configs/`. It can report that no usable environment was found and exit with status `1`; that is an expected diagnostic on a host without configured accelerators. `devices` can exit successfully while reporting missing vendor tools. Read the JSON probe results rather than treating its exit status as a hardware test.

Check imports and the bundled profiles independently of hardware:

```bash
python - <<'PY'
import sys
from unified_vLLM import LLM, SamplingParams
from hetero_runtime.config import load_profiles

profiles = load_profiles("configs/meta_demo.yaml")
print("Profiles:", sorted(profiles))
print("Sampling:", SamplingParams(max_tokens=32, temperature=0).to_dict())
assert not any(name in sys.modules for name in ("vllm", "torch"))
PY
```

### Automated tests

The unit tests in `tests/` use Python's `unittest` and need neither an accelerator nor a vendor SDK; vendor APIs are replaced by mocks. Run them from the repository root:

```bash
python -m unittest discover -s tests
```

Tests that run a real conversion on the CPU are skipped when PyTorch or Transformers is not installed. To include them, install the versions used by CI in a separate development environment:

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.6
```

GitHub Actions ([tests.yml](.github/workflows/tests.yml)) runs the same command on Python 3.10 and 3.12 for every pull request and every push to `main`. A passing run says nothing about behavior on a real accelerator.

For runtime changes, add focused tests for the changed behavior. Useful targets that are not covered yet include discovery parsing, duplicate YAML keys, device mapping, missing runtimes, P/D request validation, readiness, and cleanup after failure.

### Checks requiring accelerators

For a serving change, start the server using the affected model and profile as described in [README.md](README.md#online-serving), then check:

- `/health` and `/status`, including the reported engine states and mapped device identifiers.
- `/v1/models` and `/v1/completions`, including `x-unified-vllm-devices`.
- `/v1/chat/completions` when the model has a chat template; streaming when the change affects streaming.
- Offline `LLM.generate()` when shared planning or worker behavior changes.
- Startup failure, timeout, and shutdown behavior when lifecycle code changes.
- Both prefill and decode stages, transfer metadata, and rejected request forms when P/D code changes.

Report the OS, Python version, hardware, driver/SDK versions, exact vendor package versions, model identifier or sanitized artifact description, selected profile, and relevant engine options. Distinguish mocked tests from runs on real hardware. If hardware is unavailable, state that clearly; do not mark the hardware checks as passed.

## Adding a device vendor

Paths below are relative to the repository root:

| Location | Required consideration |
| --- | --- |
| `unified_vLLM/hetero-runtime/devices.py` | Extend `VENDORS`, discovery, parsing, usability checks, and product normalization (`PRODUCT_PATTERNS`) where needed. Preserve stable physical identifiers. |
| `unified_vLLM/hetero-runtime/config.py` | Review runtime validation and any new configuration fields. |
| `unified_vLLM/hetero-runtime/plan.py` | Extend runtime package/version checks, model prerequisites, device pinning, and engine options. Add an explicit vendor branch; do not rely on the current Mobilint fallback branch. |
| `unified_vLLM/hetero-runtime/local_setup.py` | Support environment selection and vendor-specific artifact discovery or mapping as appropriate. |
| `unified_vLLM/hetero-runtime/online.py`, `offline.py`, `worker.py`, `vllm_cli.py` | Confirm that the new backend supports the existing serving and offline interfaces and lifecycle rules. |
| `configs/meta_demo.yaml` | Add portable runtime defaults and model mappings; keep local interpreters and artifact paths out of this file. |
| `README.md`, `README.ko.md`, `NOTICE.md` | Document the actual supported scope, environment requirements, external components, and license evidence. |

Add parser and configuration cases, and record integration results on the target hardware. A new vendor does not automatically gain P/D support; this implementation permits P/D only between two NVIDIA devices.

## Pull request checklist

- [ ] The description explains the problem and resulting behavior.
- [ ] Installation and the relevant checks above were performed; limitations and skipped checks are stated.
- [ ] Any claimed hardware results identify the tested environment and package versions.
- [ ] Public examples, paths, defaults, and supported options agree with the changed code.
- [ ] No accelerator-library import was added to the parent or scheduler process.
- [ ] Cleanup and error handling remain correct for affected paths.
- [ ] The staged diff contains no credentials, local configuration, private data, model artifacts, or unrelated generated files.
- [ ] New dependencies identify their version ranges, licenses, and applicable notices.

## Contact

Use [the repository's issues](https://github.com/LSM-Opt/MAP/issues) for ordinary questions and bug reports. A release contact and any private security-reporting route remain to be designated in [NOTICE.md](NOTICE.md#release-metadata-to-finalize). Do not post credentials or private data in a public issue.
