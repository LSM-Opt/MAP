# NOTICE

MAP: Model Analysis & Planning Engine (Unified-vLLM)
Copyright 2025-2026 ETRI (Electronics and Telecommunications Research Institute)

This product is licensed under the Apache License, Version 2.0. See [LICENSE.md](LICENSE.md).

## Third-party software

This repository contains no third-party binaries, model weights, tokenizers, or compiled model artifacts. The only third-party source text is the context of the all-smi patch described below.

Installing the gateway pulls these packages from their own distributions. Each keeps its own license:

| Package | Used for | License |
| --- | --- | --- |
| PyYAML | Configuration files | MIT |
| HTTPX | HTTP client to the engines | BSD-3-Clause |
| FastAPI | HTTP gateway | MIT |
| Uvicorn | ASGI server | BSD-3-Clause |
| AnyIO | Asynchronous I/O | MIT |
| setuptools (build only) | Packaging | MIT |

Vendor engines and libraries (for example vLLM, vllm-mblt, vllm-rbln, optimum-rbln, rebel-compiler and NIXL), drivers, SDKs, and models are installed separately by the user and remain under their own terms. Unified-vLLM starts them as separate processes; that does not change the obligations their licenses impose.

### all-smi (patch only)

`tools/all-smi-npu/all-smi-npu.patch` modifies [all-smi](https://github.com/lablup/all-smi) 0.28.1, Copyright 2024 Jeongkyu Shin and Copyright 2025 Lablup Inc. and Jeongkyu Shin, licensed under the Apache License, Version 2.0. A copy of that license is in [tools/all-smi-npu/LICENSE.all-smi](tools/all-smi-npu/LICENSE.all-smi). The patch carries upstream context lines; the files it changes are named in its diff headers, and the added code is marked "PC3 local patch". `tools/all-smi-npu/build.sh` fetches all-smi from its own repository and applies the patch. The resulting binary is not distributed with this repository.

## Release metadata to finalize

| Item | Status |
| --- | --- |
| License | Apache License 2.0, in [LICENSE.md](LICENSE.md) |
| Repository | <https://github.com/LSM-Opt/MAP> |
| Copyright holder | ETRI (Electronics and Telecommunications Research Institute) |
| Named maintainers | Not designated yet |
| Release contact and private security-reporting route | Not designated yet |
