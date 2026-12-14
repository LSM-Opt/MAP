<p align="right">
  <a href="conversion.md"><img alt="English" src="https://img.shields.io/badge/English-8c959f?style=for-the-badge"></a>
  <a href="conversion.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-1f6feb?style=for-the-badge"></a>
</p>

# 모델 변환 안내

Unified-vLLM은 서빙 전에 모델을 NPU용으로 준비할 수 있습니다. 순서는 변환 → 컴파일 → 검증 → 등록 → 서빙입니다. 각 단계는 직접 실행해야 합니다. 서빙 중에 모델을 컴파일하지 않으며, 보드에서 검증하지 않은 산출물은 이 경로로 서빙할 수 없습니다.

- [지원 범위](#지원-범위)
- [빌드 실행 방식](#빌드-실행-방식)
- [1. CPU에서 변환하기](#1-cpu에서-변환하기)
- [2. NPU에서 MLP 하나 시험하기](#2-npu에서-mlp-하나-시험하기)
- [3. CA22용으로 전체 모델 컴파일하기](#3-ca22용으로-전체-모델-컴파일하기)
- [4. 보드에서 검증하기](#4-보드에서-검증하기)
- [5. 산출물 서빙하기](#5-산출물-서빙하기)
- [Python API](#python-api)
- [변환 규칙 추가하기](#변환-규칙-추가하기)
- [제한 사항](#제한-사항)

## 지원 범위

| `backend` | 입력 | 결과 | 필요한 환경 |
| --- | --- | --- | --- |
| `torch-silu` | 내장 SiLU-곱셈 연산 | 변환한 그래프. CPU에서 검사 | PyTorch |
| `rbln-silu` | 같은 연산 | CA22용 프로그램. 선택하면 보드에서도 검사 | PyTorch, Rebellions SDK |
| `torch-hf` | Hugging Face 언어 모델 | MLP를 변환한 모델. CPU에서 검사 | PyTorch, Transformers |
| `rbln-hf-mlp` | `torch-hf` 산출물의 MLP 하나 | 원본과 변환본을 CA22 한 장에서 비교 | PyTorch, Rebellions SDK |
| `mobilint-hf-mlp` | `torch-hf` 산출물의 MLP 하나 | MLA100용 MXQ 파일. 컴파일만 수행 | PyTorch, qb Compiler 1.4 |
| `rbln-optimum` | Hugging Face 언어 모델 | 서빙할 수 있는 CA22 한 장용 전체 모델 | Optimum-RBLN 0.10.1~0.12.x |

Llama, Qwen2, Qwen3 계열의 gated MLP에 쓰는 변환 규칙은 두 가지입니다.

- `decompose-silu`: `silu(x)`를 `x * sigmoid(x)`로 바꿉니다.
- `fuse-gate-up`: gate와 up projection을 행렬 곱 하나로 합칩니다.

`rbln-optimum`은 원본 모델을 컴파일합니다. 아직 이 규칙들을 적용하지 않습니다.

## 빌드 실행 방식

빌드 내용은 JSON 사양으로 적습니다. 예시는 [configs/](../configs)에 있습니다. `--python`에는 PyTorch나 벤더 SDK가 설치된 Python을 지정합니다. 변환은 그 Python의 별도 프로세스에서 실행되므로 게이트웨이 환경에는 둘 다 필요 없습니다. `--python`을 생략하면 명령을 실행한 Python을 씁니다. SDK를 설치하거나 업그레이드하지는 않습니다.

결과는 `--registry`로 지정한 디렉터리에 저장됩니다.

- `artifacts/<ID>/`: 산출물 파일과 `manifest.json`. ID는 사양, 버전, 파일 해시로 만든 SHA-256입니다. 그래서 파일이 바뀌면 산출물을 사용할 때 발견됩니다.
- `jobs/<작업>/`: 요청, 응답, `worker.log`. 수치 검사에 실패하면 `validation.json`을 여기에 남기고, 산출물은 등록하지 않습니다.

## 1. CPU에서 변환하기

PyTorch와 Transformers만 있으면 되고 가속기는 필요 없습니다. `builtin:qwen3-tiny`는 Qwen3 구조를 가진 작은 무작위 모델입니다.

```bash
unified_vllm compile \
  --spec configs/conversion_qwen3_passes_cpu.json \
  --registry ./artifacts \
  --python /absolute/path/to/torch-env/bin/python
```

변환한 모델은 저장하기 전과 저장 후 다시 불러온 뒤 모두 원본과 비교합니다. 마지막 위치의 logit이 허용 오차 안에 있고 greedy 생성 토큰이 같아야 합니다. Hub 모델을 쓰려면 `revision`에 40자리 커밋을 지정하세요.

저장소 목록을 보거나, 산출물 하나의 파일을 검사하고 manifest를 출력하려면 다음을 실행합니다.

```bash
unified_vllm artifacts --registry ./artifacts
unified_vllm artifacts --registry ./artifacts --id ARTIFACT_ID
```

## 2. NPU에서 MLP 하나 시험하기

CA22에서는 1단계 산출물로 사양 파일을 만든 뒤 컴파일합니다. 첫 명령은 Unified-vLLM이 설치된 환경에서 실행하세요.

```bash
python tools/make_ca22_mlp_spec.py --registry ./artifacts --source ARTIFACT_ID --device 0 --out mlp-ca22.json
unified_vllm compile --spec mlp-ca22.json --registry ./artifacts --python /absolute/path/to/rbln-env/bin/python
```

결과의 `validation.checks`를 보면 차이가 어디서 생겼는지 구분할 수 있습니다.

| 검사 | 비교 대상 |
| --- | --- |
| `transformed_cpu` | CPU에서 변환 전후 비교 |
| `original_npu`, `transformed_npu` | 보드의 각 프로그램과 CPU의 원본 비교 |
| `rewrite_on_npu` | 보드에서 변환 전후 비교 |

CA22는 16비트 정밀도로 계산하므로, float32 CPU 결과와 비교하는 두 검사는 실패하고 `rewrite_on_npu`는 통과할 수 있습니다. 이 경우 차이의 원인은 변환이 아니라 보드의 정밀도입니다. `rbln-silu`에 `"validate_device": true`를 지정할 때도 마찬가지입니다.

MLA100용 사양은 Python으로 만듭니다.

```python
import json
from hetero_runtime.conversion.mobilint_mlp import make_spec

with open("mlp-mla100.json", "w") as stream:
    json.dump(make_spec("./artifacts", "ARTIFACT_ID"), stream, indent=2)
```

그다음 qb Compiler 1.4가 있는 Python으로 `unified_vllm compile`을 실행합니다. 컴파일러가 무작위 보정 데이터를 쓰므로, 이 결과로는 그래프가 컴파일되는지만 알 수 있습니다. 산출물은 `unverified` 상태로 남습니다.

## 3. CA22용으로 전체 모델 컴파일하기

```bash
unified_vllm compile \
  --spec configs/conversion_qwen3_ca22.json \
  --registry ./artifacts \
  --python /absolute/path/to/rbln-env/bin/python
```

지원하는 형태는 float32, 배치 크기 1, 보드 한 장입니다. `main` 같은 브랜치는 빌드를 시작할 때 실제 커밋으로 바꿔 기록합니다. 산출물은 `unverified` 상태로 등록됩니다.

## 4. 보드에서 검증하기

```bash
unified_vllm validate-artifact \
  --id ARTIFACT_ID \
  --registry ./artifacts \
  --python /absolute/path/to/rbln-env/bin/python \
  --validation configs/conversion_validation_hardware.json
```

원본 모델은 CPU에, 컴파일한 모델은 보드에 올리므로 호스트에 두 모델을 올릴 메모리가 필요합니다. 컴파일할 때와 같은 SDK 환경을 사용하세요. 결과가 `passed`가 아니면 명령은 `1`로 끝납니다.

| `criterion` | 통과 조건 | 용도 |
| --- | --- | --- |
| `exact`(기본값) | 생성 토큰이 모두 같고 첫 단계 점수가 `atol`/`rtol` 안에 있음 | 엄격한 검사. 16비트 보드는 보통 통과하지 못함 |
| `hardware-delta` | CPU가 생성한 토큰을 그대로 따라가며 비교해, 모든 logit 차이가 `max_abs_error` 이내이고 1순위 토큰이 같은 위치의 비율이 `min_top1_agreement` 이상 | CPU와의 차이를 정해진 범위에서 허용 |

`hardware-delta`의 한도에는 기본값이 없습니다. 예시 파일의 값은 시험용 시작값이며 정확도 목표가 아닙니다. 모델과 작업에 맞게 정하세요. 측정한 차이는 한도와 함께 manifest에 기록됩니다.

## 5. 산출물 서빙하기

[configs/meta_artifact.example.yaml](../configs/meta_artifact.example.yaml)을 로컬 파일로 복사하고 Python 경로, 저장소, ID를 채웁니다.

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

프로파일 `7`은 CA22 한 장입니다. 엔진을 띄우기 전에 파일 해시, 검증 결과, 컴파일 형상, 보드, SDK 버전을 확인합니다. 하나라도 맞지 않으면 오류로 끝나며, `--idx auto`에서도 다른 장치로 바꿔 실행하지 않습니다. 한 모델은 `models`와 `artifacts` 중 한 곳에만 적을 수 있습니다. `models`는 이 확인 없이 기존처럼 동작합니다.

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

## 변환 규칙 추가하기

규칙은 `unified_vLLM/hetero-runtime/conversion/passes.py`에 있습니다. `torch.fx` 그래프를 고치고 바꾼 횟수를 반환하는 함수를 작성해 등록하세요.

```python
@register("my-pass", description="무엇을 바꾸는지")
def my_pass(graph_module, torch):
    ...
    return count
```

규칙은 수학적으로 같은 함수를 유지해야 하고, 안전하게 바꿀 수 없는 그래프에서는 오류를 내야 합니다. 변환한 모듈을 원본과 비교하는 테스트도 함께 추가하세요.

## 제한 사항

- `torch-hf`로 변환한 모델과 MLP 프로그램은 변환을 확인하는 용도이며 서빙할 수 없습니다.
- 전체 모델 컴파일은 CA22만 지원하고, 배치 크기 1과 보드 한 장으로 제한됩니다. Mobilint용 전체 모델 컴파일은 구현되어 있지 않으므로, 이미 변환된 모델을 `models`에 지정하세요.
- 변환 규칙은 PyTorch 그래프를 바꿉니다. CUDA나 Triton 커널을 번역하지 않습니다.
- 검증은 지정한 프롬프트만 확인합니다. 모델 정확도, 속도, 동시 요청 동작을 보증하지 않습니다.
