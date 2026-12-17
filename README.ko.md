<p align="right">
  <a href="README.md"><img alt="English" src="https://img.shields.io/badge/English-8c959f?style=for-the-badge"></a>
  <a href="README.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-1f6feb?style=for-the-badge"></a>
</p>

# MAP: Model Analysis & Planning Engine

MAP(Model Analysis & Planning Engine)는 초거대 AI 모델의 구조와 연산 특성을 분석하고, 이종 AI 반도체 환경에서 최적으로 실행되기 위한 코드 변환 계획을 수립하는 모듈입니다.

MAP는 LSM-Opt 파이프라인의 **첫 번째 단계**로서, 이후 연산 그래프 최적화(GOP)와 코드 생성(HCG)의 방향을 결정합니다.

**주요 역할**

- 초거대 AI 모델 구조 분석
- 프레임워크 독립적 모델 특성 추출
- 하드웨어 제약 기반 변환 전략 수립

⬅️ [LSM-Opt로 돌아가기](https://github.com/LSM-Opt)

## Unified-vLLM

이 저장소에는 MAP의 구현체인 Unified-vLLM이 들어 있습니다. Unified-vLLM은 리눅스 호스트 한 대에서 NVIDIA GPU, Mobilint NPU, Rebellions NPU를 함께 써서 대규모 언어 모델 추론을 실행하는 프로토타입입니다. 장치를 탐색하고, 벤더별 엔진 프로세스를 격리해 띄우고, 하나의 명령행 인터페이스 또는 vLLM을 본뜬 작은 Python API로 요청을 전달합니다.

소스의 패키지 버전은 **0.1.0**입니다. vLLM 스타일 기능의 일부만 구현하며, vLLM이나 OpenAI API를 완전히 대체하지는 않습니다.

> **라이선스:** Apache License 2.0 ([LICENSE.md](LICENSE.md)). 저작자 표시와 아직 정해지지 않은 배포 항목은 [NOTICE.md](NOTICE.md#release-metadata-to-finalize)에 있습니다.

## 목차

- [기능과 범위](#기능과-범위)
- [요구 사항](#요구-사항)
- [설치](#설치)
- [로컬 설정](#로컬-설정)
- [온라인 서빙](#온라인-서빙)
- [Python API](#python-api)
- [프리필/디코드 분리](#프리필디코드-분리)
- [장치 모니터링 (all-smi)](#장치-모니터링-all-smi)
- [제한 사항과 문제 해결](#제한-사항과-문제-해결)
- [소스 구조](#소스-구조)
- [기여와 라이선스](#기여와-라이선스)

## 기능과 범위

- **장치 탐색:** `nvidia-smi`, `mobilint-cli`, `rbln-smi`(구버전 Rebellions 드라이버에서는 `rbln-stat`)를 조회해 모델을 올리지 않고 장치와 조회 실패를 보고합니다.
- **자동 또는 명시적 장치 선택:** 기본값(`--idx auto`)은 탐색된 장치 중 사용 가능한 장치를 씁니다. 번호가 붙은 YAML 프로파일(`--idx N`)을 지정할 수도 있습니다. 자동 선택은 장치 사용 가능 여부와 NPU에 필요한 모델 매핑·산출물을 확인하지만, 메모리에 들어가는지 예측하거나 기동 성공을 보장하지는 않습니다.
- **프로세스 격리:** 선택한 장치마다 엔진 프로세스를 하나씩 띄웁니다. 부모 프로세스는 vLLM, PyTorch, 벤더 가속기 라이브러리를 import하지 않습니다. 엔진 Python 경로는 벤더별로 설정하며, 여러 장치 프로세스가 같은 환경을 공유할 수 있습니다.
- **요청 배정:** 요청을 게이트웨이에서 줄 세우고 자리가 있는 엔진에 배정합니다. 순서, 부하, 측정한 속도, 예측한 시간과 에너지 중 기준을 고를 수 있습니다(`serve --policy`). [요청 배정 안내](docs/request-routing.ko.md)를 보세요.
- **HTTP 게이트웨이:** completion, chat completion, 모델 목록, health, status, 엔진별 metrics 엔드포인트를 제공합니다. completion 응답의 `x-unified-vllm-devices`에 선택된 장치가 들어갑니다.
- **오프라인 텍스트 생성:** `LLM.generate()`와 기능을 줄인 `SamplingParams` 클래스를 제공합니다. Python 리스트로 준 프롬프트는 순서대로 처리하고 입력 순서대로 돌려줍니다.
- **모델 변환:** `compile`, `validate-artifact`, `artifacts` 명령으로 NPU용 모델을 변환·컴파일·검증·등록하고, 보드 검증을 통과한 등록 산출물만 서빙합니다. [모델 변환 안내](docs/conversion.ko.md)를 보세요.
- **비용 모델:** `profile`로 장치별 속도와 보드 에너지를 측정하고 `cost`로 비교합니다. `plan`과 `serve`에 `--objective`를 지정하면 목표에 맞는 장치만 띄울 수 있습니다. [비용 모델과 스케줄링 안내](docs/cost-and-scheduling.ko.md)를 보세요.
- **NVIDIA 프리필/디코드(P/D):** vLLM의 `NixlConnector`를 쓰는 GPU 두 장짜리 프로파일을 명시적으로 지정할 때만 지원합니다. 자동 선택은 P/D를 켜지 않습니다.

일반 서빙에서는 각 요청을 엔진 하나에 보냅니다. 기본은 라운드로빈이고 `--policy`로 다른 기준을 고를 수 있습니다. `LLM`은 항상 라운드로빈을 씁니다. `live_load` 정책은 [오프라인 시뮬레이터](docs/cost-and-scheduling.ko.md#요청-배정-시뮬레이션)에서만 동작합니다.

## 요구 사항

게이트웨이는 **리눅스와 Python 3.10 이상**에서 실행합니다. 엔진 환경은 벤더 패키지가 요구하는 Python, 드라이버, SDK 조건도 만족해야 합니다. 프로세스 관리에 리눅스/POSIX 기능을 쓰므로 Windows 네이티브 서빙은 지원하지 않습니다.

원래 초안에 기록된 개발 시스템은 아래와 같습니다. 과거 환경 기록일 뿐, 완전한 호환성 표나 이번 배포판의 새 하드웨어 검증 결과가 아닙니다.

| 장치 | 기록된 OS | 기록된 Python |
| --- | --- | --- |
| NVIDIA RTX 5090 + Mobilint MLA100 | Ubuntu 24.04 | 3.12 |
| NVIDIA H100 + A100 | Ubuntu 24.04 | 3.12 |
| Rebellions ATOM / RBLN-CA22 보드 2장 | Ubuntu 22.04 | 3.10 |

### 게이트웨이 의존성

로컬 배포 패키지 세 개는 `unified-vllm`, `hetero-runtime`, `hetero-scheduler`이며 모두 버전 `0.1.0`입니다. 외부 런타임 의존성은 다음과 같습니다.

| 패키지 | 선언된 범위 |
| --- | --- |
| PyYAML | `>=6,<7` |
| HTTPX | `>=0.28,<1` |
| FastAPI | `>=0.115,<1` |
| Uvicorn | `>=0.30,<1` |
| AnyIO | `>=4,<5` |

빌드 백엔드는 `setuptools>=68`이 필요합니다.

### 벤더 엔진 환경

드라이버, SDK, 벤더 엔진 패키지는 따로 설치합니다. Unified-vLLM은 이것들을 설치하거나 컴파일하지 않습니다. 의존성 관리를 위해 게이트웨이 환경과 벤더 환경을 분리하세요.

아래 규칙은 `unified_vLLM/hetero-runtime/plan.py`의 검사 내용입니다. 이 소스 시점의 검사일 뿐, 최신 업스트림 호환성을 뜻하지 않습니다.

| 벤더 | 탐색 도구 | 엔진 환경에서 확인하는 패키지 | 이 구현의 버전 검사 |
| --- | --- | --- | --- |
| NVIDIA | `nvidia-smi` | `vllm`, P/D에는 `nixl`도 필요 | 일반 모드는 vLLM `0.11.2`, `0.13.0`, `0.27.1`, `0.28.0`을 허용합니다. P/D는 `0.28.0`만 허용합니다. |
| Mobilint | `mobilint-cli` | `vllm`, `vllm-mblt` | vLLM `0.11.2`가 필요합니다. 플러그인 버전은 런타임 검사에서 고정하지 않습니다. |
| Rebellions | `rbln-smi`, 구버전 드라이버는 `rbln-stat` | `vllm`, `vllm-rbln`, `optimum-rbln`, `rebel-compiler` | 소스는 vLLM `0.13.0` + `vllm-rbln` `0.10.1`을 검증된 조합으로 표시합니다. 다른 조합은 경고를 내고 계속 진행합니다. |

패키지가 있고 허용된 버전이라고 해서 특정 모델, 드라이버, 가속기 조합이 동작한다는 뜻은 아닙니다. 대상 호스트에서 전체 환경을 검증하세요.

### 모델

- **NVIDIA:** 선택한 vLLM 환경이 지원하는 모델 식별자나 로컬 모델 경로를 넘깁니다.
- **Mobilint:** `RUNTIMES.mobilint.models`에 공개 모델 식별자에서 변환된 모델로 가는 매핑을 명시합니다. 예를 들어 기본 설정은 `Qwen/Qwen3-0.6B`를 `mobilint/Qwen3-0.6B`로 매핑합니다. 매핑은 다운로드 권한이나 모델 존재 여부를 확인하지 않습니다.
- **Rebellions:** `rbln_config.json`이 있는 optimum-rbln 산출물 디렉터리를 `RUNTIMES.rebellions.models`에 지정하거나, 그 디렉터리를 모델로 넘깁니다. 엔진 하나가 보드 한 장을 쓰도록 컴파일된 산출물만 받습니다. 보드 한 장짜리 독립 엔진 여러 개는 지원합니다. 런타임은 컴파일된 배치, 시퀀스 길이, KV 블록 설정을 읽으며, 컴파일된 한도가 있으면 요청한 배치·시퀀스 한도는 그 값을 넘을 수 없습니다. Unified-vLLM으로 컴파일·검증한 산출물을 ID로 고정해 쓰려면 [모델 변환 안내](docs/conversion.ko.md)의 `RUNTIMES.rebellions.artifacts`를 사용하세요.

모델 가중치, 토크나이저, 변환된 모델, 컴파일 산출물은 이 저장소에 들어 있지 않습니다. 이것들의 라이선스와 접근 조건은 이 프로젝트의 라이선스와 별개입니다.

## 설치

저장소를 clone한 뒤 `pyproject.toml`, `requirements.txt`, `configs/`가 있는 저장소 루트에서 아래 명령을 실행합니다.

```bash
git clone https://github.com/LSM-Opt/MAP.git
cd MAP
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

unified_vllm --help
unified_vllm devices
```

`requirements.txt`는 로컬 배포 패키지 세 개를 모두 편집 가능 모드로 설치합니다. 경로가 상대 경로이므로 저장소 루트에서 설치하세요. 설치 후에도 소스 checkout을 지우지 마세요. `devices` 명령은 없는 벤더 도구나 실패한 조회까지 포함한 JSON 목록을 출력합니다. 명령이 성공적으로 끝났다고 해서 가속기가 추론할 준비가 되었다는 뜻은 아닙니다.

배포 이름은 `unified-vllm`, 명령은 `unified_vllm`, Python import 이름은 **`unified_vLLM`**(대소문자 구분)입니다. `python -m unified_vLLM`도 같은 CLI를 실행합니다.

## 로컬 설정

저장소 루트에서 실행합니다.

```bash
# 파일을 쓰지 않고 제안된 설정만 확인합니다.
unified_vllm setup --dry-run

# 탐색한 설정을 configs/meta_local.yaml에 기록합니다.
unified_vllm setup
```

`setup`은 이미 있는 Python 환경과 Rebellions 산출물을 찾습니다. 소프트웨어 설치, 모델 변환, 산출물 컴파일, 모델 로딩은 하지 않습니다. 기본적으로 홈 디렉터리와 저장소의 상위 디렉터리를 정해진 깊이까지 찾습니다.

탐색 범위를 줄이거나 엔진 환경을 직접 고르려면 아래 예시 경로를 호스트의 실제 경로로 바꾸세요.

```bash
unified_vllm setup --search /path/to/environments --search /path/to/compiled-models
unified_vllm setup --python nvidia=/path/to/nvidia-venv
unified_vllm setup --python mobilint=/path/to/mobilint-venv
unified_vllm setup --python rebellions=/path/to/rebellions-venv --model Qwen/Qwen3-0.6B
```

`--python`은 환경 디렉터리나 Python 실행 파일을 받으며, 벤더마다 한 번씩 지정합니다. 해당 벤더의 사용 가능한 장치가 탐색되어야 선택이 기록됩니다. 후보 환경이 여러 개 남으면 대화형 터미널에서는 선택을 묻습니다. 비대화형 세션에서는 남은 후보를 출력하고 0이 아닌 상태로 끝납니다. `--dry-run`을 쓰지 않으면 일부만 채운 로컬 설정이 기록될 수 있습니다. 종료 상태 0은 탐색된 사용 가능한 벤더마다 엔진 Python이 선택되었다는 뜻일 뿐, 모델 준비나 P/D 조건을 보증하지 않습니다.

### 설정 선택과 덮어쓰기

- `--config`가 없으면 서빙과 `LLM`은 `configs/meta_local.yaml`이 있을 때 그것을, 없으면 `configs/meta_demo.yaml`을 씁니다. 두 경로 모두 현재 작업 디렉터리 기준입니다.
- 생성된 로컬 파일은 `BASE: meta_demo.yaml`을 씁니다. `BASE`는 로컬 파일 위치를 기준으로 찾습니다. `BASE`를 중첩해서 참조할 수는 없습니다.
- 로컬 `RUNTIMES` 매핑은 기본 설정 위에 병합됩니다. 로컬 `PROFILES` 항목은 뒤에 추가되므로 `IDX` 값이 겹치면 안 됩니다.
- `RUNTIMES.<vendor>.python`은 엔진 인터프리터를 고릅니다. 지정하지 않으면 게이트웨이의 현재 인터프리터를 쓰는데, 벤더 패키지가 없으면 보통 실패합니다.
- `setup`에서 `--config`는 기본 설정을, `--output`은 저장 위치를 고릅니다. `setup`에는 `BASE`가 없는 기본 파일을 넘기세요.
- `configs/meta_local.yaml`은 공개하지 마세요. 저장소의 `.gitignore`가 이 파일을 제외하지만, 로컬 설정을 커밋하기 전에 stage된 diff를 확인하세요.

최소한의 NVIDIA 덮어쓰기 예시입니다. 쓰기 전에 예시 경로를 바꾸세요.

```yaml
BASE: meta_demo.yaml
RUNTIMES:
  nvidia:
    python: /path/to/nvidia-venv/bin/python
```

기본 설정은 NVIDIA와 Mobilint 엔진에 `trust_remote_code`를 켭니다. 신뢰하는 모델 출처만 쓰고, 배포 환경에 맞게 이 설정을 검토하세요.

## 온라인 서빙

```bash
# 탐색된 장치 중 사용 가능한 장치를 자동으로 선택합니다.
unified_vllm serve --model Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8000

# 기본 프로파일을 직접 지정합니다: H100 + A100, 일반 서빙.
unified_vllm serve --model Qwen/Qwen3-0.6B --idx 4
```

기본 프로파일은 `0` A100, `1` H100, `2` RTX 5090, `3` MLA100, `4` H100 + A100, `5` H100 프리필 + A100 디코드, `6` RTX 5090 + MLA100, `7` CA22 한 장, `8` CA22 두 장, `9` RTX 5090 + RTX 3090 + CA22 두 장입니다. 필요한 장치와 런타임 환경이 있을 때만 프로파일을 쓰세요. `GPU0`, `NPU0` 같은 논리 이름은 프로파일의 자리 이름이며, 물리 장치 번호와 같지 않을 수 있습니다.

선택 옵션으로 `--config PATH`, `--startup-timeout SECONDS`(기본 `300`, 엔진별), `--request-timeout SECONDS`(기본 `600`, HTTP 클라이언트 timeout 설정)가 있습니다. `--request-timeout`은 스트리밍 요청이나 여러 단계로 이뤄진 P/D 요청 전체에 대한 하나의 마감 시간이 아닙니다.

`serve`는 기본적으로 쓸 수 있는 장치를 모두 띄웁니다. 측정한 프로파일과 `--objective`를 지정하면 요청에 가장 알맞은 장치만 띄웁니다. `unified_vllm plan`은 엔진을 띄우지 않고 구성을 보여 줍니다. [비용 모델과 스케줄링 안내](docs/cost-and-scheduling.ko.md)를 보세요.

엔진이 여러 개이면 `--policy`로 요청을 보낼 엔진을 고르는 기준을 정합니다. 예: `--policy least_load`. 요청은 엔진에 자리가 날 때까지 게이트웨이에서 기다립니다. [요청 배정 안내](docs/request-routing.ko.md)를 보세요.

게이트웨이는 선택된 엔진이 모두 기동을 마친 뒤에 요청을 받습니다. 운영 중에 독립 엔진 하나가 실패하면 남은 엔진이 요청을 처리합니다. P/D 프로파일은 두 단계에 모두 준비된 엔진이 있어야 합니다. 이때 `/status`는 `"ready": false`와 함께 실패한 엔진을 `unavailable`에 표시합니다. 엔진을 자동으로 재시작하지 않으며, 실패한 엔진에서 처리 중이던 요청을 다시 시도하지도 않습니다.

다른 터미널에서:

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

요청의 `model`은 `serve`에 넘긴 공개 식별자와 같아야 합니다. chat 요청은 선택된 모든 엔진에 쓸 수 있는 chat template이 있어야 합니다. 스트리밍은 completion 요청에 `"stream": true`를 넣고 `curl -N`을 쓰세요. 게이트웨이가 검사하지 않는 요청 옵션은 선택된 백엔드가 처리하므로 벤더나 버전에 따라 다를 수 있습니다.

| 메서드와 경로 | 동작 |
| --- | --- |
| `POST /v1/completions` | 텍스트 completion. 일반 모드는 요청 전체를 엔진 하나로 보냅니다. |
| `POST /v1/chat/completions` | 백엔드의 chat template을 쓰는 chat completion. |
| `GET /v1/models` | 요청을 처리할 수 있으면 공개 모델 하나를 보여 주고, 아니면 `503`을 돌려줍니다. |
| `GET /health`, `GET /status` | 백엔드 상태를 직접 확인하고 엔진 정보를 돌려줍니다. 요청을 처리할 수 있으면 `200`, 아니면 `503`입니다. |
| `GET /metrics/{logical}` | 엔진 하나의 `/metrics`를 전달합니다. 예: `/metrics/GPU0`. |
| `GET /scheduler/decisions` | 최근에 끝난 요청마다 고른 엔진과 이유, 측정한 시간을 돌려줍니다. |
| `GET /requests/{request_id}/progress` | 요청 시 지정한 P/D 진행 기록을 돌려주고, 없거나 만료되었으면 `404`입니다. |

전달된 completion의 `x-unified-vllm-devices`에는 논리 장치 이름, 물리 식별자, 설정된 제품명과 탐색된 제품명, 벤더, 역할을 담은 ASCII JSON 배열이 들어갑니다. 일반 응답은 엔진 하나를, P/D 응답은 보통 두 단계를 모두 보고합니다. 프리필 오류는 프리필 엔진을 보고합니다. 게이트웨이가 만든 오류에는 이 헤더가 없을 수 있습니다. 대기와 배정에 관한 헤더는 [요청 배정 안내](docs/request-routing.ko.md#4-배정-결과-확인하기)에 있습니다.

공개 게이트웨이에는 인증, TLS, 요청 속도 제한이 없습니다. 기본 바인딩 주소는 `127.0.0.1`입니다. 신뢰하는 호스트 밖으로 노출하기 전에 적절한 접근 통제를 두세요. 백엔드 API 키는 내부 엔진 연결만 보호합니다.

## Python API

저장소 루트에서 Python을 실행하거나 설정 경로를 명시합니다.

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

`LLM`은 `config`, `idx`(기본 `"auto"`), `engine_options`, `startup_timeout`, `request_timeout`, `selection`을 받습니다. `selection`을 지정하면 [비용 모델](docs/cost-and-scheduling.ko.md#3-고른-장치로-서빙하기)이 고른 장치만 띄웁니다. `engine_options`는 선택된 모든 엔진에 적용되며, 모델, 병렬화 설정, KV 전송 설정처럼 프로파일이 관리하는 옵션은 덮어쓸 수 없습니다. 자식 프로세스를 정리하려면 context manager를 쓰거나 `close()`를 호출하세요.

`generate()`는 문자열 하나나 문자열 리스트를 받습니다. `SamplingParams` 객체와 생성 키워드 인자 중 하나만 넘기세요. 지원하는 샘플링 필드는 `max_tokens`, `temperature`, `top_p`, `seed`, `stop`, `ignore_eos`입니다. vLLM의 클래스가 아니라 이 프로젝트의 `SamplingParams`를 쓰세요.

결과는 `request_id`, `prompt`, `prompt_token_ids`, `outputs`, `device`, `metrics`, `num_cached_tokens`를 가진 `RequestOutput` 객체입니다. `text`는 첫 번째 completion을 바로 꺼내는 편의 속성입니다. metrics에는 경과 시간, 생성 토큰 수, 초당 토큰 수, 그리고 백엔드가 주면 첫 토큰 지연이 들어갑니다. 첫 토큰 지연은 `None`일 수 있습니다. 이 API에는 스트리밍이나 chat 메서드가 없고, 프롬프트 리스트를 여러 엔진에서 병렬로 실행하지 않습니다.

## 프리필/디코드 분리

P/D에는 NVIDIA 장치가 정확히 두 개 있어야 하고, 두 장치가 같은 모델과 Python 환경, vLLM `0.28.0`, 설치된 호환 `nixl` 패키지를 써야 합니다. 런타임은 NIXL이 있는지 확인하지만 버전은 고정하지 않습니다.

기본 프로파일 `5`는 H100에 프리필을, A100에 디코드를 맡깁니다.

```bash
unified_vllm serve --model Qwen/Qwen3-0.6B --idx 5
```

Python API에서는 `LLM("Qwen/Qwen3-0.6B", idx=5)`를 씁니다. 오프라인 실행이 성공하면 `GPU0->GPU1` 같은 장치 문자열이 결과에 나옵니다.

프리필 단계는 토큰 하나를 생성하고 버립니다. 게이트웨이나 오프라인 조정기가 KV 위치 메타데이터를 디코드에 넘기고, 캐시 데이터는 NIXL이 옮깁니다. P/D에서는 prefix caching을 끄고, 전송 메타데이터가 없거나 비어 있으면 거부합니다.

온라인 P/D는 텍스트 프롬프트 하나, 또는 `content`가 문자열인 chat 메시지를 지원합니다. 프롬프트 리스트, 여러 completion 요청(`n`이 `1`이 아님), `1`이나 `null`이 아닌 `best_of`, null이 아닌 `prompt_logprobs`, 켜진 `echo`, 호출자가 직접 넣은 비어 있지 않은 `kv_transfer_params`는 거부합니다.

P/D 요청을 추적하려면 `x-unified-vllm-request-id`에 새로 만든 UUID의 `.hex` 값처럼 고유한 32자리 소문자 16진수 값을 넣어 보내세요. 같은 값으로 `/requests/{request_id}/progress`를 조회합니다. 기록되는 이벤트는 `prefill_done`과 `kv_transfer_requested`이며, 뒤의 것은 전송 단계에 들어갔다는 뜻이지 전송 완료가 확인되었다는 뜻이 아닙니다. `done`은 오류를 포함해 처리가 끝났다는 뜻입니다. 기록은 임시이며 완료된 기록은 60초 뒤 만료됩니다. 일반 서빙은 진행 기록을 만들지 않습니다.

## 장치 모니터링 (all-smi)

`unified_vllm all-smi`는 이 호스트의 GPU와 NPU를 [all-smi](https://github.com/lablup/all-smi) 실시간 화면으로 보여 줍니다. `all-smi` 뒤의 인자는 모두 그대로 all-smi에 전달되므로, `unified_vllm all-smi --help`는 all-smi 자체의 옵션을 보여 줍니다.

원본 all-smi 0.28.1은 Rebellions NPU를 이름만 표시하고, NPU 값을 GPU 패널 평균에 섞습니다. `tools/all-smi-npu/all-smi-npu.patch`는 로컬 화면에 다음을 추가합니다.

- 보드별 NPU 행: 사용률, 메모리, 온도, 전력과 P-state, 상태, 시리얼 번호, 펌웨어, KMD, PCIe 링크, 버스, NUMA 노드, 장치 노드.
- GPU와 NPU가 함께 있는 호스트에서는 GPU Metrics 옆에 NPU Metrics 패널을 두고, GPU Metrics는 GPU만 집계합니다.
- 가속기가 2~4개이면 장치마다 상자 하나(예: GPU 2장과 CA22 2장을 2 x 2로 배치)를 두고, CPU 패널 아래 빈 공간을 System 상자(호스트 RAM, 가속기 전력)로 채웁니다.
- 프로세스 목록 수정: 가속기 메모리를 쓰는 프로세스가 전체 갱신 사이에 목록에서 빠지지 않습니다.

한 번만 빌드하면 됩니다. 스크립트는 all-smi v0.28.1을 받아 패치를 적용하고, 패치한 모듈의 단위 테스트를 실행한 뒤 `tools/all-smi-npu/all-smi`를 설치합니다. git, Rust 1.96 이상, `protoc`가 필요합니다.

```bash
tools/all-smi-npu/build.sh
unified_vllm all-smi
```

`unified_vllm all-smi`는 `ALLSMI_BIN`에 지정한 실행 파일, `tools/all-smi-npu`에 빌드한 실행 파일, `PATH`의 `all-smi` 순서로 찾아 실행합니다. 빌드한 실행 파일은 저장소에 포함하지 않습니다. all-smi는 Apache-2.0 라이선스이며, 자세한 내용은 [NOTICE.md](NOTICE.md)에 있습니다.

## 제한 사항과 문제 해결

- 서버나 `LLM` 인스턴스 하나는 호스트 하나와 공개 모델 하나만 다룹니다. 엔진마다 `tensor_parallel_size=1`을 쓰며, 여러 호스트에 걸친 분산 서빙이나 벤더 간 모델 분할은 구현되어 있지 않습니다.
- MIG가 켜진 NVIDIA 장치는 사용할 수 없음으로 표시됩니다. Rebellions 다중 보드 RSD 산출물과 벤더 간 P/D는 지원하지 않습니다.
- `CUDA_VISIBLE_DEVICES`를 숫자로 지정하면 게이트웨이 Python으로 별도 PyTorch 조회를 실행합니다. PyTorch가 없는 가벼운 게이트웨이 환경에서는 마스크를 지정하지 않거나 GPU UUID를 쓰세요. 조회 실패 이유는 탐색 진단에 나옵니다.
- 자동 선택은 쓸 수 없는 장치나 NPU 매핑·산출물이 없는 장치를 건너뛸 수 있습니다. 포함된 장치의 런타임 검사나 모델 로딩이 실패하면 기동이 실패하며, 다른 엔진으로 대체하지 않습니다.
- 런타임을 찾지 못하면 `RUNTIMES.<vendor>.python`을 확인하고 환경을 명시해 `setup`을 실행하세요. 설정 오류는 작업 디렉터리, `BASE`, 모델 매핑, 프로파일 번호를 확인하세요.
- 엔진 로그 경로는 기동 로그와 `/status`에 나옵니다. 모델 로딩, 메모리, 백엔드 오류를 확인할 때 보세요. 로그를 공유하기 전에 민감한 경로와 내용을 지우세요.
- CLI 도움말과 진단 메시지 일부는 한국어입니다. 영어 문서가 있다고 해서 프로그램 메시지가 번역되어 있다는 뜻은 아닙니다.

## 소스 구조

```text
MAP/
├── README.md, README.ko.md, CONTRIBUTING.md, CONTRIBUTING.ko.md, LICENSE.md, NOTICE.md
├── pyproject.toml
├── requirements.txt
├── configs/
│   ├── meta_demo.yaml, meta_artifact.example.yaml
│   └── conversion_*.json     # 빌드·검증 예시
├── docs/
│   ├── conversion.md, conversion.ko.md
│   ├── cost-and-scheduling.md, cost-and-scheduling.ko.md
│   └── request-routing.md, request-routing.ko.md
├── tests/                    # 단위 테스트. 가속기 불필요
├── tools/
│   ├── all-smi-npu/          # all-smi NPU 패치, build.sh, LICENSE.all-smi
│   └── make_ca22_mlp_spec.py, make_ca22_reference.py
└── unified_vLLM/
    ├── __init__.py, __main__.py
    ├── cli.py, server.py, llm.py, outputs.py, pd.py, progress.py, all_smi.py
    ├── dispatch.py, policy.py, metering.py  # 대기열, 배정 정책, 요청 측정
    ├── hetero-runtime/       # hetero_runtime으로 설치
    │   ├── pyproject.toml
    │   ├── config.py, devices.py, local_setup.py, plan.py
    │   ├── online.py, offline.py, processes.py
    │   ├── cost.py, profiler.py  # 비용 모델과 측정
    │   ├── worker.py, vllm_cli.py, errors.py, __init__.py, requirements.txt
    │   └── conversion/       # 모델 변환, 컴파일, 검증, 산출물 저장소
    └── hetero-scheduler/     # hetero_scheduler로 설치
        └── pyproject.toml, core.py, selectors.py, __init__.py, requirements.txt
```

단위 테스트는 `python -m unittest discover -s tests`로 실행합니다. GitHub Actions가 모든 pull request와 `main` push에서 같은 테스트를 실행하며, 가속기는 사용하지 않습니다. 개발 중 확인 방법과 하드웨어 검증 안내는 [CONTRIBUTING.ko.md](CONTRIBUTING.ko.md)를 보세요.

## 기여와 라이선스

기여 방법은 [CONTRIBUTING.ko.md](CONTRIBUTING.ko.md)를, 저작자 표시와 아직 정해지지 않은 배포 항목은 [NOTICE.md](NOTICE.md)를 보세요. 이 프로젝트는 [Apache License 2.0](LICENSE.md)으로 배포됩니다. 외부 엔진, SDK, 의존성, 모델은 각자의 조건을 따릅니다.
