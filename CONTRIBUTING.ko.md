<p align="right">
  <a href="CONTRIBUTING.md"><img alt="English" src="https://img.shields.io/badge/English-8c959f?style=for-the-badge"></a>
  <a href="CONTRIBUTING.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-1f6feb?style=for-the-badge"></a>
</p>

# Unified-vLLM 기여 안내

Unified-vLLM에 기여해 주셔서 감사합니다. 버그 보고, 문서 개선, 재현 가능한 테스트, 구현 변경을 모두 환영합니다. 이 문서는 소스 구조, 개발 절차, 변경과 함께 제출할 근거를 설명합니다.

> **라이선스:** Apache License 2.0 ([LICENSE.md](LICENSE.md)). 담당 관리자와 배포 연락처는 아직 정해지지 않았습니다. [NOTICE.md](NOTICE.md#release-metadata-to-finalize)를 보세요.

## 기여 절차

1. [저장소 이슈](https://github.com/LSM-Opt/MAP/issues)에 버그나 제안할 변경을 적습니다. 버그라면 기대한 결과, 실제 결과, 최소 재현 방법을 넣으세요. API나 구조를 크게 바꾸는 변경은 구현 전에 먼저 논의하세요.
2. 저장소를 fork하고 기본 브랜치에서 작업 브랜치를 만듭니다.
3. 변경 범위를 좁게 유지합니다. 동작이 바뀌면 예시와 문서를 함께 고치고, 가능하면 해당 회귀 테스트를 추가하세요.
4. 아래의 관련 검사를 수행합니다. 통과한 것, 실패한 것, 검사하지 못한 것을 기록하세요.
5. 문제, 바뀐 동작, 검증 근거를 설명하는 pull request를 제출합니다. 관련 이슈를 연결하고 관리자 의견에 답하세요.

저장소 주소는 <https://github.com/LSM-Opt/MAP>입니다. 담당 관리자와 배포 연락처는 아직 정해지지 않았으며, 현황은 [NOTICE.md](NOTICE.md#release-metadata-to-finalize)에 있습니다.

## 라이선스와 제3자 자료

제출할 권한이 있는 자료만 기여하세요. 필요하면 소속 기관의 승인도 받아야 합니다. 기여 조건은 [Apache License 2.0 제5조](LICENSE.md)를 따릅니다. 별도로 명시하지 않는 한, 포함을 목적으로 제출한 기여는 별도 계약이 없을 때 이 라이선스로 제출된 것으로 봅니다.

제3자 소스를 저장소에 복사하지 마세요. 의존성이 필요하면 해당 배포 패키지의 `pyproject.toml`에 추가하고, pull request에 출처, 버전 범위, 라이선스, 관련 재배포 고지를 적으세요. 예외가 필요하면 관리자와 검토하고 해당 업스트림 고지를 보존하세요. 별도 프로세스로 실행한다고 해서 라이선스나 재배포 의무가 해결된다고 가정하지 마세요.

CLA나 DCO/sign-off 요구 사항은 없습니다. 추가 기여 계약이 필요해지면 기여자에게 요구하기 전에 이 저장소에 먼저 공개해야 합니다.

## 개발 환경

리눅스와 Python 3.10 이상을 씁니다. 저장소 루트에서:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

게이트웨이, 런타임, 스케줄러가 편집 가능한 배포 패키지 세 개로 설치됩니다. 게이트웨이 환경과 벤더 엔진 환경은 분리하세요. 설치된 엔진 인터프리터는 `configs/meta_local.yaml`이나 명시적으로 고른 다른 설정의 `RUNTIMES.<vendor>.python`에 지정합니다. Unified-vLLM은 드라이버, SDK, 벤더 vLLM 패키지, 모델 산출물을 설치하지 않습니다.

`configs/meta_local.yaml`, 가상환경, 모델 산출물, 인증 정보, 호스트 고유 경로, 원시 측정 데이터는 커밋하지 마세요. 저장소의 `.gitignore`가 흔한 경우를 제외하지만, 커밋 전에 stage된 diff를 꼭 확인하세요. 설정과 런타임 조건은 [README.ko.md](README.ko.md)를 보세요.

## 패키지 경계와 코딩 지침

| 소스 디렉터리 | 설치되는 import 이름 | 역할 |
| --- | --- | --- |
| `unified_vLLM/` | `unified_vLLM` | 사용자 API, CLI, HTTP 게이트웨이, 출력 타입, P/D 조정 |
| `unified_vLLM/hetero-runtime/` | `hetero_runtime` | 장치 탐색, YAML 설정, setup, 실행 계획, 엔진 프로세스 수명 관리 |
| `unified_vLLM/hetero-scheduler/` | `hetero_scheduler` | CPU만 쓰는 라우팅 도우미와 시뮬레이션 정책 |

- 부모 게이트웨이와 스케줄러 프로세스에서 가속기 라이브러리를 import하지 마세요. vLLM은 자식 진입점인 `worker.py`와 `vllm_cli.py`로 실행하며, CUDA 검증 조회도 자식 프로세스에서 실행합니다.
- CLI와 Python API의 초기화는 `hetero_runtime.plan.prepare_plan()`으로 일관되게 유지하세요.
- 런타임·설정 실패에는 `UnifiedVLLMError` 계층을 쓰고, 정확한 `stage`와 실행 가능한 `action`을 넣으세요. 공개 API가 인자 검증에 쓰는 일반 `ValueError`, `TypeError` 동작은 유지하세요.
- 새 주석과 docstring은 영어로 쓰세요. 문서에 없는 옵션을 새로 만들거나, 사용자 실행 경로에 연결되지 않은 기능을 약속하지 마세요.
- 기동 실패, timeout, 중단, 클라이언트 취소 시의 정리 동작을 유지하세요. 런타임이 소유하지 않은 프로세스는 절대 종료하지 마세요.
- 라우팅, 준비 상태, 백엔드 버전, P/D 제약에 대한 변경은 명시적으로 드러내세요. 라운드로빈 서빙과 시뮬레이터의 다른 정책은 서로 다른 코드 경로입니다.
- 공개하는 예시와 진단 출력은 정리하세요. 인증 토큰, 비공개 프롬프트, 사용자 이름, 개인 이메일 주소, 호스트 이름, 장치 고유 경로를 넣지 마세요.

formatter와 linter는 아직 설정되어 있지 않습니다. 저장소에 추가되기 전까지는 새 검사를 기존 프로젝트 요구 사항처럼 설명하지 마세요.

## 검증

### 모델을 올리지 않는 검사

설치 후 저장소 루트에서 실행합니다.

```bash
python -m compileall -q unified_vLLM
unified_vllm --help
unified_vllm serve --help
unified_vllm setup --help
unified_vllm devices
unified_vllm setup --dry-run --search ./configs
```

마지막 명령은 일부러 `configs/`만 찾습니다. 쓸 수 있는 환경이 없다고 보고하고 상태 `1`로 끝날 수 있는데, 가속기가 설정되지 않은 호스트에서는 정상적인 진단입니다. `devices`는 벤더 도구가 없다고 보고하면서도 성공으로 끝날 수 있습니다. 종료 상태를 하드웨어 검사로 보지 말고 JSON 조회 결과를 읽으세요.

하드웨어와 무관하게 import와 기본 프로파일을 확인합니다.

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

### 자동 테스트

`tests/`의 단위 테스트는 Python `unittest`를 사용하며, 가속기나 벤더 SDK 없이 실행됩니다. 벤더 API는 mock으로 대체합니다. 저장소 루트에서 실행하세요.

```bash
python -m unittest discover -s tests
```

CPU에서 실제 변환을 실행하는 테스트는 PyTorch나 Transformers가 없으면 건너뜁니다. 이 테스트까지 실행하려면 별도 개발 환경에 CI와 같은 버전을 설치하세요.

```bash
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.6
```

GitHub Actions([tests.yml](.github/workflows/tests.yml))는 모든 pull request와 `main` push에서 같은 명령을 Python 3.10과 3.12로 실행합니다. 이 테스트를 통과했다고 해서 실제 가속기에서의 동작이 확인된 것은 아닙니다.

런타임을 바꿀 때는 바뀐 동작에 대한 테스트를 추가하세요. 탐색 결과 파싱, 중복 YAML 키, 장치 매핑, 없는 런타임, P/D 요청 검증, 준비 상태, 실패 후 정리 등 아직 테스트가 없는 부분이 좋은 대상입니다.

### 가속기가 필요한 검사

서빙을 바꿨다면 [README.ko.md](README.ko.md#온라인-서빙)대로 해당 모델과 프로파일로 서버를 띄운 뒤 다음을 확인합니다.

- `/health`, `/status`: 보고된 엔진 상태와 매핑된 장치 식별자를 포함해 확인합니다.
- `/v1/models`, `/v1/completions`: `x-unified-vllm-devices`를 포함해 확인합니다.
- 모델에 chat template이 있으면 `/v1/chat/completions`, 스트리밍에 영향이 있으면 스트리밍도 확인합니다.
- 공통 실행 계획이나 worker 동작이 바뀌면 오프라인 `LLM.generate()`를 확인합니다.
- 수명 관리 코드가 바뀌면 기동 실패, timeout, 종료 동작을 확인합니다.
- P/D 코드가 바뀌면 프리필·디코드 두 단계, 전송 메타데이터, 거부되는 요청 형태를 모두 확인합니다.

OS, Python 버전, 하드웨어, 드라이버·SDK 버전, 정확한 벤더 패키지 버전, 모델 식별자 또는 정리된 산출물 설명, 선택한 프로파일, 관련 엔진 옵션을 보고하세요. mock 테스트와 실제 하드웨어 실행을 구분하세요. 하드웨어가 없으면 그렇다고 분명히 적고, 하드웨어 검사를 통과로 표시하지 마세요.

## 장치 벤더 추가

아래 경로는 저장소 루트 기준입니다.

| 위치 | 고려할 점 |
| --- | --- |
| `unified_vLLM/hetero-runtime/devices.py` | 필요하면 `VENDORS`, 탐색, 파싱, 사용 가능 여부 검사, 제품명 정규화(`PRODUCT_PATTERNS`)를 확장합니다. 안정적인 물리 식별자를 유지하세요. |
| `unified_vLLM/hetero-runtime/config.py` | 런타임 검증과 새 설정 필드를 검토합니다. |
| `unified_vLLM/hetero-runtime/plan.py` | 런타임 패키지·버전 검사, 모델 전제 조건, 장치 고정, 엔진 옵션을 확장합니다. 지금의 Mobilint 기본 분기에 기대지 말고 벤더 분기를 명시적으로 추가하세요. |
| `unified_vLLM/hetero-runtime/local_setup.py` | 환경 선택과 벤더별 산출물 탐색·매핑을 필요에 맞게 지원합니다. |
| `unified_vLLM/hetero-runtime/online.py`, `offline.py`, `worker.py`, `vllm_cli.py` | 새 백엔드가 기존 서빙·오프라인 인터페이스와 수명 관리 규칙을 지원하는지 확인합니다. |
| `configs/meta_demo.yaml` | 이식 가능한 런타임 기본값과 모델 매핑을 추가합니다. 로컬 인터프리터와 산출물 경로는 이 파일에 넣지 마세요. |
| `README.md`, `README.ko.md`, `NOTICE.md` | 실제 지원 범위, 환경 요구 사항, 외부 구성 요소, 라이선스 근거를 문서화합니다. |

파서와 설정 사례를 추가하고, 대상 하드웨어에서의 통합 결과를 기록하세요. 새 벤더가 자동으로 P/D를 지원하지는 않습니다. 이 구현은 NVIDIA 장치 두 개 사이의 P/D만 허용합니다.

## Pull request 점검 목록

- [ ] 설명에 문제와 바뀐 동작이 적혀 있습니다.
- [ ] 설치와 위의 관련 검사를 수행했고, 제한 사항과 건너뛴 검사를 밝혔습니다.
- [ ] 하드웨어 결과를 주장한다면 시험 환경과 패키지 버전을 밝혔습니다.
- [ ] 공개 예시, 경로, 기본값, 지원 옵션이 바뀐 코드와 일치합니다.
- [ ] 부모 프로세스나 스케줄러 프로세스에 가속기 라이브러리 import를 추가하지 않았습니다.
- [ ] 영향을 받는 경로의 정리와 오류 처리가 여전히 올바릅니다.
- [ ] stage된 diff에 인증 정보, 로컬 설정, 비공개 데이터, 모델 산출물, 관계없는 생성 파일이 없습니다.
- [ ] 새 의존성의 버전 범위, 라이선스, 해당 고지를 밝혔습니다.

## 연락

일반적인 질문과 버그 보고는 [저장소 이슈](https://github.com/LSM-Opt/MAP/issues)를 쓰세요. 배포 연락처와 비공개 보안 신고 경로는 [NOTICE.md](NOTICE.md#release-metadata-to-finalize)에서 아직 지정되지 않았습니다. 공개 이슈에 인증 정보나 비공개 데이터를 올리지 마세요.
