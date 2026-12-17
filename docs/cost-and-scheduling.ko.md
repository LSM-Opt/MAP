<p align="right">
  <a href="cost-and-scheduling.md"><img alt="English" src="https://img.shields.io/badge/English-8c959f?style=for-the-badge"></a>
  <a href="cost-and-scheduling.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-1f6feb?style=for-the-badge"></a>
</p>

# 비용 모델과 스케줄링 안내

Unified-vLLM은 가속기마다 모델의 실행 속도와 에너지를 측정하고, 그 결과로 사용할 장치를 고를 수 있습니다.

- [1. 장치 측정하기](#1-장치-측정하기)
- [2. 장치 비교하기](#2-장치-비교하기)
- [3. 고른 장치로 서빙하기](#3-고른-장치로-서빙하기)
- [측정값을 사용하는 조건](#측정값을-사용하는-조건)
- [정확도](#정확도)
- [요청 배정 시뮬레이션](#요청-배정-시뮬레이션)
- [제한 사항](#제한-사항)

## 1. 장치 측정하기

```bash
unified_vllm profile --model Qwen/Qwen3-0.6B --output ./profiles
```

`serve`와 같은 엔진을 띄운 뒤 한 번에 엔진 하나씩 요청을 보내고, 엔진마다 JSON 파일을 하나씩 만듭니다. 장치에서 다른 작업이 돌고 있으면 결과가 달라지므로 먼저 멈추세요. 특정 구성을 측정하려면 `serve`처럼 `--config`와 `--idx`를 지정합니다. P/D 프로파일은 측정할 수 없습니다.

| 옵션 | 기본값 | 의미 |
| --- | --- | --- |
| `--grid` | `128:128,512:128,128:512` | 측정할 요청 길이. `입력:출력` 토큰 수 |
| `--repeats` | `3` | 길이마다 보내는 요청 수. 중앙값을 기록 |
| `--idle-seconds` | `10` | 유휴 전력을 재는 시간 |
| `--concurrency` | `auto` | 요청 1~N개를 동시에 보내는 측정도 수행. `auto`는 엔진의 `max_num_seqs`(CA22는 컴파일된 배치 크기)까지 측정하고, 이 값이 없으면 건너뜀. `off`는 항상 건너뜀 |
| `--concurrency-workload` | `128:512` | 동시 측정에 쓰는 요청 길이 |

파일에는 다음 내용이 들어갑니다.

- 길이별 첫 토큰까지의 시간(TTFT), 출력 토큰 간 시간(TPOT), 전체 시간
- 보드 전력과 에너지. 전체 값과 유휴 전력을 뺀 값
- 요청을 2개 이상 동시에 보냈을 때: 동시 요청 수별 단계 시간과 전력, 새 입력이 들어오면 실행 중인 요청이 멈추는지 여부
- 측정할 때의 엔진 옵션, SDK 버전, 환경 변수

에너지는 가속기 보드만 포함하며 호스트는 포함하지 않습니다. 전력은 `nvidia-smi`와 `rbln-smi` 또는 `rbln-stat`으로 읽습니다. Mobilint 보드는 아직 전력을 읽지 못해 시간만 기록합니다. 요청이 전력 센서의 측정 간격에 비해 너무 짧으면 에너지를 기록하지 않고, 출력 토큰을 늘리라는 경고를 냅니다.

## 2. 장치 비교하기

```bash
unified_vllm cost --profiles ./profiles --workload 512:128 --slo-ttft-ms 500 --slo-tpot-ms 30
```

파일만 있으면 되므로 가속기가 없는 컴퓨터에서도 실행할 수 있습니다.

| `--objective` | 고르는 장치 |
| --- | --- |
| `energy`(이 명령의 기본값) | 시간 목표를 만족하는 장치 중 유휴 전력을 뺀 토큰당 에너지가 가장 적은 장치 |
| `latency` | 시간 목표를 만족하는 장치 중 전체 시간이 가장 짧은 장치 |
| `balanced` | 상대 시간, 상대 에너지, 정확도 손실의 합이 가장 작은 장치. 에너지나 정확도가 없는 장치가 하나라도 있으면 그 항목은 제외 |
| `all` | 고르지 않고, 요청 길이를 처리할 수 있는 장치를 모두 표시 |

`--slo-ttft-ms`와 `--slo-tpot-ms`는 시간 목표입니다. 만족하는 장치가 없으면 가장 빠른 장치를 고르고 `reason`에 `no_slo_match_fallback_latency`를 표시합니다. `--min-accuracy`는 정확도가 낮거나 측정되지 않은 장치를 제외합니다. 측정하지 않은 길이는 가장 가까운 측정값으로 추정하고 `extrapolated`로 표시합니다.

## 3. 고른 장치로 서빙하기

```bash
# 엔진을 띄우지 않고, 검사를 마친 구성과 선택 결과를 출력합니다.
unified_vllm plan --model Qwen/Qwen3-0.6B --objective energy --cost-profiles ./profiles --slo-tpot-ms 30

# 선택한 장치만 띄웁니다.
unified_vllm serve --model Qwen/Qwen3-0.6B --objective energy --cost-profiles ./profiles --slo-tpot-ms 30
```

`plan`과 `serve`의 기본값은 `all`이며, 지금까지처럼 쓸 수 있는 장치를 모두 띄웁니다. 번호가 붙은 프로파일은 장치를 이미 정해 두었으므로, 다른 목표는 `--idx auto`에서만 쓸 수 있습니다. 선택은 기동할 때 한 번만 하며, `--workload`로 지정한 길이(기본 `128:128`)를 기준으로 합니다.

Python에서는 다음과 같이 씁니다.

```python
from hetero_runtime.cost import load_profiles
from unified_vLLM import LLM

selection = {"objective": "energy", "workload": (512, 128), "slo": {"tpot_s": 0.03},
             "profiles": load_profiles("./profiles")}
with LLM("Qwen/Qwen3-0.6B", selection=selection) as llm:
    print(llm.plan.selection["selected"])
```

## 측정값을 사용하는 조건

`plan`과 `serve`는 띄우려는 엔진과 다음 항목이 모두 같은 측정값만 사용합니다.

- 실제 보드. 제품명만 같아서는 안 됨
- 모델, 그리고 산출물 ID 또는 모델 경로
- 엔진 옵션과 SDK 버전
- `OMP_NUM_THREADS`(셸에서 지정하지 않으면 CA22 엔진은 4)와 `VLLM_RBLN_SAMPLER`

맞는 측정값이 없는 장치는 `excluded_without_profile`에 표시됩니다. 남은 장치가 없으면 먼저 측정하라는 오류로 끝납니다. 위 항목을 바꿨다면 다시 측정하세요.

## 정확도

ID로 고정한 컴파일 산출물의 정확도는 [보드 검증](conversion.ko.md#4-보드에서-검증하기)에서 greedy로 생성한 토큰이 CPU 모델과 같은 비율입니다. 검증에 쓴 프롬프트만 반영하며, 검증한 그 보드에서만 인정합니다. 기준선과 결과가 일치한 산출물은 그 기준선의 정확도를 씁니다. 그 밖의 엔진은 `unmeasured`이므로 `--min-accuracy`를 지정하면 제외됩니다.

`profile`은 고정한 산출물에도 측정 결과를 저장합니다. 그러면 `plan`과 `serve`가 `--cost-profiles` 없이도 그 값을 사용합니다.

## 요청 배정 시뮬레이션

`hetero_scheduler`의 라우터는 요청마다 엔진을 따로 고릅니다. `serve`의 예측 기반 정책도 이 라우터를 사용합니다. [요청 배정 안내](request-routing.ko.md)를 보세요. 시뮬레이터는 장치 없이 측정값만으로 정책을 비교합니다.

```python
from hetero_runtime.cost import load_profiles, to_router_profile
from hetero_scheduler import simulate_serving
from hetero_scheduler.core import make_trace, summarize

profiles = {f"{p['device']['name']} {p['device']['index']}": to_router_profile(p) for p in load_profiles("./profiles")}
slo = {"ttft_s": 0.5, "tpot_s": 0.03}
trace = make_trace(seed=1, rate=4, count=200, token_pool=[1], input_lengths=[128, 512], output_lengths=[64, 256])
for policy in ("round_robin", "slo_energy"):
    result = simulate_serving(trace, profiles, policy, slo)
    print(policy, summarize(result["rows"], result["end_s"], slo))
```

| 정책 | 요청을 보내는 엔진 |
| --- | --- |
| `round_robin` | 순서대로 돌아가며 선택 |
| `least_load` | 맡은 요청이 가장 적은 엔진 |
| `earliest_finish` | 가장 먼저 끝낼 것으로 예측되는 엔진 |
| `slo_energy` | 새 요청과 실행 중인 요청이 모두 시간 목표를 지키면서 추가 에너지가 가장 적은 엔진 |
| `live_load` | 시간 목표를 지키는 엔진 중 가장 여유 있는 엔진(시뮬레이터 전용) |

`simulate_serving`에는 동시에 처리하는 요청 수(slots)가 기록된 프로파일이 필요합니다. 엔진에 `max_num_seqs`를 지정하거나 측정할 때 `--concurrency N`을 쓰세요. 동시 측정을 하지 않으면 요청이 늘어도 엔진이 느려지지 않는다고 가정하므로 예측이 부정확합니다. 요청마다 다른 시간 목표는 `Request.slo`에 지정합니다.

직접 만든 프로그램에서 라우터를 쓰려면 새 요청에 `select`, 첫 토큰에 `observe`, 완료 시 `complete`를 호출하세요. `calibrate=True`를 지정하면 실제 시간으로 이후 예측을 보정합니다.

## 제한 사항

- 시뮬레이터와 라우터는 같은 엔진 모델을 사용합니다. 따라서 그 모델 안에서 정책이 어떻게 다른지를 보여 줄 뿐, 모델이 실제 장치와 얼마나 맞는지는 알려 주지 않습니다.
- 한 호스트의 엔진들이 서로를 느리게 하지 않는다고 가정합니다.
- 접두사 캐시 적중, 샘플링 설정, P/D는 반영하지 않습니다. 측정에는 무작위 입력과 greedy 생성을 씁니다.
- 측정하지 않은 길이의 시간은 추정값입니다. 실제 요청과 비슷한 길이로 측정하세요.
