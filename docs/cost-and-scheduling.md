<p align="right">
  <a href="cost-and-scheduling.md"><img alt="English" src="https://img.shields.io/badge/English-1f6feb?style=for-the-badge"></a>
  <a href="cost-and-scheduling.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-8c959f?style=for-the-badge"></a>
</p>

# Cost model and scheduling guide

Unified-vLLM can measure how fast each accelerator runs a model and how much energy it uses, and choose a device from those measurements.

- [1. Measure the devices](#1-measure-the-devices)
- [2. Compare the devices](#2-compare-the-devices)
- [3. Serve on the chosen device](#3-serve-on-the-chosen-device)
- [When a measurement is used](#when-a-measurement-is-used)
- [Accuracy](#accuracy)
- [Simulate request routing](#simulate-request-routing)
- [Limits](#limits)

## 1. Measure the devices

```bash
unified_vllm profile --model Qwen/Qwen3-0.6B --output ./profiles
```

This starts the same engines as `serve`, sends requests to one engine at a time, and writes one JSON file per engine. Stop other work on the devices first, because it changes the result. Use `--config` and `--idx` as with `serve` to measure a particular configuration. P/D profiles cannot be measured.

| Option | Default | Meaning |
| --- | --- | --- |
| `--grid` | `128:128,512:128,128:512` | Request lengths to measure, as `input:output` tokens |
| `--repeats` | `3` | Requests per length; the median is stored |
| `--idle-seconds` | `10` | Time to measure idle power |
| `--concurrency` | `auto` | Also measure 1 to N requests at once. `auto` uses the engine's `max_num_seqs` (for CA22, the compiled batch size) and skips this step when it is not set; `off` always skips it |
| `--concurrency-workload` | `128:512` | Request length for that step |

Each file holds:

- time to first token (TTFT), time per output token (TPOT) and total time for each length
- board power and energy, in total and above idle
- with two or more requests at once: step time and power per level, and whether a new prompt stops the running requests
- the engine options, SDK versions and environment variables of the measurement

Energy covers the accelerator board only, not the host. Power is read from `nvidia-smi` and from `rbln-smi` or `rbln-stat`; Mobilint boards have no power reading yet, so their profiles contain times only. A request that is too short for the power sensor gets no energy value, and a warning asks for more output tokens.

## 2. Compare the devices

```bash
unified_vllm cost --profiles ./profiles --workload 512:128 --slo-ttft-ms 500 --slo-tpot-ms 30
```

This needs the files only, so it also runs on a computer without accelerators.

| `--objective` | Chooses |
| --- | --- |
| `energy` (default here) | Least energy above idle per token among the devices that meet the targets |
| `latency` | Shortest total time among the devices that meet the targets |
| `balanced` | Best sum of relative time, relative energy and accuracy loss. Energy or accuracy is left out when a device lacks it |
| `all` | Nothing; lists every device that fits the request |

`--slo-ttft-ms` and `--slo-tpot-ms` are targets. If no device meets them, the fastest one is chosen and `reason` says `no_slo_match_fallback_latency`. `--min-accuracy` excludes devices with a lower or an unmeasured accuracy. A length that was not measured uses the nearest measured one and is marked `extrapolated`.

## 3. Serve on the chosen device

```bash
# Show the checked configuration and the choice without starting an engine.
unified_vllm plan --model Qwen/Qwen3-0.6B --objective energy --cost-profiles ./profiles --slo-tpot-ms 30

# Start only the chosen device.
unified_vllm serve --model Qwen/Qwen3-0.6B --objective energy --cost-profiles ./profiles --slo-tpot-ms 30
```

The default objective for `plan` and `serve` is `all`, which starts every usable device as before. Other objectives work with `--idx auto` only, because a numbered profile already names its devices. The choice is made once, at startup, for the length given by `--workload` (default `128:128`).

The same choice in Python:

```python
from hetero_runtime.cost import load_profiles
from unified_vLLM import LLM

selection = {"objective": "energy", "workload": (512, 128), "slo": {"tpot_s": 0.03},
             "profiles": load_profiles("./profiles")}
with LLM("Qwen/Qwen3-0.6B", selection=selection) as llm:
    print(llm.plan.selection["selected"])
```

## When a measurement is used

`plan` and `serve` use a measurement only if all of these match the engine that would start:

- the physical board, not just the product name
- the model, and the artifact ID or model path
- the engine options and SDK versions
- `OMP_NUM_THREADS` (4 for CA22 engines unless the shell sets it) and `VLLM_RBLN_SAMPLER`

Devices without a match are listed in `excluded_without_profile`. If none is left, the command stops and asks for a measurement. Measure again after you change one of these.

## Accuracy

For a compiled artifact pinned by ID, accuracy is the share of greedy tokens that equal those of the CPU model in its [validation on the board](conversion.md#4-validate-it-on-the-board). It covers the validation prompts only and counts only for the board that was validated. An artifact that matches its baseline has the accuracy of that baseline. Every other engine is `unmeasured`, so `--min-accuracy` excludes it.

`profile` also stores its result with a pinned artifact. `plan` and `serve` then use it without `--cost-profiles`.

## Simulate request routing

The router in `hetero_scheduler` assigns every request separately. `serve` uses it for the policies that predict; see the [request routing guide](request-routing.md). The simulator compares policies on measured profiles without using a device:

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

| Policy | Sends a request to |
| --- | --- |
| `round_robin` | Each engine in turn |
| `least_load` | The engine with the fewest requests |
| `earliest_finish` | The engine predicted to finish it first |
| `slo_energy` | The engine that needs the least extra energy while the new and the running requests meet their targets |
| `live_load` | The least occupied engine that meets the targets (simulator only) |

`simulate_serving` needs profiles with a known number of slots, so set `max_num_seqs` for the engine or use `--concurrency N` when you measure. Measure with `--concurrency` enabled for a useful prediction; otherwise the model assumes that a batch does not slow the engine down. A single request may carry its own targets in `Request.slo`.

To use the router in your own program, call `select` for a new request, `observe` at its first token and `complete` at its end. With `calibrate=True` the router corrects its predictions by the observed times.

## Limits

- The simulator uses the same engine model as the router. It shows how policies differ under that model, not how accurate the model is on your device.
- The model assumes that engines on one host do not slow each other down.
- Prefix-cache hits, sampling settings and P/D are not modeled. Measurements use random prompts and greedy decoding.
- The time of an unmeasured length is an estimate. Measure lengths close to your real requests.
