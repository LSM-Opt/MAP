<p align="right">
  <a href="request-routing.md"><img alt="English" src="https://img.shields.io/badge/English-1f6feb?style=for-the-badge"></a>
  <a href="request-routing.ko.md"><img alt="한국어" src="https://img.shields.io/badge/%ED%95%9C%EA%B5%AD%EC%96%B4-8c959f?style=for-the-badge"></a>
</p>

# Request routing guide

When `serve` runs several engines, the gateway chooses one for every request. This guide explains how to set that choice and how to check it.

- [1. Choose a policy](#1-choose-a-policy)
- [2. Route by predicted time and energy](#2-route-by-predicted-time-and-energy)
- [3. Set up the queue](#3-set-up-the-queue)
- [4. Check the decisions](#4-check-the-decisions)
- [When an engine fails](#when-an-engine-fails)
- [Limits](#limits)

## 1. Choose a policy

```bash
unified_vllm serve --model Qwen/Qwen3-0.6B --policy least_load
```

| `--policy` | Sends a request to | Cost profiles |
| --- | --- | --- |
| `round_robin` (default) | Each engine in turn | Not used |
| `least_load` | The engine with the fewest sequences in progress | Not used |
| `fastest_first` | The engines with the shortest time per output token, measured while serving; slower ones when those are full | Not used |
| `gpu_first` | A GPU; other engines when the GPUs are full. With profiles and targets, see [below](#2-route-by-predicted-time-and-energy) | Optional |
| `earliest_finish` | The engine predicted to finish the request first | Required |
| `slo_energy` | The engine that needs the least extra energy while the new and the running requests meet their targets | Required |

Every policy chooses only among engines that are ready and have room. `--objective` is a different setting: it chooses the devices once, at startup. Leave it at `all` to route between several devices.

## 2. Route by predicted time and energy

[Measure the devices](cost-and-scheduling.md#1-measure-the-devices) with the configuration you will serve with, then pass the result:

```bash
unified_vllm profile --model Qwen/Qwen3-0.6B --output ./profiles

unified_vllm serve --model Qwen/Qwen3-0.6B --policy slo_energy --cost-profiles ./profiles \
  --slo-ttft-ms 1000 --slo-tpot-ms 50 --slo-class chat=300:30 --slo-class batch=-:-
```

Every engine needs a profile measured on its own board [with the same settings](cost-and-scheduling.md#when-a-measurement-is-used); otherwise `serve` stops before loading a model. Profiles stored with a pinned artifact are found without `--cost-profiles`.

**Targets.** `--slo-ttft-ms` limits the time to the first token, including the wait in the gateway, and `--slo-tpot-ms` the time per following token. `--slo-class NAME=TTFT_MS:TPOT_MS` defines other targets, with `-` for no limit. A request selects them with a header:

```bash
curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -H 'x-unified-vllm-slo-class: chat' \
  -d '{"model":"Qwen/Qwen3-0.6B","prompt":"Hello","max_tokens":32}'
```

Targets guide the choice. A request is still served if no engine is predicted to meet them.

**Output length.** The real output length is not known in advance, so predictions use `max_tokens`. For a request without it they assume `--default-max-tokens` (default `256`). Set a realistic `max_tokens` for better choices.

**Input length.** Prompts given as token IDs are counted directly. For text the gateway asks an engine to tokenize the prompt, which adds one short call per prompt.

**`gpu_first` with profiles.** The engine is chosen when the request arrives. The request waits for a GPU slot if its first token is still predicted in time there, and goes to another engine only if the GPUs would be late. Without a first-token target it does not wait for a full GPU while another engine has a free slot.

**Calibration.** `--calibrate` corrects later predictions of an engine by the times of its finished requests. Use it if the observed times differ from the predicted ones.

## 3. Set up the queue

Each engine has slots: the number of sequences it runs at once. A request that finds no free slot waits in the gateway and goes to the first engine that has room for it. Requests are served in arrival order, but one that needs a full engine does not hold back one that can use another engine.

| Engine | Slots |
| --- | --- |
| CA22 | The batch size the model was compiled for, or a smaller `max_num_seqs` |
| Others | `max_num_seqs` in the `engine_args` of the vendor. If it is not set, the gateway assumes 256, so set it for useful routing |

A request with `n` greater than 1 or several prompts takes one slot for each sequence.

| Option | Meaning |
| --- | --- |
| `--max-queue N` | Requests that may wait (default `1024`). Further ones get `503 queue_full`. |
| `--freeze-depth N` | Requests an engine may get beyond its slots (default `0`). `-1` sends every request on arrival, so that it waits inside the engine. |
| `--request-timeout SECONDS` | Also limits the wait. After it the request gets `503 queue_timeout`. |

A request that no engine can take, because it is too long or starts too many sequences, gets `400 no_capable_engine`. The length is checked only by the policies that use profiles; otherwise the engine reports it.

If a client disconnects, its request leaves the queue, or its generation is cancelled and the slot becomes free.

## 4. Check the decisions

Completion responses carry these headers:

| Header | Content |
| --- | --- |
| `x-unified-vllm-route` | Policy, engine and reason; with profiles also the class and the predicted times and energy |
| `x-unified-vllm-queue-seconds` | Time spent waiting in the gateway |
| `x-unified-vllm-input-tokens` | Input length and how it was found: `token_ids`, `tokenize`, or `characters` for an estimate (policies with profiles only) |
| `x-request-id` | ID in the records below and in the engine log. Send your own `X-Request-Id` of up to 64 letters, digits, `.`, `_` or `-` to choose it |

`GET /scheduler/decisions` returns the last 200 finished requests with the reason for the choice, the predictions and the measured times and token counts. `--decision-log FILE` appends the same records to a JSONL file. Neither contains prompts or answers.

`GET /status` shows the queue under `dispatch`. Under `config` it lists, for each engine, the requested options next to the ones in effect. A CA22 engine always runs the compiled shape, so a smaller `max_num_seqs` appears there as a difference; the gateway still keeps to the smaller number.

The output length of a stream is known only if the engine reports it. Add `"stream_options": {"include_usage": true}` to the request; `fastest_first` learns from such streams and from ordinary responses.

## When an engine fails

Independent engines keep serving when one of them fails, and waiting requests go to the others. An engine counts as failed when its process ends or when a `/health` or `/status` request finds that it does not answer, so poll one of them. A request that was running on the failed engine ends with an error and is not repeated.

## Limits

- The policies work in the HTTP server. `LLM.generate()` and P/D profiles keep their own order.
- Predictions describe the conditions of the measurement. Prefix-cache hits, sampling settings and other work on the host are not included.
- A request that starts several sequences is predicted as a single one.
- Queue, pace and calibration are kept in memory and start empty.
