"""Child process for Offline only. vLLM is imported and the model is loaded only here.

The runtime starts this file by its path with the engine Python (processes.script_path).
"""

import json
from multiprocessing.connection import Connection
import os
import sys
import time
import traceback


def receive(connection):
    return json.loads(connection.recv_bytes())


def send(connection, data):
    connection.send_bytes(json.dumps(data, ensure_ascii=False).encode("utf-8"))


def export_output(output, elapsed):
    metrics = getattr(output, "metrics", None)
    ttft = getattr(metrics, "first_token_latency", None)
    count = sum(len(item.token_ids) for item in output.outputs)
    return {
        "request_id": output.request_id,
        "prompt": output.prompt,
        "prompt_token_ids": list(output.prompt_token_ids or []),
        "outputs": [{"text": item.text, "token_ids": list(item.token_ids),
                     "finish_reason": item.finish_reason, "index": item.index}
                    for item in output.outputs],
        "metrics": {"elapsed_seconds": elapsed, "first_token_seconds": ttft,
                    "generated_tokens": count,
                    "tokens_per_second": count / elapsed if elapsed else None},
        "num_cached_tokens": getattr(output, "num_cached_tokens", 0) or 0,
        "kv_transfer_params": getattr(output, "kv_transfer_params", None),
    }


def main():
    # Python puts the directory of the started file first in sys.path. Remove it so that the module
    # names of this directory (config, errors, ...) cannot hide packages of the engine environment.
    here = os.path.dirname(os.path.realpath(__file__))
    sys.path[:] = [path for path in sys.path if os.path.realpath(path) != here]
    connection = Connection(int(sys.argv[1]))
    engine = None
    try:
        settings = receive(connection)
        # Keep the name so that a missing NPU runtime can be told apart from a model error.
        from vllm import LLM, SamplingParams
        started = time.perf_counter()
        engine = LLM(model=settings["model"], **settings["engine_args"])
        # Check at initialization that this is a text generation model.
        tokenizer = engine.get_tokenizer()
        send(connection, {"ok": True, "load_seconds": time.perf_counter() - started,
                          "chat_template": bool(getattr(tokenizer, "chat_template", None))})
        while True:
            request = receive(connection)
            if request["op"] == "close":
                break
            try:
                started = time.perf_counter()
                params = SamplingParams(**request["sampling"])
                outputs = engine.generate(request["prompt"], params, use_tqdm=False)
                elapsed = time.perf_counter() - started
                send(connection, {"ok": True, "output": export_output(outputs[0], elapsed)})
            except Exception as exc:
                traceback.print_exc()
                send(connection, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    except EOFError:
        pass
    except Exception as exc:
        traceback.print_exc()
        try:
            send(connection, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        except (OSError, EOFError):
            pass
    finally:
        if engine is not None:
            core = getattr(getattr(engine, "llm_engine", None), "engine_core", None)
            if core is not None and hasattr(core, "shutdown"):
                core.shutdown()
        connection.close()


if __name__ == "__main__":
    main()
