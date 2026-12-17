"""Public HTTP API. Model inference and chat template handling are left to the upstream vLLM server.

Requests pass through the gateway queue (dispatch.Dispatcher), which binds each one to an engine
when that engine has room.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import re
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx
import anyio

from hetero_runtime.errors import UnifiedVLLMError
from hetero_runtime.online import engine_device_info
from .dispatch import Dispatcher, DispatchError
from .metering import ResponseMeter
from .pd import prefill_body, validate_transfer
from .progress import RequestProgress

logger = logging.getLogger(__name__)

# How often the gateway looks whether the client of an unanswered request is still there.
DISCONNECT_POLL_SECONDS = 0.5


class ClientDisconnected(Exception):
    pass


class GatewayStream(StreamingResponse):
    """A stream that always calls ``finalize(sent)``, even if sending fails before it starts."""

    def __init__(self, content, *, finalize, **kwargs):
        super().__init__(content, **kwargs)
        self.finalize = finalize

    async def __call__(self, scope, receive, send):
        sent = False
        try:
            await super().__call__(scope, receive, send)
            sent = True
        finally:
            await self.finalize(sent)


def api_error(message, status=400, code="invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": code, "code": code}}, status_code=status)


def ascii_header(value):
    # Headers are encoded as ASCII JSON so that non-ASCII product names are passed safely.
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"))


def device_headers(engines, profile):
    # The JSON/SSE body is kept as is, and the engine actually selected is reported even under
    # concurrent requests.
    return {"x-unified-vllm-devices": ascii_header([engine_device_info(engine.spec, profile) for engine in engines])}


def is_chat(path):
    return path.endswith("/chat/completions")


def sequence_count(body, path):
    """Sequences one HTTP request starts in the engine: ``n`` for each of its prompts."""
    n, prompt = body.get("n"), body.get("prompt")
    several = (not is_chat(path) and isinstance(prompt, list) and prompt
               and all(isinstance(item, (str, list)) for item in prompt))
    return (n if type(n) is int and n > 0 else 1) * (len(prompt) if several else 1)


async def count_input_tokens(client, runtime, body, path):
    """Length of the longest prompt and how it was found: token IDs are counted, text is counted by
    ``/tokenize`` of a ready engine. If that fails the length is estimated as characters / 4.
    """
    prompts = [None] if is_chat(path) else body["prompt"]
    if not isinstance(prompts, list) or all(type(item) is int for item in prompts):
        prompts = [prompts]
    if all(isinstance(prompt, list) for prompt in prompts):
        return max(1, *map(len, prompts)), "token_ids"
    engine = next((item for item in runtime.engines if item.ready()), None)
    counts = []
    try:
        for prompt in prompts if engine is not None else []:
            text = {"messages": body["messages"], "add_generation_prompt": True} if is_chat(path) else {"prompt": prompt}
            response = await client.post(engine.url + "/tokenize", headers=engine.headers, timeout=5,
                                         json={"model": runtime.plan.model, **text})
            response.raise_for_status()
            counts.append(int(response.json()["count"]))
        if counts:
            return max(counts), "tokenize"
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        logger.warning("counting the input tokens failed; using an estimate", exc_info=True)
    texts = ([str(message.get("content")) if isinstance(message, dict) else "" for message in body["messages"]]
             if is_chat(path) else prompts)
    return max(1, (sum(map(len, texts)) if is_chat(path) else max(map(len, texts))) // 4), "characters"


async def send_unless_disconnected(request, client, outgoing):
    """Sends a request that the engine answers only when generation ends. If the client goes away
    in the meantime the call is cancelled, so the engine stops and its slot becomes free.
    """
    task = asyncio.ensure_future(client.send(outgoing, stream=True))
    try:
        while not (await asyncio.wait([task], timeout=DISCONNECT_POLL_SECONDS))[0]:
            if await request.is_disconnected():
                raise ClientDisconnected
        return task.result()
    except BaseException:
        task.cancel()
        # The response may have arrived just now. Nobody else would close it.
        with anyio.CancelScope(shield=True):
            answer, = await asyncio.gather(task, return_exceptions=True)
            if isinstance(answer, httpx.Response):
                await answer.aclose()
        raise


def create_app(runtime, request_timeout=600, dispatcher=None):
    """Without ``dispatcher`` a queue with the default settings is used."""
    dispatcher = dispatcher or Dispatcher(runtime)

    @asynccontextmanager
    async def lifespan(app):
        # Do not block the event loop during model loading. uvicorn accepts requests only after
        # startup finishes.
        await asyncio.to_thread(runtime.start)
        try:
            async with httpx.AsyncClient(timeout=request_timeout, trust_env=False) as client:
                app.state.client = client
                yield
        finally:
            await asyncio.to_thread(runtime.close)

    app = FastAPI(title="unified_vLLM prototype", lifespan=lifespan)
    app.state.dispatcher = dispatcher
    progress = RequestProgress(active_ttl=request_timeout * 2 + 60)

    active = set()

    def tracking_id(request):
        """The ID of a request in the records and in the log of its engine: the X-Request-Id of the
        caller if it is usable, made unique among the requests in progress.
        """
        given = request.headers.get("x-request-id", "")
        if re.fullmatch(r"[A-Za-z0-9._-]{1,64}", given) is None:
            return uuid.uuid4().hex
        return given if given not in active else f"{given}-{uuid.uuid4().hex[:8]}"

    @app.get("/scheduler/decisions")
    async def decisions():
        """The latest finished requests: the engine, why it was chosen and what was measured."""
        return JSONResponse({"policy": dispatcher.policy, "decisions": list(dispatcher.recent)},
                            headers={"cache-control": "no-store"})

    @app.get("/requests/{request_id}/progress")
    async def request_progress(request_id: str):
        snapshot = progress.get(request_id)
        if snapshot is None:
            return api_error("진행 기록이 없거나 만료되었습니다.", 404, "progress_not_found")
        return JSONResponse(snapshot, headers={"cache-control": "no-store"})

    @app.get("/health")
    @app.get("/status")
    async def status():
        if not runtime.closed:
            for engine in runtime.engines:
                await engine.check_health(app.state.client)
            dispatcher.wake()  # an engine that recovered can serve the requests already waiting
        snapshot = {**runtime.status(), "dispatch": dispatcher.status()}
        # With a failed device among independent engines the gateway still serves: "ready" is then
        # false and "unavailable" names the engine.
        return JSONResponse(snapshot, status_code=200 if snapshot["serving"] else 503)

    @app.get("/v1/models")
    async def models():
        if not runtime.serving():
            return api_error("모델이 준비되지 않았습니다.", 503, "not_ready")
        return {"object": "list", "data": [
            {"id": runtime.plan.model, "object": "model", "created": 0, "owned_by": "unified_vLLM"}
        ]}

    @app.get("/metrics/{logical}")
    async def metrics(logical: str):
        engine = next((item for item in runtime.engines if item.spec.logical == logical), None)
        if engine is None:
            return api_error("존재하지 않는 논리 장치입니다.", 404)
        if not engine.ready():
            return api_error("엔진이 준비되지 않았습니다.", 503, "not_ready")
        try:
            result = await app.state.client.get(engine.url + "/metrics", headers=engine.headers)
            return Response(result.content, status_code=result.status_code,
                            headers={"content-type": result.headers.get("content-type", "text/plain")})
        except httpx.HTTPError as exc:
            return api_error(str(exc), 502, "backend_error")

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def completion(request: Request):
        arrival = time.monotonic()
        if not runtime.serving():
            return api_error("요청을 처리할 준비된 엔진이 없습니다.", 503, "not_ready")
        try:
            body = await request.json()
        except ValueError:
            return api_error("유효한 JSON이 필요합니다.")
        if not isinstance(body, dict):
            return api_error("JSON 객체가 필요합니다.")
        if body.get("model") != runtime.plan.model:
            return api_error(f"사용 가능한 모델: {runtime.plan.model}", 404, "model_not_found")
        if type(body.get("stream", False)) is not bool:
            return api_error("stream은 true/false여야 합니다.")
        path = request.url.path
        if is_chat(path):
            if any(getattr(engine, "chat_template", None) is False for engine in runtime.engines):
                return api_error("프로파일 모델에 chat template이 없습니다. 대화용 모델을 선택하세요.")
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                return api_error("messages는 비어 있지 않은 목록이어야 합니다.")
        elif not isinstance(body.get("prompt"), (str, list)):
            return api_error("prompt가 필요합니다.")

        max_tokens = body.get("max_completion_tokens") if is_chat(path) else None
        max_tokens = body.get("max_tokens") if max_tokens is None else max_tokens
        slo_class = request.headers.get("x-unified-vllm-slo-class")
        if dispatcher.predictor is not None:
            if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
                return api_error("max_tokens는 1 이상의 정수여야 합니다.")
            if slo_class is not None and slo_class not in dispatcher.predictor.classes:
                return api_error(f"알 수 없는 요청 등급입니다. 사용 가능: {sorted(dispatcher.predictor.classes)}",
                                 400, "unknown_slo_class")

        request_id = None
        if runtime.plan.profile.pd_disaggregation:
            request_id = request.headers.get("x-unified-vllm-request-id")
            if request_id is not None:
                if re.fullmatch(r"[0-9a-f]{32}", request_id) is None:
                    return api_error("진행 조회 요청 ID는 UUID의 32자리 소문자 hex여야 합니다.")
                try:
                    progress.start(request_id)
                except ValueError as exc:
                    return api_error(str(exc), 409, "request_id_conflict")
                except OverflowError as exc:
                    return api_error(str(exc), 503, "progress_capacity_exceeded")

        started = time.perf_counter()
        client = app.state.client
        weight = sequence_count(body, path)
        queued = 0.0
        prefill = transfer = None
        track_id = tracking_id(request)
        active.add(track_id)
        route = {"request_id": track_id, "arrival": arrival, "max_tokens": max_tokens, "slo_class": slo_class}

        async def acquire(candidates):
            nonlocal queued
            lease = await dispatcher.acquire(candidates, request_timeout, request=route, weight=weight,
                                             disconnected=request.is_disconnected)
            queued += lease.queue_s
            return lease

        def response_headers(*engines):
            return {**device_headers(engines, runtime.plan.profile), "x-unified-vllm-queue-seconds": f"{queued:.6f}",
                    "x-request-id": track_id}

        # The prefill slot is taken, used and returned before a decode slot is asked for.
        lease = None
        try:
            if dispatcher.predictor is not None:
                route["input_tokens"], route["token_source"] = await count_input_tokens(client, runtime, body, path)
            if runtime.plan.profile.pd_disaggregation:
                prefill_request = prefill_body(body)
                held = await acquire([item for item in runtime.engines if item.spec.role == "prefill"])
                prefill = held.engine
                status = "cancelled"
                try:
                    pre = await client.post(prefill.url + path, headers={**prefill.headers, "x-request-id": track_id},
                                            json=prefill_request)
                    status = pre.status_code
                except httpx.HTTPError:
                    status = "backend_error"
                    raise
                finally:
                    dispatcher.release(held, completed=status == 200, status=status)
                if pre.status_code >= 400:
                    return Response(pre.content, status_code=pre.status_code, media_type="application/json",
                                    headers=response_headers(prefill))
                progress.add(request_id, "prefill_done",
                             device=engine_device_info(prefill.spec, runtime.plan.profile))
                transfer = validate_transfer(pre.json().get("kv_transfer_params"))
                body = {**body, "kv_transfer_params": transfer}
                runtime.completed[prefill.spec.logical] += 1
            lease = await acquire([item for item in runtime.engines if item.spec.role != "prefill"])
        except DispatchError as exc:
            return api_error(str(exc), exc.status, exc.code)
        except UnifiedVLLMError as exc:
            return api_error(str(exc), 400, exc.code)
        except (httpx.HTTPError, ValueError) as exc:
            return api_error(str(exc), 502, "backend_error")
        finally:
            if lease is None:
                active.discard(track_id)
                progress.finish(request_id)
        selected = lease.engine

        def finish(status, completed=False, observed=None):
            """Every path below ends here exactly once and returns the slot."""
            active.discard(track_id)
            progress.finish(request_id)
            dispatcher.release(lease, completed=completed, status=status, observed=observed)

        try:
            if prefill is not None:
                logger.info("pd transfer prefill=%s decode=%s remote_engine=%s blocks=%s",
                            prefill.spec.logical, selected.spec.logical, transfer["remote_engine_id"],
                            sum(len(group) for group in transfer["remote_block_ids"]))
            outgoing = client.build_request("POST", selected.url + path, json=body,
                                            headers={**selected.headers, "x-request-id": track_id})
            if prefill is not None:
                # NIXL fetches the KV inside the Decode engine. Here only the entry into the
                # transfer stage is reported.
                progress.add(request_id, "kv_transfer_requested", connector="NIXL")
            # A stream answers at once and ends with its connection.
            upstream = (await client.send(outgoing, stream=True) if body.get("stream")
                        else await send_unless_disconnected(request, client, outgoing))
        except ClientDisconnected:
            finish("client_disconnected")
            logger.info("online request cancelled device=%s (client disconnected)", selected.spec.logical)
            return Response(status_code=499)
        except (httpx.HTTPError, ValueError) as exc:
            finish("backend_error")
            return api_error(str(exc), 502, "backend_error")
        except BaseException:
            finish("cancelled")
            raise

        meter = ResponseMeter()

        async def close(completed, status):
            """Closes the upstream response, so that vLLM cancels a request still in progress, and
            then returns the slot.
            """
            try:
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
            except Exception:
                logger.warning("closing the response of %s failed", selected.spec.logical, exc_info=True)
            finally:
                measured = meter.report(lease.dispatched_at, time.monotonic(), weight)
                finish(status, completed, measured)
                if completed:
                    runtime.completed[selected.spec.logical] += 1
                logger.info("online request device=%s completed=%s queue_seconds=%.3f elapsed_seconds=%.3f "
                            "ttft_s=%s tpot_s=%s prompt_tokens=%s output_tokens=%s", selected.spec.logical, completed,
                            queued, time.perf_counter() - started,
                            *(None if measured[key] is None else round(measured[key], 4) for key in ("ttft_s", "tpot_s")),
                            measured["prompt_tokens"], measured["output_tokens"])

        headers = {**response_headers(*([prefill] if prefill is not None else []), selected),
                   "content-type": upstream.headers.get("content-type", "application/json"),
                   "x-unified-vllm-route": ascii_header({
                       "policy": dispatcher.policy,
                       **{key: lease.decision[key] for key in ("engine", "reason", "slo_class", "predicted")
                          if key in lease.decision}})}
        if "token_source" in route:
            headers["x-unified-vllm-input-tokens"] = f"{route['input_tokens']}:{route['token_source']}"
        if not body.get("stream") or upstream.status_code >= 400:
            completed, status = False, "cancelled"
            try:
                content = await upstream.aread()
                completed, status = upstream.status_code < 400, upstream.status_code
                meter.reply(content)
            except httpx.HTTPError as exc:
                status = "backend_error"
                return api_error(str(exc), 502, "backend_error")
            finally:
                await close(completed, status)
            return Response(content, status_code=upstream.status_code, headers=headers)

        exhausted = failed = False

        async def stream():
            nonlocal exhausted, failed
            try:
                async for chunk in upstream.aiter_bytes():
                    meter.feed(chunk, time.monotonic())
                    if meter.first is not None:
                        dispatcher.first_token(lease)
                    yield chunk
                exhausted = True
            except httpx.HTTPError as exc:
                failed = True
                # Once the SSE headers are sent, the HTTP status cannot be changed.
                payload = {"error": {"message": str(exc), "type": "backend_error"}}
                yield ("data: " + json.dumps(payload) + "\n\n").encode()

        async def finalize(sent):
            # An engine that fails after the headers says so in the stream and still ends it normally.
            completed = sent and exhausted and meter.done and not meter.error
            broken = failed or meter.error or (exhausted and not meter.done)
            await close(completed, upstream.status_code if completed else "backend_error" if broken else "cancelled")

        return GatewayStream(stream(), finalize=finalize, status_code=upstream.status_code,
                             headers={**headers, "cache-control": "no-cache", "x-accel-buffering": "no"})

    return app
