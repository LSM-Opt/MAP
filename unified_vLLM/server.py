"""Public HTTP API. Model inference and chat template handling are left to the upstream vLLM server.
"""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import re
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import httpx
import anyio

from hetero_runtime.errors import UnifiedVLLMError
from hetero_runtime.online import engine_device_info
from .pd import prefill_body, validate_transfer
from .progress import RequestProgress

logger = logging.getLogger(__name__)


def api_error(message, status=400, code="invalid_request_error"):
    return JSONResponse({"error": {"message": message, "type": code, "code": code}}, status_code=status)


def device_headers(engines, profile):
    # The header is encoded as ASCII JSON so that non-ASCII product names are passed safely.
    # The JSON/SSE body is kept as is, and the engine actually selected is reported even under
    # concurrent requests.
    return {"x-unified-vllm-devices": json.dumps(
        [engine_device_info(engine.spec, profile) for engine in engines],
        ensure_ascii=True, separators=(",", ":"),
    )}


def create_app(runtime, request_timeout=600):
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
    progress = RequestProgress(active_ttl=request_timeout * 2 + 60)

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
        snapshot = runtime.status()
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
        if path.endswith("/chat/completions"):
            if any(getattr(engine, "chat_template", None) is False for engine in runtime.engines):
                return api_error("프로파일 모델에 chat template이 없습니다. 대화용 모델을 선택하세요.")
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                return api_error("messages는 비어 있지 않은 목록이어야 합니다.")
        elif not isinstance(body.get("prompt"), (str, list)):
            return api_error("prompt가 필요합니다.")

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
        prefill = None
        try:
            # This selection runs without await, so the order is decided on a single event loop.
            selected = runtime.select()
            if runtime.plan.profile.pd_disaggregation:
                prefill = runtime.select([item for item in runtime.engines if item.spec.role == "prefill"])
                pre = await client.post(prefill.url + path, headers=prefill.headers, json=prefill_body(body))
                if pre.status_code >= 400:
                    progress.finish(request_id)
                    return Response(pre.content, status_code=pre.status_code, media_type="application/json",
                                    headers=device_headers([prefill], runtime.plan.profile))
                progress.add(request_id, "prefill_done",
                             device=engine_device_info(prefill.spec, runtime.plan.profile))
                transfer = validate_transfer(pre.json().get("kv_transfer_params"))
                body = {**body, "kv_transfer_params": transfer}
                runtime.completed[prefill.spec.logical] += 1
                logger.info("pd transfer prefill=%s decode=%s remote_engine=%s blocks=%s",
                            prefill.spec.logical, selected.spec.logical, transfer["remote_engine_id"],
                            sum(len(group) for group in transfer["remote_block_ids"]))

            outgoing = client.build_request("POST", selected.url + path, headers=selected.headers, json=body)
            if prefill is not None:
                # NIXL fetches the KV inside the Decode engine. Here only the entry into the
                # transfer stage is reported.
                progress.add(request_id, "kv_transfer_requested", connector="NIXL")
            upstream = await client.send(outgoing, stream=True)
        except UnifiedVLLMError as exc:
            progress.finish(request_id)
            return api_error(str(exc), 400, exc.code)
        except (httpx.HTTPError, ValueError) as exc:
            progress.finish(request_id)
            return api_error(str(exc), 502, "backend_error")

        participants = [prefill, selected] if prefill is not None else [selected]
        response_headers = device_headers(participants, runtime.plan.profile)
        content_type = upstream.headers.get("content-type", "application/json")
        if not body.get("stream") or upstream.status_code >= 400:
            try:
                content = await upstream.aread()
            except httpx.HTTPError as exc:
                return api_error(str(exc), 502, "backend_error")
            finally:
                progress.finish(request_id)
                await upstream.aclose()
            if upstream.status_code < 400:
                runtime.completed[selected.spec.logical] += 1
                logger.info("online completed device=%s elapsed_seconds=%.3f",
                            selected.spec.logical, time.perf_counter() - started)
            return Response(content, status_code=upstream.status_code,
                            headers={**response_headers, "content-type": content_type})

        async def stream():
            completed = False
            try:
                async for chunk in upstream.aiter_bytes():
                    yield chunk
                completed = True
            except httpx.HTTPError as exc:
                # Once the SSE headers are sent, the HTTP status cannot be changed.
                payload = {"error": {"message": str(exc), "type": "backend_error"}}
                yield ("data: " + json.dumps(payload) + "\n\n").encode()
            finally:
                progress.finish(request_id)
                # Close the upstream on client cancellation too, so that vLLM cancels the request in
                # progress.
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()
                if completed:
                    runtime.completed[selected.spec.logical] += 1
                logger.info("online stream device=%s completed=%s elapsed_seconds=%.3f",
                            selected.spec.logical, completed, time.perf_counter() - started)

        return StreamingResponse(stream(), status_code=upstream.status_code,
                                 headers={**response_headers, "content-type": content_type, "cache-control": "no-cache",
                                          "x-accel-buffering": "no"})

    return app
