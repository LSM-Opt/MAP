"""Passes the KV location information of Prefill to Decode. The KV data itself is moved by NIXL."""

from copy import deepcopy

from hetero_runtime.errors import InferenceError, UnsupportedConfigurationError


def producer_transfer():
    return {"do_remote_decode": True, "do_remote_prefill": False}


def validate_transfer(metadata):
    if not isinstance(metadata, dict) or not metadata.get("do_remote_prefill") or not metadata.get("remote_engine_id"):
        raise InferenceError("Prefill 응답에 NIXL KV 전송 정보가 없습니다.", stage="kv_transfer")
    blocks = metadata.get("remote_block_ids")
    valid_blocks = isinstance(blocks, list) and bool(blocks)
    if valid_blocks:
        valid_blocks = all(isinstance(group, list) and all(type(block) is int and block >= 0 for block in group)
                           for group in blocks)
    if not valid_blocks or not any(blocks):
        raise InferenceError("전송할 KV block이 없습니다. 충분한 길이의 입력과 NIXL 로그를 확인하세요.", stage="kv_transfer")
    return metadata


def prefill_body(original):
    """The one token generated on P is discarded. D uses the original input and the original
    generation options.
    """
    if original.get("n", 1) != 1 or original.get("best_of", 1) not in (None, 1):
        raise UnsupportedConfigurationError("PD는 n=1만 지원합니다.", stage="request")
    if original.get("prompt_logprobs") is not None or original.get("echo") or original.get("kv_transfer_params"):
        raise UnsupportedConfigurationError("PD에서 prompt_logprobs/echo/직접 KV 설정은 지원하지 않습니다.", stage="request")
    if isinstance(original.get("prompt"), list):
        raise UnsupportedConfigurationError("Online PD는 단일 텍스트 prompt만 지원합니다.", stage="request")
    for message in original.get("messages", []):
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise UnsupportedConfigurationError("PD 대화는 텍스트 content만 지원합니다.", stage="request")
    body = deepcopy(original)
    body["stream"] = False
    body.pop("stream_options", None)
    body["max_tokens"] = 1
    if "max_completion_tokens" in body:
        body["max_completion_tokens"] = 1
    body.pop("min_tokens", None)
    body.pop("min_completion_tokens", None)
    body["ignore_eos"] = True
    body["kv_transfer_params"] = producer_transfer()
    return body
