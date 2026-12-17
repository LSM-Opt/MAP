"""Reads token counts and times from a response while it passes through the gateway."""

import json

# A longer line of a stream is skipped instead of buffered.
MAX_LINE_BYTES = 1024 * 1024
TEXT_FIELDS = ("content", "reasoning", "reasoning_content", "tool_calls", "function_call")


def _count(value):
    return value if type(value) is int and value >= 0 else None


class ResponseMeter:
    """Fed with the JSON reply (``reply``) or the bytes of an SSE stream (``feed``), which it never
    changes. The output length is the one the engine reports in ``usage``. A stream without usage is
    counted only if each chunk names its tokens; otherwise the length stays unknown.
    """

    def __init__(self):
        self.first = self.last = None
        self.prompt_tokens = self.output_tokens = None
        self.done = self.error = False
        self._counted = 0
        self._countable = True
        self._line = bytearray()
        self._skipping = False

    def reply(self, content):
        try:
            self._usage(json.loads(content))
        except ValueError:
            pass

    def feed(self, chunk, now):
        *lines, rest = chunk.split(b"\n")
        for line in lines:
            self._line += line
            if not self._skipping:
                self._event(bytes(self._line).strip(), now)
            self._line.clear()
            self._skipping = False
        if not self._skipping:
            self._line += rest
        if len(self._line) > MAX_LINE_BYTES:
            self._line.clear()
            self._skipping, self._countable = True, False

    def _event(self, line, now):
        if not line.startswith(b"data:"):
            return
        data = line[5:].strip()
        if data == b"[DONE]":
            self.done = True
            return
        try:
            message = json.loads(data)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        self._usage(message)
        if message.get("error"):
            self.error = True
        choices = message.get("choices")
        for choice in choices if isinstance(choices, list) else []:
            if isinstance(choice, dict):
                self._choice(choice, now)

    def _usage(self, message):
        usage = message.get("usage") if isinstance(message, dict) else None
        if isinstance(usage, dict):
            for name, key in (("prompt_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens")):
                if _count(usage.get(key)) is not None:
                    setattr(self, name, usage[key])

    def _choice(self, choice, now):
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        logprobs = choice.get("logprobs") if isinstance(choice.get("logprobs"), dict) else {}
        tokens = choice.get("token_ids") or logprobs.get("tokens") or logprobs.get("content")
        if not tokens and not choice.get("text") and not any(delta.get(field) for field in TEXT_FIELDS):
            return  # the role at the start of a chat or the finish reason at its end
        self.first = now if self.first is None else self.first
        self.last = now
        if isinstance(tokens, list):
            self._counted += len(tokens)
        else:
            self._countable = False

    def report(self, started, ended, sequences=1):
        """Seconds since ``started``, when the engine got the request, and token counts. None for what
        is not known: an answer in one piece has no first-token time.
        """
        tokens = self.output_tokens
        if tokens is None and self._countable and self._counted:
            tokens = self._counted
        tpot = None
        if sequences == 1 and tokens is not None and tokens > 1 and self.first is not None and self.last > self.first:
            tpot = (self.last - self.first) / (tokens - 1)
        return {"ttft_s": None if self.first is None else self.first - started, "tpot_s": tpot,
                "service_s": ended - started, "prompt_tokens": self.prompt_tokens, "output_tokens": tokens}
