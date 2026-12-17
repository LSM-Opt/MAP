"""Token counts and times read from a response on its way to the client."""

import json
import unittest

from unified_vLLM import metering
from unified_vLLM.metering import ResponseMeter


def event(**message):
    return b"data: " + json.dumps(message).encode() + b"\n\n"


def choice(**fields):
    return event(choices=[{"index": 0, **fields}])


class ResponseMeterTests(unittest.TestCase):
    def read(self, *chunks, done=True):
        """Feeds one chunk per second, starting at second 11."""
        meter = ResponseMeter()
        for second, chunk in enumerate([*chunks, *([b"data: [DONE]\n\n"] if done else [])], 11):
            meter.feed(chunk, float(second))
        return meter

    def test_a_chat_stream_is_timed_from_its_first_text(self):
        meter = self.read(choice(delta={"role": "assistant", "content": ""}), choice(delta={"content": "a"}),
                          choice(delta={"content": "b"}), choice(delta={"reasoning": "c"}),
                          choice(delta={}, finish_reason="stop"), event(choices=[], usage={"prompt_tokens": 3, "completion_tokens": 5}))
        self.assertEqual(meter.report(10.0, 20.0), {"ttft_s": 2.0, "tpot_s": 2 / 4, "service_s": 10.0,
                                                    "prompt_tokens": 3, "output_tokens": 5})
        self.assertTrue(meter.done and not meter.error)

    def test_chunks_may_split_lines_anywhere(self):
        data = choice(text="안녕", token_ids=[1, 2]) + choice(text="x", token_ids=[3]) + b"data: [DONE]\r\n\r\n"
        meter = ResponseMeter()
        for index in range(len(data)):
            meter.feed(data[index:index + 1], float(index))
        self.assertEqual((meter.report(0.0, 1.0)["output_tokens"], meter.done), (3, True))

    def test_the_length_stays_unknown_when_the_engine_does_not_tell(self):
        self.assertIsNone(self.read(choice(text="several tokens")).report(0.0, 1.0)["output_tokens"])
        self.assertEqual(self.read(choice(text="a", logprobs={"tokens": ["a"]})).report(0.0, 1.0)["output_tokens"], 1)
        mixed = self.read(choice(text="a", token_ids=[1]), choice(text="b"))
        self.assertIsNone(mixed.report(0.0, 1.0)["output_tokens"])

    def test_several_sequences_have_no_single_token_pace(self):
        meter = self.read(choice(text="a", token_ids=[1]), choice(text="b", token_ids=[1]))
        self.assertEqual(meter.report(10.0, 20.0)["tpot_s"], 1.0)
        self.assertIsNone(meter.report(10.0, 20.0, sequences=2)["tpot_s"])

    def test_errors_and_unexpected_content_are_tolerated(self):
        meter = self.read(b": comment\n\n", b"data: {broken\n\n", b"data: 7\n\n", event(choices=7), event(choices=[3]),
                          event(error={"message": "device lost"}, usage={"completion_tokens": "x"}), done=False)
        self.assertEqual((meter.error, meter.done, meter.first), (True, False, None))

    def test_a_very_long_line_is_skipped(self):
        meter = ResponseMeter()
        for _ in range(3):
            meter.feed(b"data: " + b"x" * metering.MAX_LINE_BYTES, 1.0)
        self.assertEqual(len(meter._line), 0)
        meter.feed(b"\n" + choice(text="a", token_ids=[1]), 2.0)
        self.assertEqual((meter.first, meter.report(0.0, 3.0)["output_tokens"]), (2.0, None))

    def test_a_complete_answer_has_counts_but_no_first_token_time(self):
        meter = ResponseMeter()
        meter.reply(b'{"usage": {"prompt_tokens": 4, "completion_tokens": 6}}')
        self.assertEqual(meter.report(1.0, 3.0), {"ttft_s": None, "tpot_s": None, "service_s": 2.0,
                                                  "prompt_tokens": 4, "output_tokens": 6})
        for content in (b"not JSON", b"[]", b"\xff"):
            ResponseMeter().reply(content)


if __name__ == "__main__":
    unittest.main()
