"""fastest_first: free slots of the engines measured to be faster are given first."""

import unittest

from unified_vLLM.dispatch import PACE_MIN_SAMPLES, PACE_WINDOW, Dispatcher

from gateway_fakes import Engine, runtime_of


class FastestFirstTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.gpu, self.npu0, self.npu1 = Engine("GPU0", 2), Engine("NPU0", 2), Engine("NPU1", 2)
        self.queue = Dispatcher(runtime_of(self.gpu, self.npu0, self.npu1), policy="fastest_first")

    def finish(self, lease, pace, *, completed=True, tokens=10):
        self.queue.release(lease, completed=completed, observed={"service_s": pace * 10, "output_tokens": tokens})

    async def measure(self, engine, pace, count=PACE_MIN_SAMPLES):
        for _ in range(count):
            self.finish(await self.queue.acquire([engine]), pace)

    async def take(self, count):
        return [await self.queue.acquire() for _ in range(count)]

    def names(self, leases):
        return [lease.engine.spec.logical for lease in leases]

    async def test_engines_take_turns_until_each_is_measured(self):
        leases = await self.take(3)
        self.assertEqual(self.names(leases), ["GPU0", "NPU0", "NPU1"])
        self.assertEqual(leases[0].decision["reason"], "similar_pace")
        for lease in leases:
            self.queue.release(lease)
        await self.measure(self.gpu, 0.001)
        self.assertEqual(sorted(self.names(await self.take(3))), ["GPU0", "NPU0", "NPU1"])

    async def test_the_fast_engine_is_filled_first_and_the_others_share_the_rest(self):
        for engine, pace in ((self.gpu, 0.001), (self.npu0, 0.010), (self.npu1, 0.011)):
            await self.measure(engine, pace)
        leases = await self.take(6)
        self.assertEqual(self.names(leases[:2]), ["GPU0", "GPU0"])
        self.assertEqual(sorted(self.names(leases[2:4])), ["NPU0", "NPU1"])
        first = leases[0].decision
        self.assertEqual((first["reason"], first["candidates"]), ("fastest_with_room", ["GPU0"]))
        self.assertAlmostEqual(first["s_per_token"]["NPU0"], 0.010)
        self.finish(leases[1], 0.001)
        self.assertEqual(self.names(await self.take(1)), ["GPU0"])
        self.assertAlmostEqual(self.queue.status()["engines"]["GPU0"]["s_per_token"], 0.001)

    async def test_an_engine_that_became_as_slow_as_the_others_loses_its_lead(self):
        for engine, pace in ((self.npu0, 0.010), (self.npu1, 0.010), (self.gpu, 0.001)):
            await self.measure(engine, pace)
        await self.measure(self.gpu, 0.012, count=PACE_WINDOW)
        self.assertEqual(sorted(self.names(await self.take(3))), ["GPU0", "NPU0", "NPU1"])

    async def test_one_slow_request_does_not_change_the_order(self):
        for engine, pace in ((self.npu0, 0.010), (self.npu1, 0.010), (self.gpu, 5.0)):
            await self.measure(engine, pace, count=1 if engine is self.gpu else PACE_MIN_SAMPLES)
        await self.measure(self.gpu, 0.001, count=PACE_MIN_SAMPLES - 1)
        self.assertEqual(self.names(await self.take(2)), ["GPU0", "GPU0"])

    async def test_only_complete_requests_of_one_sequence_and_known_length_are_samples(self):
        self.finish(await self.queue.acquire([self.gpu]), 1.0, completed=False)
        self.finish(await self.queue.acquire([self.gpu], weight=2), 1.0)
        for tokens in (None, 0):
            self.finish(await self.queue.acquire([self.gpu]), 1.0, tokens=tokens)
        self.queue.release(await self.queue.acquire([self.gpu]), completed=True)
        self.assertEqual(len(self.queue._paces["GPU0"]), 0)


if __name__ == "__main__":
    unittest.main()
