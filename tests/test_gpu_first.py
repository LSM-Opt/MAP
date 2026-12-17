"""gpu_first: with cost profiles a request stays with the GPUs while its targets can be met there,
also if it has to wait; without profiles a free GPU slot is taken first.
"""

import asyncio
import time
import unittest
from unittest.mock import patch

from unified_vLLM import dispatch
from unified_vLLM.dispatch import Dispatcher, DispatchError
from unified_vLLM.policy import GpuFirstPolicy, engine_profiles, parse_slo_class

from gateway_fakes import Engine, measured, runtime_of


class GpuFirstTests(unittest.IsolatedAsyncioTestCase):
    """A GPU and two boards with two slots each. Every request runs for about a second."""

    def setUp(self):
        self.gpu, self.npu0, self.npu1 = Engine("GPU0", 2), Engine("NPU0", 2), Engine("NPU1", 2)
        runtime = runtime_of(self.gpu, self.npu0, self.npu1)
        profiles = engine_profiles(runtime.plan, {"GPU0": 2, "NPU0": 2, "NPU1": 2},
                                   [measured(engine, full=0.010, exclusive=False) for engine in runtime.engines])
        classes = dict(map(parse_slo_class, ("short=200:20", "patient=3000:20", "batch=-:-")))
        self.policy = GpuFirstPolicy(profiles, classes=classes)
        self.queue = Dispatcher(runtime, policy=self.policy)
        self.count = 0

    async def arrive(self, slo_class, **options):
        self.count += 1
        request = {"request_id": f"r{self.count}", "arrival": time.monotonic(), "input_tokens": 100, "max_tokens": 101,
                   "slo_class": slo_class}
        task = asyncio.ensure_future(self.queue.acquire(request=request, **options))
        for _ in range(3):
            await asyncio.sleep(0)
        return task

    async def fill(self, count, slo_class="short"):
        return [await asyncio.wait_for(await self.arrive(slo_class), 1) for _ in range(count)]

    @staticmethod
    def names(leases):
        return [lease.engine.spec.logical for lease in leases]

    async def test_requests_leave_the_gpu_when_their_first_token_would_be_late(self):
        leases = await self.fill(6)
        self.assertEqual(self.names(leases), ["GPU0", "GPU0", "NPU0", "NPU1", "NPU0", "NPU1"])
        self.assertEqual([leases[index].decision["reason"] for index in (0, 2)], ["gpu_within_targets", "gpu_would_be_late"])
        waited = next(item for item in leases[2].decision["candidates"] if item["engine"] == "GPU0")
        self.assertGreater(waited["ttft_s"], 0.2)
        seventh = await self.arrive("short")
        self.assertFalse(seventh.done())
        for lease in leases:
            self.queue.release(lease)
        self.assertEqual((await seventh).decision["reason"], "no_engine_within_targets")

    async def test_a_request_with_time_waits_for_the_gpu(self):
        held = await self.fill(2)
        patient = await self.arrive("patient")
        self.assertFalse(patient.done())
        self.assertEqual(self.queue.inflight, {"GPU0": 2, "NPU0": 0, "NPU1": 0})
        self.assertEqual(self.policy.router.outstanding("GPU0"), 3)  # later predictions include it
        self.assertEqual(self.names(await self.fill(1)), ["NPU0"])   # and it holds nobody back
        await asyncio.sleep(0.05)
        self.queue.release(held[0])
        lease = await patient
        self.assertEqual((self.names([lease]), lease.decision["reason"]), (["GPU0"], "gpu_within_targets"))
        self.assertGreater(lease.decision["predicted"]["ttft_s"], 0.5)
        # The prediction was made on arrival, so it is compared with the time since then.
        with patch.object(self.policy.router, "complete") as complete:
            self.queue.release(lease, completed=True, observed={"ttft_s": 0.03, "service_s": 1.0, "output_tokens": 101})
        self.assertGreaterEqual(complete.call_args.args[3]["ttft_s"], 0.03 + 0.05)

    async def test_a_request_without_a_first_token_target_does_not_wait_for_the_gpu(self):
        leases = await self.fill(3, "batch")
        self.assertEqual(self.names(leases), ["GPU0", "GPU0", "NPU0"])

    async def test_a_request_that_leaves_is_removed_from_the_prediction(self):
        await self.fill(2)

        async def gone():
            return True
        with patch.object(dispatch, "POLL_SECONDS", 0.01), self.assertRaises(DispatchError) as error:
            await (await self.arrive("patient", disconnected=gone))
        self.assertEqual(error.exception.code, "client_disconnected")
        self.assertEqual((self.policy.router.outstanding("GPU0"), self.queue.status()["queue_length"]), (2, 0))

    async def test_a_request_waiting_for_a_failed_gpu_moves_to_another_engine(self):
        await self.fill(2)
        with patch.object(dispatch, "POLL_SECONDS", 0.01):
            patient = await self.arrive("patient")
            self.gpu.available = False
            lease = await asyncio.wait_for(patient, 1)
            self.assertEqual(self.names([lease]), ["NPU0"])
            self.assertEqual(self.policy.router.outstanding("GPU0"), 2)
            self.npu0.available = self.npu1.available = False
            with self.assertRaises(DispatchError) as error:
                await (await self.arrive("patient"))
        self.assertEqual(error.exception.code, "not_ready")

    async def test_a_free_slot_is_enough_when_no_request_may_wait(self):
        self.queue.max_queue = 0
        await self.fill(2)
        with self.assertRaises(DispatchError) as error:
            await (await self.arrive("patient"))
        self.assertEqual(error.exception.code, "queue_full")
        self.assertEqual(self.policy.router.outstanding("GPU0"), 2)


class GpuFirstWithoutProfilesTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_free_gpu_slot_is_taken_first(self):
        queue = Dispatcher(runtime_of(*(Engine(name, 2) for name in ("NPU0", "GPU0", "NPU1"))), policy="gpu_first")
        leases = [await queue.acquire() for _ in range(6)]
        names = [lease.engine.spec.logical for lease in leases]
        self.assertEqual((names[:2], sorted(names[2:4]), sorted(names[4:])), (["GPU0"] * 2, ["NPU0", "NPU1"], ["NPU0", "NPU1"]))
        self.assertEqual([leases[index].decision["reason"] for index in (0, 2)], ["gpu_with_room", "gpus_full"])
        waiting = asyncio.ensure_future(queue.acquire())
        await asyncio.sleep(0)
        queue.release(leases[2])  # nothing is held for the GPU
        self.assertIs((await waiting).engine, leases[2].engine)


if __name__ == "__main__":
    unittest.main()
