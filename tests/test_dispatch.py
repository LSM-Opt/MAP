"""The gateway queue: order, capacity and the paths that must give a slot back. Only the event loop
is used; no server or accelerator is started.
"""

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from hetero_runtime.errors import InferenceError
from unified_vLLM import dispatch
from unified_vLLM.dispatch import DEFAULT_SLOTS, Dispatcher, DispatchError

from gateway_fakes import Engine, runtime_of


async def waiting(coroutine):
    """The task of a request that has reached the queue."""
    task = asyncio.ensure_future(coroutine)
    for _ in range(3):
        await asyncio.sleep(0)
    return task


def name(lease):
    return lease.engine.spec.logical


class DispatcherTests(unittest.IsolatedAsyncioTestCase):
    def queue(self, *engines, **options):
        return Dispatcher(runtime_of(*engines), **options)

    async def rejected(self, coroutine, code, status=503):
        with self.assertRaises(DispatchError) as error:
            await coroutine
        self.assertEqual((error.exception.code, error.exception.status), (code, status))

    async def test_slots_follow_the_request_and_the_limit_of_the_engine(self):
        queue = self.queue(Engine("GPU0", None), Engine("GPU1", 4, effective={"max_num_seqs": 2}),
                           Engine("NPU0", 1, effective={"max_num_seqs": 4}))
        self.assertEqual(queue.slots, {"GPU0": DEFAULT_SLOTS, "GPU1": 2, "NPU0": 1})

    async def test_a_request_goes_to_the_engine_that_frees_a_slot_first(self):
        queue = self.queue(Engine("NPU0", 1), Engine("GPU0", 1))
        first, second = await queue.acquire(), await queue.acquire()
        self.assertEqual((name(first), name(second)), ("NPU0", "GPU0"))
        third = await waiting(queue.acquire())
        self.assertFalse(third.done())
        self.assertEqual(queue.status()["queue_length"], 1)
        queue.release(second)  # round-robin alone would have sent it to NPU0
        lease = await third
        self.assertEqual(name(lease), "GPU0")
        self.assertGreater(lease.queue_s, 0)
        self.assertEqual((queue.inflight, queue.status()["queue_length"]), ({"NPU0": 1, "GPU0": 1}, 0))

    async def test_waiting_requests_are_served_in_arrival_order(self):
        queue, order = self.queue(Engine("GPU0", 1)), []
        holder = await queue.acquire()

        async def use(label):
            lease = await queue.acquire()
            order.append(label)
            queue.release(lease)
        tasks = [await waiting(use(label)) for label in "abc"]
        queue.release(holder)
        tasks.append(await waiting(use("late")))
        await asyncio.gather(*tasks)
        self.assertEqual(order, ["a", "b", "c", "late"])
        self.assertEqual((queue.inflight, queue.queued_total), ({"GPU0": 0}, 4))

    async def test_a_request_that_cannot_use_a_free_engine_does_not_block_the_next(self):
        gpu, npu = Engine("GPU0", 1), Engine("NPU0", 1)
        queue = self.queue(gpu, npu, max_queue=1)
        holder = await queue.acquire([gpu])
        needs_gpu = await waiting(queue.acquire([gpu]))
        self.assertEqual(name(await queue.acquire()), "NPU0")  # although the queue is full
        self.assertFalse(needs_gpu.done())
        queue.release(holder)
        self.assertEqual(name(await needs_gpu), "GPU0")

    async def test_a_request_takes_one_slot_per_sequence(self):
        queue = self.queue(Engine("GPU0", 4))
        batch, single = await queue.acquire(weight=3), await queue.acquire()
        large = await waiting(queue.acquire(weight=2))
        queue.release(single)
        # The free slot is kept for the request that came first.
        later = await waiting(queue.acquire())
        self.assertFalse(large.done() or later.done())
        queue.release(batch)
        self.assertEqual((await large).weight + (await later).weight, 3)
        self.assertEqual(queue.inflight, {"GPU0": 3})
        await self.rejected(queue.acquire(weight=5), "no_capable_engine", 400)

    async def test_only_one_engine_is_kept_for_a_large_request(self):
        queue = self.queue(Engine("GPU0", 2), Engine("NPU0", 2))
        leases = [await queue.acquire() for _ in range(4)]
        large = await waiting(queue.acquire(weight=2))
        small = [await waiting(queue.acquire()) for _ in range(2)]
        queue.release(leases[0])
        queue.release(leases[1])
        self.assertEqual(name(await small[0]), "NPU0")
        queue.release(leases[2])
        self.assertEqual(name(await large), "GPU0")
        self.assertFalse(small[1].done())
        small[1].cancel()

    async def test_a_large_request_that_gives_up_frees_the_engine_kept_for_it(self):
        queue = self.queue(Engine("GPU0", 2))
        await queue.acquire()
        large, small = await waiting(queue.acquire(weight=2)), await waiting(queue.acquire())
        self.assertFalse(small.done())
        large.cancel()
        self.assertEqual(name(await asyncio.wait_for(small, 0.5)), "GPU0")

    async def test_freeze_depth_gives_requests_to_a_full_engine(self):
        bounded = self.queue(Engine("GPU0", 2), freeze_depth=1)
        for _ in range(3):
            await bounded.acquire()
        await self.rejected(bounded.acquire(timeout=0.01), "queue_timeout")
        self.assertEqual((bounded.rejected, bounded.status()["queue_length"]), ({"queue_timeout": 1}, 0))
        unbounded = self.queue(Engine("GPU0", 2), freeze_depth=None)
        for _ in range(50):
            await unbounded.acquire()
        self.assertEqual(unbounded.inflight, {"GPU0": 50})

    async def test_a_full_queue_rejects_at_once(self):
        queue = self.queue(Engine("GPU0", 1), max_queue=1)
        holder = await queue.acquire()
        first = await waiting(queue.acquire())
        await self.rejected(queue.acquire(), "queue_full")
        queue.release(holder)
        queue.release(await first)
        without_queue = self.queue(Engine("GPU0", 1), max_queue=0)
        await without_queue.acquire()
        await self.rejected(without_queue.acquire(), "queue_full")

    async def test_an_engine_that_is_not_ready_gets_nothing_until_it_recovers(self):
        gpu, npu = Engine("GPU0", 1), Engine("NPU0", 1)
        queue = self.queue(gpu, npu)
        npu.available = False
        await queue.acquire()
        await self.rejected(queue.acquire([npu]), "not_ready")
        task = await waiting(queue.acquire())
        self.assertFalse(task.done())
        npu.available = True
        queue.wake()
        self.assertEqual(name(await task), "NPU0")

    async def test_waiting_ends_when_the_last_engine_fails(self):
        gpu = Engine("GPU0", 1)
        queue = self.queue(gpu)
        await queue.acquire()
        with patch.object(dispatch, "POLL_SECONDS", 0.01):
            task = await waiting(queue.acquire())
            gpu.available = False
            await self.rejected(task, "not_ready")
        self.assertEqual(queue.status()["queue_length"], 0)

    async def test_a_client_that_left_takes_no_slot(self):
        queue = self.queue(Engine("GPU0", 1))
        holder = await queue.acquire()

        async def gone():
            return True
        with patch.object(dispatch, "POLL_SECONDS", 0.01):
            await self.rejected(queue.acquire(disconnected=gone), "client_disconnected", 499)
        queue.release(holder)
        self.assertEqual((queue.inflight, queue.status()["queue_length"]), ({"GPU0": 0}, 0))

    async def test_a_cancelled_request_returns_the_slot_it_was_just_given(self):
        queue = self.queue(Engine("GPU0", 1))
        holder = await queue.acquire()
        task = await waiting(queue.acquire())
        queue.release(holder)  # gives the slot to the task ...
        task.cancel()          # ... which ends before it can use it
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(queue.inflight, {"GPU0": 0})

    async def test_slots_are_returned_once(self):
        queue = self.queue(Engine("GPU0", 2))
        lease, _ = await queue.acquire(), await queue.acquire()
        queue.release(lease)
        queue.release(lease)
        self.assertEqual(queue.inflight, {"GPU0": 1})

    async def test_a_finished_request_is_recorded_with_the_reason(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "decisions.jsonl"
            queue = self.queue(Engine("GPU0"), Engine("NPU0"), policy="least_load", decision_log=str(log))
            await queue.acquire()
            lease = await queue.acquire(request={"request_id": "r1"})
            queue.release(lease, completed=True, status=200, observed={"service_s": 1.4, "output_tokens": 7})
            record, = queue.recent
            self.assertEqual(record["decision"], {"reason": "fewest_in_progress", "engine": "NPU0", "candidates": ["NPU0"],
                                                  "inflight": {"GPU0": 1, "NPU0": 0}})
            self.assertEqual([record[key] for key in ("request_id", "engine", "completed", "status", "observed")],
                             ["r1", "NPU0", True, 200, {"service_s": 1.4, "output_tokens": 7}])
            line = json.loads(log.read_text())
            self.assertEqual((line["policy"], line["request_id"]), ("least_load", "r1"))
            # A full disk or a removed folder must not stop the gateway.
            queue.decision_log = folder
            with self.assertLogs(dispatch.logger, "WARNING"):
                queue.release(await queue.acquire())
            self.assertIsNone(queue.decision_log)

    async def test_a_failed_choice_ends_only_that_request(self):
        queue = self.queue(Engine("GPU0", 1))
        with patch.object(queue.runtime, "select", side_effect=InferenceError("closed")):
            await self.rejected(queue.acquire(), "not_ready")
        with patch.object(queue.runtime, "select", side_effect=KeyError("x")), self.assertLogs(dispatch.logger, "ERROR"):
            await self.rejected(queue.acquire(), "routing_error", 500)
        self.assertEqual(name(await queue.acquire()), "GPU0")

    async def test_least_load_picks_the_engine_with_the_fewest_requests(self):
        queue = self.queue(Engine("GPU0"), Engine("NPU0"), policy="least_load")
        leases = [await queue.acquire() for _ in range(4)]
        self.assertEqual([name(lease) for lease in leases], ["GPU0", "NPU0", "GPU0", "NPU0"])
        queue.release(leases[1])
        queue.release(leases[3])
        self.assertEqual([name(await queue.acquire()) for _ in range(2)], ["NPU0", "NPU0"])
        self.assertEqual(queue.status()["policy"], "least_load")

    async def test_invalid_settings_are_rejected(self):
        for options in ({"policy": "unknown"}, {"freeze_depth": -1}, {"freeze_depth": 1.5}, {"max_queue": -1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.queue(Engine("GPU0"), **options)


if __name__ == "__main__":
    unittest.main()
