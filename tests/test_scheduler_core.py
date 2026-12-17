"""Routing policies and the offline simulator. CPU only, with round, made-up profiles."""

from copy import deepcopy
from dataclasses import replace
import unittest

from hetero_runtime import cost
from hetero_scheduler import BatchEngine, Request, RoundRobinSelector, Router, nearest_grid_key, simulate_serving
from hetero_scheduler.core import make_trace, simulate, summarize

from test_cost_model import GPU, NPU

PROFILES = {
    "gpu": {"max_model_len": 1024, "incremental_power_w": 100,
            "grid": {"128:16": {"ttft_s": 0.1, "tpot_s": 0.01, "service_s": 0.25}}},
    "npu": {"max_model_len": 256, "incremental_power_w": 10,
            "grid": {"128:16": {"ttft_s": 0.2, "tpot_s": 0.02, "service_s": 0.5}}},
}


def batch_profile(**changes):
    """An engine with four slots. One decode step takes 10 ms alone and 20 ms with a full batch; a
    prompt takes 0.2 ms per token and stops the running sequences.
    """
    profile = {
        "max_model_len": 8192, "ready": True, "slots": 4,
        "grid": {"100:101": {"ttft_s": 0.03, "tpot_s": 0.010, "service_s": 1.03}},
        "decode": {"base_s": {"1": 0.010, "2": 0.012, "4": 0.020}, "per_context_token_s": 0.0},
        "prefill": {"exclusive": True, "overhead_s": 0.01, "points": [[100, 0.02], [1000, 0.2]]},
        "power": {"idle_w": 30, "active_w": {"1": 50, "2": 52, "4": 54}},
    }
    profile.update(changes)
    return profile


def job(name, inputs, outputs):
    return {"id": name, "input": inputs, "budget": outputs, "done": 0}


SAMPLE = Request("first", 0, 128, 16, [10] * 128, "test")


class SingleSlotRouterTests(unittest.TestCase):
    """Engines that serve one request at a time."""

    def test_round_robin_selector_keeps_identity_and_cursor(self):
        candidates = [object(), object()]
        selector = RoundRobinSelector()
        self.assertEqual([selector.select(candidates) for _ in range(3)], [candidates[0], candidates[1], candidates[0]])
        with self.assertRaises(ValueError):
            RoundRobinSelector().select([])

    def test_energy_policy_avoids_an_engine_whose_queue_breaks_the_slo(self):
        router = Router(PROFILES, "slo_energy", {"ttft_s": 0.3, "tpot_s": 0.03})
        self.assertEqual(router.select(SAMPLE, 0)[0], "npu")
        self.assertEqual(router.select(replace(SAMPLE, request_id="second"), 0)[0], "gpu")

    def test_every_policy_rejects_a_length_no_engine_supports(self):
        for policy in ("round_robin", "least_load", "earliest_finish", "slo_energy"):
            with self.subTest(policy=policy):
                router = Router(PROFILES, policy, {"ttft_s": 1, "tpot_s": 1})
                self.assertIsNone(router.select(replace(SAMPLE, max_tokens=2000), 0)[0])

    def test_simulated_rows_keep_their_format(self):
        trace = [replace(SAMPLE, request_id=str(index), arrival_s=index) for index in range(4)]
        rows = simulate(trace, PROFILES, "round_robin", {"ttft_s": 1, "tpot_s": 1})
        self.assertEqual([row["engine"] for row in rows], ["gpu", "npu", "gpu", "npu"])
        self.assertNotIn("slo", rows[0])
        self.assertNotIn("grid_key", rows[0]["candidates"][0])

    def test_allowed_limits_the_choice(self):
        router = Router(PROFILES, "earliest_finish", {})
        self.assertEqual(router.select(SAMPLE, 0, allowed={"npu"})[0], "npu")
        self.assertIsNone(router.select(replace(SAMPLE, request_id="x"), 0, allowed=set())[0])


class RequestLengthTests(unittest.TestCase):
    def test_nearest_grid_key_uses_log_distance(self):
        grid = {"128:16": {}, "128:64": {}, "512:16": {}, "512:64": {}}
        self.assertEqual(nearest_grid_key(grid, 100, 20), "128:16")
        self.assertEqual(nearest_grid_key(grid, 300, 60), "512:64")
        self.assertEqual(nearest_grid_key(grid, 2000, 1), "512:16")
        self.assertIsNone(nearest_grid_key({}, 1, 1))

    def test_an_unmeasured_length_is_refused_unless_approximation_is_asked_for(self):
        unmeasured = replace(SAMPLE, input_tokens=100, max_tokens=31)
        self.assertIsNone(Router(PROFILES, "earliest_finish", {}).select(unmeasured, 0)[0])
        engine, candidates, reason = Router(PROFILES, "earliest_finish", {}, snap_to_grid=True).select(unmeasured, 0)
        self.assertEqual((engine, reason), ("gpu", "selected"))
        self.assertEqual({item["grid_key"] for item in candidates}, {"128:16"})
        # Twice the decode steps of the measured 16 tokens: 0.1 + 30 x 0.01 s, at the same 100 W.
        self.assertAlmostEqual(candidates[0]["service_s"], 0.4)
        self.assertAlmostEqual(candidates[0]["estimated_incremental_j"], 40)

    def test_approximation_does_not_lift_the_length_limit_of_an_engine(self):
        router = Router(PROFILES, "slo_energy", {}, snap_to_grid=True)
        self.assertEqual(router.select(replace(SAMPLE, input_tokens=500), 0)[0], "gpu")


class TargetTests(unittest.TestCase):
    def test_a_missing_target_means_no_limit(self):
        self.assertEqual(Router(PROFILES, "slo_energy", {"tpot_s": 0.03}).select(SAMPLE, 0)[0], "npu")
        self.assertEqual(Router(PROFILES, "slo_energy", {}).select(SAMPLE, 0)[0], "npu")

    def test_the_targets_of_a_request_replace_those_of_the_router(self):
        strict, free = replace(SAMPLE, slo={"tpot_s": 0.015}), replace(SAMPLE, slo={})
        self.assertEqual(Router(PROFILES, "slo_energy", {}).select(strict, 0)[0], "gpu")
        self.assertEqual(Router(PROFILES, "slo_energy", {"tpot_s": 0.015}).select(free, 0)[0], "npu")

    def test_each_row_is_scored_by_its_own_targets(self):
        trace = [replace(SAMPLE, request_id="a", slo={"ttft_s": 0.01}), replace(SAMPLE, request_id="b", arrival_s=9, slo={}),
                 replace(SAMPLE, request_id="c", arrival_s=18)]
        rows = simulate(trace, {"gpu": PROFILES["gpu"]}, "round_robin", {})
        self.assertEqual(rows[0]["slo"], {"ttft_s": 0.01})
        self.assertAlmostEqual(summarize(rows, 1.0, {})["slo_fraction"], 2 / 3)
        self.assertAlmostEqual(summarize(rows, 1.0, {"tpot_s": 0.001})["slo_fraction"], 1 / 3)


class CostProfileTests(unittest.TestCase):
    """Measured cost profiles as the input of the router."""

    def test_the_energy_policy_uses_the_measured_energy(self):
        profiles = {"gpu": cost.to_router_profile(GPU), "npu": cost.to_router_profile(NPU)}
        point = GPU["performance"]["grid"]["128:128"]
        self.assertAlmostEqual(profiles["gpu"]["grid"]["128:128"]["incremental_j"], point["incremental_energy_j"])
        self.assertAlmostEqual(profiles["gpu"]["grid"]["128:128"]["service_s"], point["e2e_s"])
        request = Request("r", 0.0, 128, 128, [], "test")
        for slo, expected in (({"tpot_s": 0.05}, "npu"), ({"tpot_s": 0.01}, "gpu")):
            self.assertEqual(Router(profiles, "slo_energy", slo).select(request, 0.0)[0], expected)

    def test_without_energy_the_energy_policy_takes_the_earliest_finish(self):
        profiles = {"gpu": cost.to_router_profile(GPU), "npu": cost.to_router_profile(NPU)}
        for profile in profiles.values():
            profile["grid"]["128:128"]["incremental_j"] = None
        engine, _, reason = Router(profiles, "slo_energy", {}).select(Request("r", 0.0, 128, 128, [], "test"), 0.0)
        self.assertEqual((engine, reason), ("gpu", "selected"))

    def concurrent_profile(self):
        """A CA22 profile whose decode step is 10 ms plus 10 us for each token in the context."""
        profile = deepcopy(NPU)
        step = lambda context: 0.010 + 1e-5 * context
        profile["performance"].update(
            slots=2, prefill={"exclusive": True, "overhead_s": 0.02},
            grid={f"{inputs}:100": {"ttft_s": ttft, "tpot_s": step(inputs + 50)} for inputs, ttft in ((100, 0.05), (1000, 0.3))},
            concurrency={"workload": "100:100", "levels": {"1": {"step_s": step(150), "active_w": 50},
                                                           "2": {"step_s": 0.005 + step(300), "active_w": 55}}})
        return cost.validate_profile(profile)

    def test_decode_time_is_split_into_batch_and_context(self):
        profile = self.concurrent_profile()
        fitted = cost.fit_decode(profile["performance"]["grid"], profile["performance"]["concurrency"])
        self.assertAlmostEqual(fitted["per_context_token_s"], 1e-5)
        self.assertAlmostEqual(fitted["base_s"]["1"], 0.010)
        self.assertAlmostEqual(fitted["base_s"]["2"], 0.015)
        self.assertIsNone(cost.fit_decode(profile["performance"]["grid"], None))

    def test_slots_bring_the_fields_of_the_batch_model(self):
        result = cost.to_router_profile(self.concurrent_profile())
        self.assertEqual(result["slots"], 2)
        self.assertTrue(result["prefill"]["exclusive"])
        for (tokens, seconds), expected in zip(result["prefill"]["points"], ((100, 0.03), (1000, 0.28))):
            self.assertEqual(tokens, expected[0])
            self.assertAlmostEqual(seconds, expected[1])  # without the overhead outside the engine
        self.assertEqual(result["power"], {"idle_w": 30, "active_w": {"1": 50, "2": 55}})
        self.assertNotIn("slots", cost.to_router_profile(NPU))


class BatchEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = BatchEngine(batch_profile())

    def assertTimes(self, actual, expected):
        self.assertEqual(list(actual), list(expected))
        for name, seconds in expected.items():
            self.assertAlmostEqual(actual[name], seconds, msg=name)

    def test_prompts_are_prefilled_in_turn_and_then_decoded_together(self):
        result = self.engine.run([job(name, 100, 11) for name in "abcd"], 0.0)
        self.assertTimes(result["first"], {"a": 0.02, "b": 0.04, "c": 0.06, "d": 0.08})
        self.assertTimes(result["finish"], dict.fromkeys("abcd", 0.08 + 10 * 0.020))

    def test_the_fifth_request_waits_for_a_slot(self):
        result = self.engine.run([job(name, 100, 11) for name in "abcde"], 0.0)
        self.assertAlmostEqual(result["first"]["e"], 0.28 + 0.02)
        self.assertAlmostEqual(result["finish"]["e"], 0.30 + 10 * 0.010)  # alone again, at the single pace

    def test_a_step_takes_the_smallest_measured_level_that_covers_it(self):
        for running, step in ((1, 0.010), (2, 0.012), (3, 0.020), (4, 0.020)):
            result = self.engine.run([job(index, 100, 101) for index in range(running)], 0.0)
            self.assertAlmostEqual(result["finish"][0] - result["first"][running - 1], 100 * step)

    def test_the_tokens_held_by_the_batch_slow_each_step(self):
        engine = BatchEngine(batch_profile(decode={"base_s": {"1": 0.010}, "per_context_token_s": 1e-5}))
        result = engine.run([job("a", 100, 4)], 0.0)
        self.assertAlmostEqual(result["finish"]["a"] - result["first"]["a"], 3 * 0.010 + 1e-5 * (101 + 102 + 103))

    def test_a_long_prompt_stops_the_running_stream_only_if_prefill_is_exclusive(self):
        for exclusive, delay in ((True, 0.2), (False, 0.0)):
            engine = BatchEngine(batch_profile(decode={"base_s": {"1": 0.010}}, prefill={
                "exclusive": exclusive, "points": [[100, 0.02], [1000, 0.2]]}))
            warm = engine.run([job("running", 100, 100)], 0.0, until=0.5, hold=True)["jobs"]
            alone = engine.run(warm, 0.5)["finish"]["running"]
            both = engine.run(warm + [job("new", 1000, 2)], 0.5)
            with self.subTest(exclusive=exclusive):
                self.assertAlmostEqual(both["first"]["new"], 0.7)
                self.assertAlmostEqual(both["finish"]["running"] - alone, delay)

    def test_prefill_time_is_interpolated(self):
        for tokens, seconds in ((1, 0.02), (100, 0.02), (550, 0.11), (1000, 0.2), (1900, 0.38)):
            self.assertAlmostEqual(self.engine.prefill_s(tokens), seconds)
        single = BatchEngine(batch_profile(prefill={"points": [[100, 0.02]]}))
        self.assertEqual([single.prefill_s(tokens) for tokens in (50, 200)], [0.02, 0.04])

    def test_energy_above_idle_follows_busy_time_and_level(self):
        single = self.engine.run([job("a", 100, 11)], 0.0)
        self.assertAlmostEqual(single["energy_j"], 20 * (0.02 + 0.10))
        pair = self.engine.run([job("a", 100, 11), job("b", 100, 11)], 0.0)
        self.assertAlmostEqual(pair["energy_j"], 20 * 0.02 + 22 * (0.02 + 0.12))
        self.assertIsNone(BatchEngine(batch_profile(power={"idle_w": None, "active_w": {"1": 50}})).run([job("a", 100, 2)], 0.0)["energy_j"])

    def test_until_and_hold_track_state_without_finishing_requests(self):
        state = self.engine.run([job("a", 100, 4)], 0.0, until=10.0, hold=True)
        self.assertEqual((state["finish"], state["end"]), ({}, 10.0))
        self.assertEqual(state["jobs"][0]["done"], 3)  # the last token is left to the real completion
        partial = self.engine.run([job("a", 1000, 4)], 0.0, until=0.05, hold=True)["jobs"][0]
        self.assertEqual(partial["done"], 0)
        self.assertAlmostEqual(partial["prefill_left"], 0.15)

    def test_advancing_in_short_pieces_ends_at_the_same_time(self):
        """Pieces shorter than one decode step must still add up to whole steps."""
        for slope in (0.0, 1e-5):
            for exclusive in (True, False):
                engine = BatchEngine(batch_profile(
                    decode={"base_s": {"1": 0.010, "2": 0.012}, "per_context_token_s": slope},
                    prefill={"exclusive": exclusive, "points": [[100, 0.02], [1000, 0.2]]}))
                start = [job("a", 100, 40), job("b", 1000, 30)]
                whole = engine.run(start, 0.0)["finish"]
                jobs, clock, finish = start, 0.0, {}
                while jobs:
                    result = engine.run(jobs, clock, until=clock + 0.003)
                    jobs, clock = result["jobs"], result["end"]
                    finish.update(result["finish"])
                with self.subTest(slope=slope, exclusive=exclusive):
                    self.assertEqual(finish.keys(), whole.keys())
                    for name in whole:
                        self.assertAlmostEqual(finish[name], whole[name], delta=0.001)

    def test_without_concurrency_data_the_grid_is_used(self):
        engine = BatchEngine({"slots": 2, "grid": batch_profile()["grid"]})
        result = engine.run([job("a", 100, 101), job("b", 100, 101)], 0.0)
        self.assertIsNone(result["energy_j"])
        self.assertAlmostEqual(result["first"]["a"], 0.03)
        self.assertAlmostEqual(result["finish"]["b"] - result["first"]["b"], 100 * 0.010)
        with self.assertRaises(ValueError):
            BatchEngine({"slots": 0, "grid": batch_profile()["grid"]})


def request(name, inputs=100, outputs=101, arrival=0.0, slo=None):
    return Request(name, arrival, inputs, outputs, [], "test", slo)


class BatchRouterTests(unittest.TestCase):
    """Two equal boards with four slots each."""

    def router(self, policy, slo=None, **options):
        return Router({"NPU0": batch_profile(), "NPU1": batch_profile()}, policy, slo or {}, **options)

    def test_a_free_slot_is_not_mistaken_for_a_queue(self):
        """A long request occupies one slot only, so a short one starts at once next to it and ends
        earlier than on the board that already runs three short ones.
        """
        router = self.router("earliest_finish")
        router.select(request("long", 100, 5000), 0.0, allowed={"NPU0"})
        for index in range(3):
            router.select(request(f"short{index}"), 0.0, allowed={"NPU1"})
        engine, candidates, _ = router.select(request("new", arrival=0.1), 0.1)
        self.assertEqual(engine, "NPU0")
        by_engine = {item["engine"]: item for item in candidates}
        self.assertEqual((by_engine["NPU0"]["queued"], by_engine["NPU1"]["queued"]), (1, 3))
        self.assertAlmostEqual(by_engine["NPU0"]["wait_s"], 0.0)
        self.assertAlmostEqual(by_engine["NPU0"]["ttft_s"], 0.02 + 0.01)
        self.assertAlmostEqual(by_engine["NPU0"]["tpot_s"], 0.012)

    def test_least_load_counts_requests_in_flight(self):
        router = self.router("least_load")
        self.assertEqual([router.select(request(name), 0.0)[0] for name in "ab"], ["NPU0", "NPU1"])
        router.complete("NPU0", "a", 0.5)
        self.assertEqual(router.select(request("c"), 0.5)[0], "NPU0")
        self.assertEqual((router.outstanding("NPU0"), router.outstanding("NPU1")), (1, 1))

    def test_the_energy_policy_fills_one_board_until_a_target_would_be_missed(self):
        # A step takes 12 ms with two streams and 20 ms with three, so 15 ms allow two on a board.
        router = self.router("slo_energy", {"ttft_s": 0.5, "tpot_s": 0.015})
        self.assertEqual([router.select(request(name, outputs=1001), 0.0)[0] for name in "abcd"], ["NPU0", "NPU0", "NPU1", "NPU1"])
        _, candidates, reason = router.select(request("e", outputs=1001), 0.0)
        self.assertEqual(reason, "no_predicted_slo_match")
        self.assertTrue(all(item["harmed"] or not item["meets_slo"] for item in candidates))
        # Without that limit a full board is cheaper than waking the second one, if steps stay short.
        quick = batch_profile(decode={"base_s": {"1": 0.010, "2": 0.012, "4": 0.015}})
        relaxed = Router({"NPU0": quick, "NPU1": quick}, "slo_energy", {"ttft_s": 2.0})
        self.assertEqual([relaxed.select(request(name, outputs=1001), 0.0)[0] for name in "abcd"], ["NPU0"] * 4)

    def test_the_energy_policy_keeps_a_long_prompt_away_from_a_stream_it_would_break(self):
        router = self.router("slo_energy")
        router.select(request("chat", slo={"tpot_s": 0.011}), 0.0)
        engine, candidates, reason = router.select(request("document", 4000, 10), 0.05)
        self.assertEqual((engine, reason), ("NPU1", "selected"))
        self.assertEqual({item["engine"]: item["harmed"] for item in candidates}, {"NPU0": 1, "NPU1": 0})

    def test_live_load_follows_the_load_among_engines_that_meet_the_targets(self):
        router = self.router("live_load")
        self.assertEqual([router.select(request(name), 0.0)[0] for name in "abc"], ["NPU0", "NPU1", "NPU0"])
        self.assertEqual(router.select(request("d"), 0.0, pressure={"NPU0": 0.1, "NPU1": 0.9})[0], "NPU0")
        # The idle board is too slow for this target, so the load does not matter.
        slow = batch_profile(decode={"base_s": {"1": 0.050}})
        router = Router({"NPU0": batch_profile(), "NPU1": slow}, "live_load", {"tpot_s": 0.015})
        self.assertEqual([router.select(request(name), 0.0)[0] for name in "ab"], ["NPU0", "NPU0"])
        _, _, reason = router.select(request("c"), 0.0)
        self.assertEqual(reason, "no_predicted_slo_match")

    def test_live_load_also_works_for_single_slot_engines(self):
        router = Router(PROFILES, "live_load", {})
        self.assertEqual([router.select(replace(SAMPLE, request_id=name), 0)[0] for name in "ab"], ["gpu", "npu"])

    def test_any_length_up_to_the_engine_limit_is_accepted(self):
        router = self.router("earliest_finish")
        self.assertIsNotNone(router.select(request("fits", 8000, 192), 0.0)[0])
        self.assertIsNone(router.select(request("too long", 8000, 193), 0.0)[0])

    def test_an_observed_first_token_replaces_the_prediction(self):
        router = self.router("earliest_finish")
        router.select(request("a"), 0.0, allowed={"NPU0"})
        router.observe("NPU0", "a", 0.5)  # predicted after 0.02 s
        job = router.jobs["NPU0"][0]
        self.assertEqual((job["done"], job["first_token_at"]), (1, 0.5))
        router.observe("NPU0", "a", 0.9)  # only the first report counts
        self.assertEqual(router.jobs["NPU0"][0]["first_token_at"], 0.5)
        router.complete("NPU0", "unknown", 1.0)  # an unknown ID is ignored
        self.assertEqual(router.outstanding("NPU0"), 1)

    def test_frequent_reports_do_not_stop_the_tracked_progress(self):
        router = self.router("earliest_finish")
        router.select(request("a"), 0.0, allowed={"NPU0"})
        for step in range(1, 251):
            router.observe("NPU0", "another", step * 0.002)  # five reports during each decode step
        self.assertEqual(router.jobs["NPU0"][0]["done"], 1 + 48)  # 0.48 s of decoding at 10 ms

    def completed(self, router, name, now, factor):
        """Runs one request alone that takes ``factor`` times as long as the model says."""
        _, candidates, _ = router.select(request(name, arrival=now), now, allowed={"NPU0"})
        ttft, service = 0.02 + 0.01, 0.02 + 100 * 0.010 + 0.01
        router.complete("NPU0", name, now + factor * service, observed={"ttft_s": factor * ttft, "service_s": factor * service})
        return candidates[0]["service_s"] / service

    def test_calibration_learns_the_ratio_of_the_model_and_keeps_it(self):
        router = self.router("earliest_finish", calibrate=True)
        scales = [self.completed(router, str(index), 10.0 * index, 2.0) for index in range(30)]
        self.assertAlmostEqual(scales[0], 1.0)
        for scale in scales[1:]:
            self.assertAlmostEqual(scale, 2.0)
        record = router.calibration["NPU0"]
        self.assertEqual(record["samples"], 30)
        self.assertAlmostEqual(record["ttft_ratio"], 2.0)
        self.assertLess(record["service_abs_error_s"], 0.01)  # the corrected predictions are right

    def test_a_slow_first_token_does_not_stretch_the_predicted_wait(self):
        router = self.router("earliest_finish", calibrate=True)
        _, rows, _ = router.select(request("a"), 0.0, allowed={"NPU0"})
        # The prompt took ten times as long as predicted and the whole request 1.2 times.
        router.complete("NPU0", "a", 2.0, observed={"ttft_s": 10 * rows[0]["ttft_s"], "service_s": 1.2 * rows[0]["service_s"]})
        for index in range(4):
            router.select(request(f"b{index}", arrival=10.0), 10.0, allowed={"NPU0"})
        _, rows, _ = router.select(request("waits", arrival=10.0), 10.0, allowed={"NPU0"})
        self.assertGreater(rows[0]["wait_s"], 1.0)
        self.assertAlmostEqual(rows[0]["ttft_s"], 1.2 * rows[0]["wait_s"] + 10 * 0.03)
        # This one waited for the others, so its late first token does not change the ratio again.
        router.complete("NPU0", "waits", 15.0, observed={"ttft_s": 9.0, "service_s": 10.0})
        self.assertAlmostEqual(router.calibration["NPU0"]["ttft_ratio"], 10.0)

    def test_without_calibration_predictions_stay_the_same(self):
        router = self.router("earliest_finish")
        self.assertEqual([round(self.completed(router, str(index), 10.0 * index, 2.0), 6) for index in range(3)], [1.0] * 3)
        self.assertAlmostEqual(router.calibration["NPU0"]["service_ratio"], 2.0)  # still recorded

    def test_time_spent_waiting_before_the_choice_counts_toward_ttft(self):
        _, candidates, reason = self.router("slo_energy", {"ttft_s": 0.5}).select(request("late"), 0.6)
        self.assertEqual(reason, "no_predicted_slo_match")
        self.assertAlmostEqual(candidates[0]["ttft_s"], 0.6 + 0.03)

    def test_candidate_rows_are_plain_data_and_the_simple_simulator_refuses_batch_profiles(self):
        _, candidates, _ = self.router("slo_energy").select(request("a"), 0.0)
        self.assertTrue(all("_job" not in item and item["slots"] == 4 for item in candidates))
        with self.assertRaises(ValueError):
            simulate([request("a")], {"NPU0": batch_profile()}, "round_robin", {})


class ServingSimulationTests(unittest.TestCase):
    def boards(self, **changes):
        return {"NPU0": batch_profile(**changes), "NPU1": batch_profile(**changes)}

    def test_requests_wait_for_the_first_free_slot(self):
        trace = [request("slow", outputs=501), request("fast", outputs=51), request("third", outputs=51, arrival=0.01)]
        rows = {row["request_id"]: row for row in simulate_serving(trace, self.boards(slots=1), "round_robin", {})["rows"]}
        self.assertEqual([rows[name]["engine"] for name in ("slow", "fast", "third")], ["NPU0", "NPU1", "NPU1"])
        self.assertAlmostEqual(rows["fast"]["finish_s"], 0.02 + 50 * 0.010)
        self.assertAlmostEqual(rows["third"]["queue_s"], 0.52 - 0.01)
        self.assertAlmostEqual(rows["third"]["ttft_s"], 0.51 + 0.02 + 0.01)  # queue, prefill, overhead
        self.assertAlmostEqual(rows["third"]["tpot_s"], 0.010)

    def test_without_a_freeze_depth_everything_is_sent_at_arrival(self):
        trace = [request(str(index), arrival=index * 0.001) for index in range(4)]
        result = simulate_serving(trace, self.boards(slots=1), "round_robin", {}, freeze_depth=None)
        self.assertEqual([row["engine"] for row in result["rows"]], ["NPU0", "NPU1", "NPU0", "NPU1"])
        self.assertTrue(all(row["queue_s"] < 1e-6 for row in result["rows"]))

    def test_a_request_no_engine_can_take_does_not_block_the_queue(self):
        trace = [request("a"), request("too long", 9000, arrival=0.001), request("b", arrival=0.002)]
        rows = {row["request_id"]: row for row in simulate_serving(trace, {"NPU0": batch_profile(slots=1)}, "least_load", {})["rows"]}
        self.assertEqual([rows[name]["status"] for name in ("a", "too long", "b")], ["ok", "rejected", "ok"])
        self.assertEqual(simulate_serving([request("x", 9000)], self.boards(), "least_load", {})["rows"][0]["status"], "rejected")

    def test_packing_one_board_saves_energy_and_costs_speed(self):
        trace = [request(str(index), outputs=601, arrival=index * 0.05, slo={"ttft_s": 5.0}) for index in range(4)]
        boards = self.boards(decode={"base_s": {"1": 0.010, "2": 0.012, "4": 0.015}})
        spread, packed = (simulate_serving(trace, boards, policy, {}) for policy in ("least_load", "slo_energy"))
        self.assertEqual({row["engine"] for row in packed["rows"]}, {"NPU0"})
        energy = lambda result: sum(engine["incremental_j"] for engine in result["engines"].values())
        self.assertLess(energy(packed), energy(spread))
        self.assertGreater(max(row["tpot_s"] for row in packed["rows"]), max(row["tpot_s"] for row in spread["rows"]))
        self.assertEqual(summarize(packed["rows"], packed["end_s"], {"ttft_s": 0.0})["slo_fraction"], 1.0)

    def test_a_prediction_is_exact_when_nothing_else_arrives(self):
        result = simulate_serving([request("only")], {"NPU0": batch_profile()}, "earliest_finish", {}, calibrate=True)
        row = result["rows"][0]
        self.assertAlmostEqual(row["candidates"][0]["ttft_s"], row["ttft_s"])
        self.assertAlmostEqual(row["candidates"][0]["service_s"], row["e2e_s"])
        self.assertAlmostEqual(result["calibration"]["NPU0"]["service_ratio"], 1.0)

    def test_every_policy_finishes_a_random_trace(self):
        trace = make_trace(seed=7, rate=20, count=60, token_pool=[1], input_lengths=[40, 100, 900], output_lengths=[1, 30, 200])
        boards = self.boards(decode={"base_s": {"1": 0.010, "2": 0.012, "4": 0.020}, "per_context_token_s": 1e-6})
        for policy in ("round_robin", "least_load", "earliest_finish", "slo_energy", "live_load"):
            for calibrate in (False, True):
                with self.subTest(policy=policy, calibrate=calibrate):
                    result = simulate_serving(trace, boards, policy, {"ttft_s": 1.0, "tpot_s": 0.03}, calibrate=calibrate)
                    self.assertTrue(all(row["status"] == "ok" and row["ttft_s"] <= row["e2e_s"] + 1e-9 for row in result["rows"]))
                    self.assertLessEqual(max(engine["busy_s"] for engine in result["engines"].values()), result["end_s"] + 1e-6)
                    self.assertEqual(sum(record["samples"] for record in result["calibration"].values()), 60)

    def test_profiles_without_slots_are_refused(self):
        with self.assertRaises(ValueError):
            simulate_serving([SAMPLE], PROFILES, "round_robin", {})


if __name__ == "__main__":
    unittest.main()
