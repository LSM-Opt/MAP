"""Routing policies and the offline simulator. CPU only, with round, made-up profiles."""

from dataclasses import replace
import unittest

from hetero_runtime import cost
from hetero_scheduler import Request, RoundRobinSelector, Router, nearest_grid_key
from hetero_scheduler.core import simulate, summarize

from test_cost_model import GPU, NPU

PROFILES = {
    "gpu": {"max_model_len": 1024, "incremental_power_w": 100,
            "grid": {"128:16": {"ttft_s": 0.1, "tpot_s": 0.01, "service_s": 0.25}}},
    "npu": {"max_model_len": 256, "incremental_power_w": 10,
            "grid": {"128:16": {"ttft_s": 0.2, "tpot_s": 0.02, "service_s": 0.5}}},
}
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


if __name__ == "__main__":
    unittest.main()
