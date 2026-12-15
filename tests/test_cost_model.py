"""Execution cost model. No accelerator is used: the profiles are written by hand with round,
made-up numbers in the format of a measured profile.
"""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from hetero_runtime import cost
from hetero_runtime.devices import Device
from hetero_runtime.errors import ConfigurationError

MODEL = "Qwen/Qwen3-0.6B"


def gpu():
    return Device("nvidia", "GPU", "0", "GPU-test", "H100")


def npu(index=0):
    return Device("rebellions", "NPU", str(index), f"/dev/rbln{index}", "CA22")


def grid_point(ttft, tpot, idle, active, outputs=128):
    duration = ttft + tpot * (outputs - 1)
    return {"ttft_s": ttft, "tpot_s": tpot, "e2e_s": duration, "active_w": active,
            "energy_j": active * duration, "incremental_energy_j": (active - idle) * duration}


def make_profile(device, *, ttft, tpot, idle, active, artifact_id=None, accuracy=None, model=MODEL):
    return cost.validate_profile({
        "schema_version": cost.SCHEMA_VERSION, "model": model,
        "device": {"vendor": device.vendor, "name": device.name, "identifier": device.identifier, "index": device.index},
        "artifact_id": artifact_id, "engine_args": {}, "concurrency": 1,
        "performance": {"grid": {"128:128": grid_point(ttft, tpot, idle, active)}, "max_model_len": 4096},
        "power": {"sensor": "test", "idle_w": idle, "active_w": active},
        "accuracy": accuracy or {"source": "unmeasured", "token_match_rate": None},
    })


GPU = make_profile(gpu(), ttft=0.02, tpot=0.005, idle=50, active=250)
NPU = make_profile(npu(), ttft=0.10, tpot=0.020, idle=30, active=50)


class ProfileFormatTests(unittest.TestCase):
    def test_a_profile_without_optional_measurements_is_valid(self):
        profile = deepcopy(GPU)
        profile["performance"]["grid"]["128:128"] = {"ttft_s": 0.02, "tpot_s": 0.005}
        profile["power"] = {"sensor": "unavailable", "idle_w": None, "active_w": None}
        self.assertIs(cost.validate_profile(profile), profile)

    def test_invalid_values_are_rejected(self):
        changes = {
            "negative time": lambda p: p["performance"]["grid"]["128:128"].update(tpot_s=-1),
            "not finite": lambda p: p["performance"]["grid"]["128:128"].update(ttft_s=float("nan")),
            "boolean": lambda p: p["performance"]["grid"]["128:128"].update(ttft_s=True),
            "empty grid": lambda p: p["performance"].update(grid={}),
            "grid key": lambda p: p["performance"].update(grid={"128": {"ttft_s": 1, "tpot_s": 1}}),
            "length limit": lambda p: p["performance"].update(max_model_len=0),
            "slots": lambda p: p["performance"].update(slots=0),
            "device": lambda p: p["device"].update(identifier=""),
            "accuracy source": lambda p: p.update(accuracy={"source": "guess"}),
            "accuracy range": lambda p: p.update(accuracy={"source": "reference", "token_match_rate": 1.5}),
            "schema": lambda p: p.update(schema_version=1),
            "missing part": lambda p: p.pop("power"),
        }
        for name, change in changes.items():
            broken = deepcopy(GPU)
            change(broken)
            with self.subTest(name), self.assertRaises(ConfigurationError):
                cost.validate_profile(broken)

    def test_concurrency_and_prefill_measurements_are_checked(self):
        profile = deepcopy(NPU)
        profile["performance"].update(
            slots=2, prefill={"exclusive": True, "overhead_s": 0.01},
            concurrency={"workload": "128:512", "levels": {"1": {"step_s": 0.02, "active_w": 50},
                                                           "2": {"step_s": 0.03, "active_w": None}}})
        cost.validate_profile(profile)
        for key, value in (("prefill", {"exclusive": 1}), ("concurrency", {"workload": "128:512", "levels": {}}),
                           ("concurrency", {"workload": "128:512", "levels": {"0": {"step_s": 0.02}}}),
                           ("concurrency", {"workload": "128:512", "levels": {"1": {"step_s": None}}})):
            broken = deepcopy(profile)
            broken["performance"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ConfigurationError):
                cost.validate_profile(broken)

    def test_a_workload_is_two_positive_token_counts(self):
        self.assertEqual(cost.parse_workload("512:128"), (512, 128))
        self.assertEqual(cost.workload_key(512, 128), "512:128")
        for text in ("512", "512:", "a:b", "0:128", "128:-1", "1:2:3"):
            with self.subTest(text), self.assertRaises(ConfigurationError):
                cost.parse_workload(text)

    def test_files_lists_and_directories_are_loaded(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            with self.assertRaises(ConfigurationError):
                cost.load_profiles(root)  # nothing measured yet
            (root / "a.json").write_text(json.dumps(GPU))
            (root / "b.json").write_text(json.dumps([NPU, GPU]))
            self.assertEqual(cost.load_profiles(root / "a.json"), [GPU])
            self.assertEqual(cost.load_profiles(root), [GPU, NPU, GPU])
            (root / "c.json").write_text("{")
            with self.assertRaises(ConfigurationError):
                cost.load_profiles(root)
            with self.assertRaises(ConfigurationError):
                cost.load_profiles(root / "missing.json")


class CostEstimateTests(unittest.TestCase):
    def test_a_measured_workload_uses_its_own_point(self):
        row = cost.estimate(GPU, 128, 128)
        duration = 0.02 + 0.005 * 127
        self.assertAlmostEqual(row["e2e_s"], duration)
        self.assertAlmostEqual(row["j_per_token"], 250 * duration / 128)
        self.assertAlmostEqual(row["incremental_j_per_token"], 200 * duration / 128)
        self.assertFalse(row["extrapolated"])

    def test_other_lengths_use_the_nearest_point_and_say_so(self):
        profile = deepcopy(GPU)
        profile["performance"]["grid"]["2048:128"] = grid_point(0.5, 0.006, 50, 300)
        near = cost.estimate(profile, 100, 64)
        self.assertTrue(near["extrapolated"])
        self.assertAlmostEqual(near["e2e_s"], 0.02 + 0.005 * 63)
        self.assertAlmostEqual(near["j_per_token"], 250 * near["e2e_s"] / 64)
        self.assertEqual(cost.estimate(profile, 1900, 128)["ttft_s"], 0.5)
        self.assertFalse(cost.estimate(profile, 4000, 128)["fits"])

    def test_energy_is_unknown_without_a_power_measurement(self):
        profile = deepcopy(GPU)
        profile["performance"]["grid"]["128:128"] = {"ttft_s": 0.02, "tpot_s": 0.005}
        for lengths in ((128, 128), (64, 64)):
            row = cost.estimate(profile, *lengths)
            self.assertIsNone(row["j_per_token"])
            self.assertIsNone(row["incremental_j_per_token"])


class DeviceRankingTests(unittest.TestCase):
    def choose(self, profiles=(GPU, NPU), **options):
        return cost.evaluate(list(profiles), (128, 128), **options)

    def test_the_slo_decides_whether_the_low_energy_device_is_eligible(self):
        self.assertEqual(self.choose(objective="energy", slo={"tpot_s": 0.05})["selected"], [cost.device_key(NPU)])
        self.assertEqual(self.choose(objective="energy", slo={"tpot_s": 0.01})["selected"], [cost.device_key(GPU)])
        self.assertEqual(self.choose(objective="latency")["selected"], [cost.device_key(GPU)])

    def test_no_slo_match_falls_back_to_latency_and_says_so(self):
        result = self.choose(objective="energy", slo={"ttft_s": 0.001})
        self.assertEqual((result["selected"], result["reason"]), ([cost.device_key(GPU)], "no_slo_match_fallback_latency"))

    def test_energy_without_power_data_falls_back_to_latency(self):
        profiles = [deepcopy(GPU), deepcopy(NPU)]
        for profile in profiles:
            profile["performance"]["grid"]["128:128"].update(energy_j=None, incremental_energy_j=None)
        result = self.choose(profiles, objective="energy")
        self.assertEqual((result["selected"], result["reason"]), ([cost.device_key(GPU)], "no_power_data_fallback_latency"))

    def test_an_accuracy_floor_excludes_low_and_unmeasured_accuracy(self):
        exact = make_profile(gpu(), ttft=0.02, tpot=0.005, idle=50, active=250,
                             accuracy={"source": "reference", "token_match_rate": 1.0})
        lossy = make_profile(npu(), ttft=0.1, tpot=0.02, idle=30, active=50,
                             accuracy={"source": "artifact-validation", "token_match_rate": 0.5})
        for other in (lossy, NPU):
            result = self.choose((exact, other), objective="energy", min_accuracy=0.9)
            self.assertEqual(result["selected"], [cost.device_key(exact)])
            self.assertTrue(result["rows"][1]["excluded"])
        self.assertEqual(self.choose((lossy,), objective="energy", min_accuracy=0.9)["reason"], "no_capable_device")

    def test_balanced_ignores_a_measurement_that_one_candidate_lacks(self):
        self.assertEqual(self.choose(objective="balanced", weights={"latency": 0})["selected"], [cost.device_key(NPU)])
        self.assertEqual(self.choose(objective="balanced", weights={"energy": 0})["selected"], [cost.device_key(GPU)])
        unknown = deepcopy(NPU)
        unknown["performance"]["grid"]["128:128"].update(energy_j=None, incremental_energy_j=None)
        result = self.choose((GPU, unknown), objective="balanced")
        self.assertEqual(result["selected"], [cost.device_key(GPU)])  # unknown energy must not look cheap
        self.assertAlmostEqual(result["rows"][0]["score"], 1.0)

    def test_all_keeps_every_device_that_fits(self):
        short = deepcopy(NPU)
        short["performance"]["max_model_len"] = 200
        self.assertEqual(len(self.choose(objective="all")["selected"]), 2)
        self.assertEqual(self.choose((GPU, short), objective="all")["selected"], [cost.device_key(GPU)])
        with self.assertRaises(ConfigurationError):
            self.choose(objective="cheapest")


if __name__ == "__main__":
    unittest.main()
