"""A build with conversion passes against its rule-free baseline build on the same board.

The board and the SDK are the fakes of test_hardware_validation. The registry, the service and the
planner are the real ones on a temporary directory.
"""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from hetero_runtime import cost
from hetero_runtime import plan as planner
from hetero_runtime.conversion import service, vendor
from hetero_runtime.conversion.registry import Registry
from hetero_runtime.conversion.spec import ConversionError
from hetero_runtime.devices import Device, Inventory
from hetero_runtime.errors import UnifiedVLLMError
from unified_vLLM import cli

from test_hardware_validation import BOARD, COMMIT, MODEL, VERSIONS, FakeModel, sdk, torch

RUNTIME = {**VERSIONS, "vllm": "0.13.0", "vllm-rbln": "0.10.1"}


def build_spec(passes=(), batch=1, profile="/profiles/b1"):
    return {"schema_version": 1, "kind": "llm", "backend": "rbln-optimum", "model": MODEL, "revision": COMMIT,
            "target": "CA22", "dtype": "float32", "shapes": {"batch_size": batch, "max_seq_len": 64},
            "passes": list(passes), "options": {"reference_profile": profile}}


def write_model(directory, spec, sizes=(1,), config=None):
    model = Path(directory) / "model"
    model.mkdir(parents=True)
    compiled = {"batch_size": spec["shapes"]["batch_size"], "max_seq_len": spec["shapes"]["max_seq_len"],
                "decoder_batch_sizes": list(sizes), "kvcache_block_size": 16, "_compile_cfgs": [{"tensor_parallel_size": 1}]}
    (model / "rbln_config.json").write_text(json.dumps(config or compiled))
    (model / "tokenizer_config.json").write_text("{}")
    (model / "prefill.rbln").write_bytes(b"inert " + json.dumps(spec["passes"]).encode())
    (model / vendor._SOURCE_FILE).write_text(json.dumps({"schema_version": 1, "spec": spec, "resolved_revision": COMMIT,
                                                         "versions": VERSIONS}))
    return model


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class ComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for target, value in (("_device_target", "RBLN-CA22"), ("_validation_board", BOARD)):
            patcher = patch.object(vendor, target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def baseline_run(self, candidate_board, *, sizes=(1,), request=None, candidate_passes=("fuse-gate-up",), **spec_changes):
        base_spec = build_spec(batch=max(sizes))
        new_spec = {**build_spec(candidate_passes, batch=max(sizes)), **spec_changes}
        write_model(self.root / "baseline", base_spec, sizes)
        write_model(self.root / "candidate", new_spec, sizes)
        boards = {"baseline": FakeModel(), "candidate": candidate_board}
        capabilities, loaded = sdk(None, boards), []
        auto = capabilities[3].RBLNAutoModelForCausalLM
        load = auto.from_pretrained

        def record(path, **options):
            loaded.append((Path(path).parent.name, options["rbln_device"]))
            return load(path, **options)
        auto.from_pretrained = record
        with patch.object(vendor, "_capabilities", return_value=capabilities):
            report = vendor.validate_against_baseline(new_spec, self.root / "candidate", base_spec, self.root / "baseline",
                                                      request or {"prompts": ["Hello", "Seoul"], "max_new_tokens": 5, "device": 1})
        return report, loaded, boards

    def test_a_rule_variant_that_matches_its_baseline_passes_and_is_reported_bit_identical(self):
        report, loaded, _ = self.baseline_run(FakeModel())
        self.assertEqual((report["status"], report["scope"]), ("passed", "device-baseline"))
        self.assertTrue(report["bit_identical"])
        self.assertEqual(report["max_abs_error"], 0.0)
        self.assertEqual((report["programs"], report["programs_not_exercised"]), (["prefill", "decoder_batch_1"], []))
        self.assertEqual(loaded, [("baseline", 1), ("candidate", 1)])       # same board, one after the other
        self.assertEqual([case["steps_compared"] for case in report["cases"]], [5, 5])
        json.dumps(report, allow_nan=False)

    def test_a_multi_batch_build_is_driven_at_its_compiled_batch_and_the_gap_is_reported(self):
        """generate() of optimum-rbln cannot run the smaller decoders of a batch-4 build."""
        prompts = ["Hello", "Seoul", "Paris is", "Count: one", "Blue sky"]
        report, _, boards = self.baseline_run(FakeModel(), sizes=(1, 2, 4),
                                              request={"prompts": prompts, "max_new_tokens": 3})
        self.assertEqual(report["decoder_batches"], [4])
        self.assertEqual(report["programs"], ["prefill", "decoder_batch_4"])
        self.assertEqual(report["programs_not_exercised"], ["decoder_batch_1", "decoder_batch_2"])
        self.assertEqual([case["batch"] for case in report["cases"]], [4, 4])       # five prompts, four at a time
        self.assertEqual(len(report["cases"][0]["device_token_ids"]), 4)
        self.assertEqual([case["input_tokens"] for case in report["cases"]], [5, 5])   # rows of a group cut to one length
        self.assertEqual(len(set(report["cases"][1]["prompt_sha256"])), 4)             # the last group is filled by repeating
        self.assertEqual(boards["candidate"].calls, 2)

    def test_a_small_numeric_difference_passes_within_tolerance_but_is_not_called_identical(self):
        report, _, _ = self.baseline_run(FakeModel(shift=1e-4))
        self.assertEqual(report["status"], "passed")
        self.assertFalse(report["bit_identical"])
        self.assertGreater(report["max_abs_error"], 0)

    def test_a_rule_that_changes_tokens_or_logits_fails(self):
        changed, _, _ = self.baseline_run(FakeModel(flip=2))
        self.assertEqual(changed["status"], "failed")
        self.assertFalse(changed["cases"][0]["token_ids_equal"])
        self.root = self.root / "drift"
        drift, _, _ = self.baseline_run(FakeModel(shift=0.2))
        self.assertEqual(drift["status"], "failed")       # the default tolerance is tight on purpose
        self.assertTrue(drift["cases"][0]["token_ids_equal"])

    def test_only_builds_of_one_compile_profile_can_be_compared(self):
        with self.assertRaisesRegex(ValueError, "share model"):
            self.baseline_run(FakeModel(), options={"reference_profile": "/profiles/other"})
        self.root = self.root / "b"
        base_spec, new_spec = build_spec(), build_spec(["fuse-gate-up"])
        write_model(self.root / "baseline", base_spec)
        write_model(self.root / "candidate", new_spec, config={"batch_size": 1, "max_seq_len": 64, "prefill_chunk_size": 256})
        capabilities = sdk(None, {"baseline": FakeModel(), "candidate": FakeModel()})
        with patch.object(vendor, "_capabilities", return_value=capabilities):
            with self.assertRaisesRegex(ValueError, "different configurations"):
                vendor.validate_against_baseline(new_spec, self.root / "candidate", base_spec, self.root / "baseline", {})
            with self.assertRaisesRegex(ValueError, "without conversion passes"):
                vendor.validate_against_baseline(new_spec, self.root / "candidate", new_spec, self.root / "candidate", {})
            with self.assertRaisesRegex(ValueError, "exact tokens"):
                vendor.validate_against_baseline(new_spec, self.root / "candidate", base_spec, self.root / "baseline",
                                                 {"criterion": "hardware-delta", "max_abs_error": 1, "min_top1_agreement": 1})


def cpu_report(status="passed", criterion="hardware-delta"):
    return {"status": status, "scope": "device-generation", "versions": dict(VERSIONS), "criterion": criterion,
            "validation_board": BOARD, "hardware_delta": {"max_abs_error": 0.3, "top1_agreement": 0.9},
            "cases": [{"reference_token_ids": [[5, 6, 7, 8]], "device_token_ids": [[5, 6, 7, 9]], "max_abs_error": 0.3}]}


def baseline_report(status="passed"):
    return {"status": status, "scope": "device-baseline", "versions": dict(VERSIONS), "validation_board": BOARD,
            "bit_identical": status == "passed", "max_abs_error": 0.0, "cases": []}


class ChainTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.store = Registry(self.root / "registry")
        self.count = 0
        discovery = patch.object(planner, "discover_devices", return_value=Inventory([
            Device("rebellions", "NPU", "0", "uuid-0", "RBLN-CA22")]))
        discovery.start()
        self.addCleanup(discovery.stop)
        runtime = patch.object(planner, "inspect_runtime", return_value=dict(RUNTIME))
        runtime.start()
        self.addCleanup(runtime.stop)

    def publish(self, spec):
        self.count += 1
        stage = self.root / f"stage-{self.count}"
        write_model(stage, spec)
        return self.store.publish(stage, spec, {"entrypoint": "model", "versions": dict(RUNTIME), "details": {},
                                                "validation": {"status": "unverified"}})["artifact_id"]

    def pair(self, baseline_cpu="passed"):
        baseline, candidate = self.publish(build_spec()), self.publish(build_spec(["fuse-gate-up", "decompose-silu"]))
        if baseline_cpu:
            self.store.record_validation(baseline, cpu_report(baseline_cpu))
        return baseline, candidate

    def compare(self, candidate, baseline, report=None, **options):
        with patch.object(service, "run_worker", return_value=report or baseline_report()) as worker:
            result = service.validate_artifact(candidate, registry=self.store.root, baseline_id=baseline, **options)
        return result, worker

    def plan(self, artifact_id):
        config = self.root / "runtime.yaml"
        config.write_text(yaml.safe_dump({"RUNTIMES": {"rebellions": {"artifacts": {MODEL: {
            "registry": str(self.store.root), "id": artifact_id}}}}}))
        return planner.prepare_plan(MODEL, config)

    def test_baseline_comparison_is_recorded_next_to_the_cpu_result_not_over_it(self):
        baseline, candidate = self.pair()
        self.store.record_validation(candidate, cpu_report("failed", "exact"))
        result, worker = self.compare(candidate, baseline, validation={"prompts": ["Hello"], "device": 0})
        operation, request = worker.call_args.args
        self.assertEqual(operation, "validate-baseline")
        self.assertEqual((Path(request["artifact_dir"]).name, Path(request["baseline_dir"]).name), (candidate, baseline))
        self.assertEqual(request["baseline_spec"]["passes"], [])
        stored = self.store.load(candidate)
        self.assertEqual(stored["validation"]["status"], "failed")              # the CPU result is kept
        chained = stored["baseline_validation"]
        self.assertEqual((chained["status"], chained["baseline_id"], chained["artifact_id"]), ("passed", baseline, candidate))
        self.assertEqual(chained["baseline_validation"]["criterion"], "hardware-delta")
        self.assertEqual(chained["baseline_accuracy"]["token_match_rate"], 0.75)
        self.assertEqual(result["baseline_validation"]["status"], "passed")
        self.assertEqual(stored["artifact_id"], candidate)                      # evidence does not change the ID

    def test_a_build_that_matches_a_validated_baseline_can_be_served(self):
        baseline, candidate = self.pair()
        self.store.record_validation(candidate, cpu_report("failed", "exact"))
        with self.assertRaises(UnifiedVLLMError):
            self.plan(candidate)                                                # CPU comparison failed, nothing else yet
        self.compare(candidate, baseline)
        plan = self.plan(candidate)
        self.assertEqual(plan.engines[0].artifact_id, candidate)
        basis = plan.profile.runtimes["rebellions"]["_artifact_basis"]
        self.assertEqual(basis, {"reference": "baseline", "baseline_id": baseline, "baseline_criterion": "hardware-delta",
                                 "bit_identical": True})
        self.assertEqual(self.plan(baseline).profile.runtimes["rebellions"]["_artifact_basis"],
                         {"reference": "cpu", "criterion": "hardware-delta"})

    def test_the_chain_needs_a_passed_comparison_and_a_validated_baseline(self):
        baseline, candidate = self.pair(baseline_cpu=None)
        self.compare(candidate, baseline)
        with self.assertRaisesRegex(UnifiedVLLMError, "기준선 산출물이 CPU 기준"):
            self.plan(candidate)                                                # baseline never compared with the CPU
        self.store.record_validation(baseline, cpu_report("failed"))
        with self.assertRaises(UnifiedVLLMError):
            self.plan(candidate)
        self.store.record_validation(baseline, cpu_report("passed"))
        self.assertEqual(self.plan(candidate).engines[0].artifact_id, candidate)
        self.compare(candidate, baseline, baseline_report("failed"))
        with self.assertRaises(UnifiedVLLMError):
            self.plan(candidate)                                                # a failed rerun withdraws the earlier pass

    def test_only_a_rule_free_build_of_the_same_profile_is_a_baseline(self):
        baseline, candidate = self.pair()
        other_rule = self.publish(build_spec(["decompose-silu"]))
        other_profile = self.publish(build_spec(profile="/profiles/b4"))
        plain = self.publish({**build_spec(), "options": {}})
        for wrong in (other_rule, other_profile, plain):
            with self.subTest(baseline=wrong[:8]), patch.object(service, "run_worker") as worker:
                with self.assertRaises(ConversionError):
                    service.validate_artifact(candidate, registry=self.store.root, baseline_id=wrong)
                worker.assert_not_called()
        with self.assertRaises(ConversionError):
            self.store.record_baseline_validation(candidate, {**baseline_report(), "baseline_id": candidate})
        with self.assertRaises(ConversionError):
            service.validate_artifact(candidate, registry=self.store.root, baseline_id=baseline,
                                      validation={"criterion": "hardware-delta", "max_abs_error": 1, "min_top1_agreement": 1})
        self.assertNotIn("baseline_validation", self.store.load(candidate))

    def test_worker_failure_and_sdk_drift_never_leave_a_pass(self):
        baseline, candidate = self.pair()
        self.compare(candidate, baseline)
        with patch.object(service, "run_worker", side_effect=ConversionError("device stopped")), self.assertRaises(ConversionError):
            service.validate_artifact(candidate, registry=self.store.root, baseline_id=baseline)
        self.assertEqual(self.store.load(candidate)["baseline_validation"]["status"], "failed")
        drifted = {**baseline_report(), "versions": {**VERSIONS, "rebel-compiler": "0.10.3"}}
        result, _ = self.compare(candidate, baseline, drifted)
        self.assertEqual(result["baseline_validation"]["status"], "failed")

    def test_accuracy_of_a_matching_build_is_that_of_its_baseline(self):
        baseline, candidate = self.pair()
        self.compare(candidate, baseline)
        device = Device("rebellions", "NPU", "0", "uuid-0", "RBLN-CA22")
        accuracy = cost.accuracy_from_artifact(self.store.load(candidate), device=device)
        self.assertEqual((accuracy["source"], accuracy["token_match_rate"], accuracy["via_baseline"]),
                         ("artifact-validation", 0.75, baseline))
        elsewhere = cost.accuracy_from_artifact(self.store.load(candidate), device=Device("rebellions", "NPU", "1", "uuid-1", "RBLN-CA22"))
        self.assertEqual(elsewhere["source"], "unmeasured")
        self.compare(candidate, baseline, baseline_report("failed"))
        self.assertEqual(cost.accuracy_from_artifact(self.store.load(candidate))["source"], "unmeasured")

    def test_the_command_reports_the_baseline_result(self):
        for status, code in (("passed", 0), ("failed", 1)):
            result = {"validation": {"status": "unverified"}, "baseline_validation": {"status": status}}
            with self.subTest(status), patch.object(cli, "validate_artifact", return_value=result) as validate, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["validate-artifact", "--id", "a" * 64, "--registry", "r", "--baseline-id", "b" * 64]), code)
            self.assertEqual(validate.call_args.kwargs["baseline_id"], "b" * 64)


if __name__ == "__main__":
    unittest.main()
