"""Whole-model builds from a recorded compile profile: the rule-free baseline and rule variants.

No compiler or accelerator runs here. The reference profile, the export and its evidence are
written by hand in the formats the real export produces.
"""

from contextlib import redirect_stderr
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from hetero_runtime.conversion import profiled_build, service, vendor
from hetero_runtime.conversion.registry import sha256_file
from hetero_runtime.conversion.spec import ConversionError, validate_spec

MODEL = "Qwen/Qwen3-0.6B"
REVISION = "c" * 40
PASSES = ["fuse-gate-up", "decompose-silu"]
VERSIONS = {"rebel-compiler": "0.10.1", "optimum-rbln": "0.10.1", "vllm-rbln": "0.10.1",
            "transformers": "4.57.6", "torch": "2.9.0"}
LAYERS = [f"model.layers.{i}.mlp" for i in range(28)]


def compile_request(batch=1, sizes=(1,)):
    return {"batch_size": batch, "decoder_batch_sizes": list(sizes), "max_seq_len": 16384, "tensor_parallel_size": 1,
            "npu": "RBLN-CA22", "create_runtimes": False, "kvcache_partition_len": 4096, "kvcache_block_size": 4096,
            "kvcache_num_blocks": 0, "prefill_chunk_size": 128}


def effective_config(batch=1, sizes=(1,)):
    program = lambda name, shape: {"compiled_model_name": name, "npu": "RBLN-CA22", "tensor_parallel_size": 1,
                                   "input_info": [["input_ids", shape, "int64"]]}
    return {"cls_name": "RBLNQwen3ForCausalLMConfig", "dtype": "float32", "batch_size": batch,
            "decoder_batch_sizes": sorted(sizes, reverse=True), "max_seq_len": 16384, "prefill_chunk_size": 128,
            "phases": ["prefill", "decode"],
            "_compile_cfgs": [program("prefill", [1, 128]), *[program(f"decoder_batch_{n}", [n, 1]) for n in sizes]]}


class ProfiledBuildTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.stage = Path(directory.name)
        self.reference = self.stage / "reference"
        self.spec = {"schema_version": 1, "kind": "llm", "backend": "rbln-optimum", "target": "CA22",
                     "model": MODEL, "revision": REVISION, "passes": PASSES,
                     "dtype": "float32", "shapes": {"batch_size": 1, "max_seq_len": 16384},
                     "options": {"reference_profile": str(self.reference)}}

    def write_reference(self, batch=1, sizes=(1,)):
        self.reference.mkdir(exist_ok=True)
        plan = {"model": MODEL, "revision": REVISION, "dtype": "float32",
                "output": str(self.reference), "rbln_config": compile_request(batch, sizes)}
        for name, value in (("compile-plan.json", plan), ("rbln_config.json", effective_config(batch, sizes)),
                            ("versions.json", VERSIONS)):
            (self.reference / name).write_text(json.dumps(value))
        return plan

    def test_a_reference_profile_allows_the_baseline_rule_subsets_and_larger_batches(self):
        self.assertEqual(validate_spec(self.spec), self.spec)
        for change in ({"passes": []}, {"passes": ["decompose-silu"]}, {"passes": ["fuse-gate-up"]},
                       {"shapes": {"batch_size": 4, "max_seq_len": 16384}}):
            with self.subTest(change=change):
                self.assertEqual(validate_spec({**self.spec, **change})["passes"], change.get("passes", self.spec["passes"]))
        for change in ({"revision": "main"}, {"options": {}}, {"options": {"reference_profile": "relative/path"}},
                       {"passes": ["unknown-pass"]}, {"passes": ["decompose-silu", "decompose-silu"]},
                       {"options": {"reference_profile": str(self.reference), "attn_impl": "eager"}}):
            with self.subTest(change=change), self.assertRaises(ConversionError):
                validate_spec({**self.spec, **change})
        # Without a profile the plain vendor export keeps its limits.
        plain = {**self.spec, "passes": [], "options": {}}
        self.assertEqual(validate_spec(plain)["options"], {})
        with self.assertRaises(ConversionError):
            validate_spec({**plain, "shapes": {"batch_size": 4, "max_seq_len": 16384}})

    def test_reference_profiles_are_checked_structurally_not_pinned_to_one_build(self):
        self.write_reference()
        plan, config, versions = profiled_build.reference_profile(self.reference)
        self.assertEqual(profiled_build.program_names(config), ["prefill.rbln", "decoder_batch_1.rbln"])
        self.write_reference(batch=4, sizes=(1, 2, 4))
        _, config, _ = profiled_build.reference_profile(self.reference)
        self.assertEqual(profiled_build.program_names(config),
                         ["prefill.rbln", "decoder_batch_1.rbln", "decoder_batch_2.rbln", "decoder_batch_4.rbln"])
        broken = effective_config(4, (1, 2, 4))
        for change in ({"batch_size": 2}, {"dtype": "float16"}, {"_compile_cfgs": broken["_compile_cfgs"][:2]}):
            (self.reference / "rbln_config.json").write_text(json.dumps({**broken, **change}))
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                profiled_build.reference_profile(self.reference)
        self.write_reference()
        request = compile_request()
        for change in ({"tensor_parallel_size": 2}, {"npu": "RBLN-CA12"}, {"create_runtimes": True}):
            plan["rbln_config"] = {**request, **change}
            (self.reference / "compile-plan.json").write_text(json.dumps(plan))
            with self.subTest(change=change), self.assertRaises(ValueError):
                profiled_build.reference_profile(self.reference)

    def test_compile_exports_the_requested_variant_after_checking_the_profile(self):
        self.write_reference()
        for passes in (PASSES, ["decompose-silu"], []):
            spec = {**self.spec, "passes": passes}
            with self.subTest(passes=passes), patch.object(profiled_build, "compile_full") as export, \
                    patch.object(vendor, "describe_profiled_build") as describe:
                result = vendor.compile_model(spec, self.stage)
                export.assert_called_once_with(str(self.reference), self.stage / "model", passes)
                describe.assert_called_once_with(spec, self.stage / "model")
                self.assertIs(result, describe.return_value)
        # A specification that does not describe the profile fails before anything is compiled.
        for change in ({"shapes": {"batch_size": 4, "max_seq_len": 16384}}, {"revision": "0" * 40}):
            with self.subTest(change=change), patch.object(profiled_build, "compile_full") as export:
                with self.assertRaisesRegex(ValueError, "differs from its reference profile"):
                    vendor.compile_model({**self.spec, **change}, self.stage)
                export.assert_not_called()

    def exported(self, passes):
        """A bundle as compile_full leaves it, with consistent evidence."""
        plan = self.write_reference()
        model = self.stage / f"model-{len(passes)}"
        model.mkdir()
        for filename, value in (("compile-plan.json", plan), ("rbln_config.json", effective_config()),
                                ("versions.json", VERSIONS), ("tokenizer_config.json", {}),
                                ("config.json", {"num_hidden_layers": 28})):
            (model / filename).write_text(json.dumps(value))
        programs = {}
        for name in ("prefill.rbln", "decoder_batch_1.rbln"):
            (model / name).write_bytes(f"mock {name}".encode())
            programs[name] = sha256_file(model / name)
        evidence = {"compile_complete": True, "variant": "rewritten" if passes else "original", "model": MODEL,
                    "revision": REVISION, "passes": passes, "reference_profile": str(self.reference),
                    "rbln_config_equal_to_reference": True, "programs": programs, "compile_seconds": 90.0,
                    "observed_projection": "gate_up_proj" if "fuse-gate-up" in passes else "gate_proj",
                    "compile_time_calls_by_module_and_sequence_length": {k: {"1": 1, "128": 1} for k in LAYERS},
                    "cpu_last_position_logits": {"atol": 1e-4, "rtol": 1e-4, "cases": [
                        {"prompt": p, "allclose": True, "max_abs_error": 1e-5, "original_next_id": 100, "candidate_next_id": 100}
                        for p in profiled_build.PROMPTS]}}
        if passes:
            graph = b"mock rewritten FX graph"
            (model / "first-mlp-after.txt").write_bytes(graph)
            evidence["rewrite"] = {"modules": LAYERS, "module_class": "Qwen3MLP",
                                   "pass_counts": dict.fromkeys(passes, len(LAYERS)),
                                   "graph_sha256": dict.fromkeys(LAYERS, hashlib.sha256(graph).hexdigest())}
        (model / profiled_build.EVIDENCE_FILE).write_text(json.dumps(evidence))
        return model, evidence

    def test_adoption_checks_evidence_and_binaries_and_starts_unverified(self):
        for passes in (PASSES, ["decompose-silu"], []):
            spec = {**self.spec, "passes": passes}
            model, evidence = self.exported(passes)
            path = model / profiled_build.EVIDENCE_FILE
            with self.subTest(passes=passes), patch.object(vendor, "installed_versions", return_value=VERSIONS):
                result = vendor.describe_profiled_build(spec, model)
                self.assertEqual(result["validation"], {"status": "unverified", "scope": "none"})
                self.assertEqual(result["details"]["custom_passes_applied"], passes)
                self.assertEqual(json.loads((model / "conversion_source.json").read_text())["spec"], spec)
                path.write_text(json.dumps({**evidence, "compile_complete": False}))
                with self.assertRaisesRegex(ValueError, "Completed"):
                    vendor.describe_profiled_build(spec, model)
                # One MLP that the vendor export never traced in the decode shape.
                calls = dict(evidence["compile_time_calls_by_module_and_sequence_length"], **{LAYERS[3]: {"128": 1}})
                path.write_text(json.dumps({**evidence, "compile_time_calls_by_module_and_sequence_length": calls}))
                with self.assertRaisesRegex(ValueError, "every MLP"):
                    vendor.describe_profiled_build(spec, model)
                path.write_text(json.dumps(evidence))
                (model / "prefill.rbln").write_bytes(b"different")
                with self.assertRaisesRegex(ValueError, "programs differ"):
                    vendor.describe_profiled_build(spec, model)

    def test_an_original_build_must_not_carry_rewritten_modules_and_a_variant_must_carry_all(self):
        model, evidence = self.exported([])
        (model / profiled_build.EVIDENCE_FILE).write_text(json.dumps({**evidence, "rewrite": {"modules": LAYERS}}))
        with patch.object(vendor, "installed_versions", return_value=VERSIONS), \
                self.assertRaisesRegex(ValueError, "without passes"):
            vendor.describe_profiled_build({**self.spec, "passes": []}, model)
        model, evidence = self.exported(["fuse-gate-up"])
        partial = {**evidence["rewrite"], "pass_counts": {"fuse-gate-up": 27}}
        (model / profiled_build.EVIDENCE_FILE).write_text(json.dumps({**evidence, "rewrite": partial}))
        with patch.object(vendor, "installed_versions", return_value=VERSIONS), \
                self.assertRaisesRegex(ValueError, "every requested pass"):
            vendor.describe_profiled_build({**self.spec, "passes": ["fuse-gate-up"]}, model)

    def test_evidence_summary_says_which_rules_reached_the_compiler(self):
        model, _ = self.exported(PASSES)
        summary = profiled_build.evidence_summary(model)
        self.assertEqual((summary["variant"], summary["passes"], summary["modules"], summary["rewritten_modules"]),
                         ("rewritten", PASSES, 28, 28))
        self.assertEqual(summary["pass_counts"], {"fuse-gate-up": 28, "decompose-silu": 28})
        self.assertEqual((summary["traced_sequence_lengths"], summary["modules_traced_at_every_length"]), ([1, 128], 28))
        self.assertEqual((summary["observed_projection"], summary["distinct_graphs"]), ("gate_up_proj", 1))
        self.assertTrue(summary["cpu_equivalence"]["all_close"])
        original, _ = self.exported([])
        plain = profiled_build.evidence_summary(original)
        self.assertEqual((plain["variant"], plain["rewritten_modules"], plain["observed_projection"]), ("original", 0, "gate_proj"))
        self.assertIsNone(profiled_build.evidence_summary(self.stage))

    def test_a_compiled_variant_is_published_with_its_conversion_evidence(self):
        self.write_reference()
        spec = {**self.spec, "passes": ["decompose-silu"]}
        model, _ = self.exported(spec["passes"])

        def worker(operation, request, **options):
            shutil.copytree(model, Path(request["output_dir"]) / "model")
            return {"entrypoint": "model", "versions": VERSIONS, "validation": {"status": "unverified", "scope": "none"},
                    "details": {}}
        with patch.object(service, "run_worker", side_effect=worker):
            manifest = service.compile_model(spec, registry=self.stage / "registry")
        self.assertEqual(manifest["conversion_evidence"]["pass_counts"], {"decompose-silu": 28})
        stored = service.Registry(self.stage / "registry").load(manifest["artifact_id"])
        self.assertEqual(stored["conversion_evidence"], manifest["conversion_evidence"])


class ReferenceToolTests(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "tools" / "make_ca22_reference.py"
        spec = importlib.util.spec_from_file_location("make_ca22_reference", path)
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)

    def arguments(self, *extra):
        return self.tool.arguments(["--model", MODEL, "--revision", REVISION, "--out", "/new/reference", *extra])

    def test_the_request_is_one_that_profiled_builds_accept(self):
        plan = self.tool.compile_plan(self.arguments("--batch-size", "6", "--max-seq-len", "16384"))
        self.assertEqual(plan["rbln_config"]["decoder_batch_sizes"], [1, 2, 4, 6])
        self.assertEqual({**plan["rbln_config"], "decoder_batch_sizes": [1], "batch_size": 1}, compile_request())
        self.assertEqual(set(self.tool.PACKAGES), set(profiled_build.VERSIONED))
        chosen = self.tool.compile_plan(self.arguments("--batch-size", "4", "--decoder-batches", "2"))
        self.assertEqual(chosen["rbln_config"]["decoder_batch_sizes"], [2, 4])

    def test_requests_that_could_not_be_repeated_are_rejected(self):
        for extra in (("--revision", "main"), ("--batch-size", "0"), ("--max-seq-len", "4096"), ("--max-seq-len", "10000")):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.arguments(*extra)
        with self.assertRaises(SystemExit):
            self.tool.compile_plan(self.arguments("--batch-size", "2", "--decoder-batches", "1,4"))


if __name__ == "__main__":
    unittest.main()
