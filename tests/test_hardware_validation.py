"""How far a board may differ from the CPU model: the hardware-delta criterion.

The board and the SDK are fakes: small deterministic "models" whose logits can be offset, driven
through the real comparison code with real torch tensors.
"""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:  # the control environment has no torch; the comparison tests are skipped there
    torch = None

from hetero_runtime.conversion import vendor

MODEL = "Qwen/Qwen3-0.6B"
COMMIT = "c" * 40
VERSIONS = {"rebel-compiler": "0.10.1", "optimum-rbln": "0.10.1", "torch": "2.9.0", "transformers": "4.57.6"}
BOARD = {"source": "driver-uuid", "vendor": "rebellions", "identifier": "uuid-0", "device_index": 0, "target": "RBLN-CA22"}
VOCAB = 12


def build_spec(batch=1):
    return {"schema_version": 1, "kind": "llm", "backend": "rbln-optimum", "model": MODEL, "revision": COMMIT,
            "target": "CA22", "dtype": "float32", "shapes": {"batch_size": batch, "max_seq_len": 64},
            "passes": [], "options": {} if batch == 1 else {"reference_profile": "/profiles/reference"}}


def write_model(directory, spec):
    model = Path(directory) / "model"
    model.mkdir(parents=True)
    (model / "rbln_config.json").write_text(json.dumps(spec["shapes"]))
    (model / "tokenizer_config.json").write_text("{}")
    (model / "prefill.rbln").write_bytes(b"inert program")
    (model / vendor._SOURCE_FILE).write_text(json.dumps({"schema_version": 1, "spec": spec, "resolved_revision": COMMIT,
                                                         "versions": VERSIONS}))


class Tokenizer:
    pad_token_id, eos_token_id, bos_token_id, eos_token = 0, None, None, None

    def encode(self, prompt):
        return [1 + (ord(char) % (VOCAB - 1)) for char in prompt]

    def __call__(self, prompt, **_):
        return {"input_ids": torch.tensor([self.encode(prompt)])}


class FakeModel:
    """Greedy generation over a fixed score table. ``shift`` moves every logit (hardware noise);
    ``flip`` makes one position prefer another token.
    """

    def __init__(self, shift=0.0, flip=None):
        self.shift, self.flip, self.calls = shift, flip, 0

    def to(self, device):
        return self

    def eval(self):
        return self

    def scores(self, sequences, step):
        generator = torch.Generator().manual_seed(7)
        table = torch.randn(64, VOCAB, generator=generator) * 3
        rows = table[(sequences.sum(dim=-1) % 64).long()].clone()
        rows = rows + self.shift * torch.linspace(-1, 1, VOCAB)
        if self.flip is not None and step == self.flip:
            rows[:, (rows.argmax(dim=-1) + 1) % VOCAB] += 50.0
        return rows

    def generate(self, input_ids, attention_mask, generation_config, logits_processor=None, **options):
        assert options == {"use_model_defaults": False, "do_sample": False, "num_beams": 1}, options
        self.calls += 1
        sequences, raw = input_ids.clone(), []
        for step in range(generation_config.max_new_tokens):
            logits = self.scores(sequences, step)
            raw.append(logits)
            processed = logits.clone()
            for processor in logits_processor or []:
                processed = processor(sequences, processed)
            sequences = torch.cat([sequences, processed.argmax(dim=-1, keepdim=True)], dim=-1)
        return SimpleNamespace(sequences=sequences, logits=tuple(raw))


def sdk(cpu, boards):
    """(versions, torch, transformers, optimum) as vendor._capabilities returns them."""
    def load_board(path, **options):
        return boards[Path(path).parent.name]
    transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: Tokenizer()),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=lambda *a, **k: cpu),
        GenerationConfig=lambda **options: SimpleNamespace(**options),
        LogitsProcessor=object, LogitsProcessorList=list)
    optimum = SimpleNamespace(RBLNAutoModelForCausalLM=SimpleNamespace(from_pretrained=load_board))
    return dict(VERSIONS), torch, transformers, optimum


@unittest.skipIf(torch is None, "torch is not installed in this environment")
class HardwareDeltaTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for target, value in (("_device_target", "RBLN-CA22"), ("_validation_board", BOARD)):
            patcher = patch.object(vendor, target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def hardware(self, board, request):
        spec = build_spec()
        write_model(self.root / "artifact", spec)
        capabilities = sdk(cpu=FakeModel(), boards={"artifact": board})
        with patch.object(vendor, "_capabilities", return_value=capabilities):
            return vendor.validate_model(spec, self.root / "artifact", request)

    def test_hardware_delta_compares_every_position_on_the_cpu_prefix(self):
        request = {"prompts": ["Hello", "Seoul"], "max_new_tokens": 6, "criterion": "hardware-delta",
                   "max_abs_error": 0.5, "min_top1_agreement": 0.9}
        report = self.hardware(FakeModel(shift=0.02), request)
        self.assertEqual((report["status"], report["scope"], report["criterion"]), ("passed", "device-generation", "hardware-delta"))
        self.assertEqual(report["limits"], {"max_abs_error": 0.5, "min_top1_agreement": 0.9})
        delta = report["hardware_delta"]
        self.assertEqual(delta["positions"], 12)
        self.assertAlmostEqual(delta["max_abs_error"], 0.02, places=5)
        self.assertEqual(delta["top1_agreement"], 1.0)
        case = report["cases"][0]
        self.assertEqual(case["teacher_forced"]["positions"], 6)
        self.assertEqual(len(case["teacher_forced"]["step_max_abs_error"]), 6)
        self.assertEqual(report["validation_board"], BOARD)
        json.dumps(report, allow_nan=False)

    def test_the_declared_limits_decide(self):
        base = {"prompts": ["Hello"], "max_new_tokens": 6}
        tight = self.hardware(FakeModel(shift=0.2), {**base, "criterion": "hardware-delta", "max_abs_error": 0.1, "min_top1_agreement": 0.5})
        self.assertEqual(tight["status"], "failed")
        self.assertAlmostEqual(tight["hardware_delta"]["max_abs_error"], 0.2, places=5)   # still measured and recorded

    def test_one_early_difference_does_not_hide_the_later_positions(self):
        request = {"prompts": ["Hello"], "max_new_tokens": 6, "criterion": "hardware-delta",
                   "max_abs_error": 100.0, "min_top1_agreement": 0.9}
        report = self.hardware(FakeModel(flip=1), request)
        forced = report["cases"][0]["teacher_forced"]
        self.assertEqual((forced["positions"], forced["top1_matches"]), (6, 5))   # only the flipped position differs
        self.assertFalse(report["cases"][0]["token_ids_equal"])                   # free running diverges from there on
        self.assertEqual(report["status"], "failed")                              # 5/6 < 0.9
        self.assertLess(report["hardware_delta"]["free_running_token_match_rate"], 1.0)
        relaxed = self.hardware_again(FakeModel(flip=1), {**request, "min_top1_agreement": 0.8})
        self.assertEqual(relaxed["status"], "passed")

    def hardware_again(self, board, request):
        self.root = self.root / "again"
        return self.hardware(board, request)

    def test_a_multi_batch_build_is_driven_at_its_compiled_batch(self):
        spec = build_spec(batch=4)
        write_model(self.root / "artifact", spec)
        board = FakeModel(shift=0.02)
        request = {"prompts": ["Hello", "Seoul"], "max_new_tokens": 5, "criterion": "hardware-delta",
                   "max_abs_error": 0.5, "min_top1_agreement": 0.9}
        with patch.object(vendor, "_capabilities", return_value=sdk(FakeModel(), {"artifact": board})):
            report = vendor.validate_model(spec, self.root / "artifact", request)
            with self.assertRaisesRegex(ValueError, "batch_size=1"):
                vendor.validate_model(spec, self.root / "artifact", {"prompts": ["Hello"]})
        self.assertEqual((report["status"], report["decoder_batches"]), ("passed", [4]))
        self.assertEqual(report["hardware_delta"]["positions"], 20)  # one group of 4 rows x 5 tokens
        self.assertEqual(len(report["cases"][0]["reference_token_ids"]), 4)

    def test_prompts_are_grouped_to_the_batch_and_cut_to_one_length(self):
        prompts = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
        self.assertEqual(vendor._input_groups(prompts, 1), [[[1, 2, 3]], [[4, 5]], [[6, 7, 8, 9]]])
        self.assertEqual(vendor._input_groups(prompts, 2), [[[1, 2], [4, 5]], [[6, 7, 8], [1, 2, 3]]])

    def test_limits_are_required_and_belong_to_the_criterion(self):
        for request in ({"criterion": "hardware-delta"}, {"criterion": "hardware-delta", "max_abs_error": 1.0},
                        {"criterion": "hardware-delta", "max_abs_error": 1.0, "min_top1_agreement": 1.5},
                        {"criterion": "other"}, {"max_abs_error": 1.0}):
            with self.subTest(request=request), self.assertRaises(ValueError):
                vendor._validation_request(request)
        self.assertEqual(vendor._validation_request({})["criterion"], "exact")


if __name__ == "__main__":
    unittest.main()
