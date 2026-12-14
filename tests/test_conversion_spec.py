"""The build specification rejects unsupported requests before any compiler starts."""

import json
from pathlib import Path
import tempfile
import unittest

from hetero_runtime.conversion.spec import ConversionError, canonical_json, read_json, validate_spec

SUBGRAPH = {"schema_version": 1, "kind": "subgraph", "backend": "torch-silu", "model": "builtin:silu-and-mul",
            "revision": "1", "target": "cpu", "dtype": "float32", "shapes": {"input": [1, 16, 256]},
            "passes": ["decompose-silu-mul"]}
MODEL = {"schema_version": 1, "kind": "llm", "backend": "rbln-optimum", "model": "Qwen/Qwen3-0.6B",
         "revision": "main", "target": "CA22", "dtype": "float32",
         "shapes": {"batch_size": 1, "max_seq_len": 4096}, "options": {"tensor_parallel_size": 1}}


class BuildSpecTests(unittest.TestCase):
    def rejects(self, base, **changes):
        with self.subTest(**changes), self.assertRaises(ConversionError):
            validate_spec({**base, **changes})

    def test_defaults_are_filled_without_changing_the_input(self):
        original = dict(SUBGRAPH)
        self.assertEqual(validate_spec(original)["options"], {})
        self.assertNotIn("options", original)
        self.assertEqual(validate_spec(MODEL)["passes"], [])

    def test_missing_unknown_and_mistyped_keys_are_rejected(self):
        for key in ("schema_version", "model", "shapes"):
            with self.subTest(missing=key), self.assertRaises(ConversionError):
                validate_spec({name: value for name, value in SUBGRAPH.items() if name != key})
        for change in ({"extra": 1}, {"schema_version": True}, {"schema_version": 2}, {"model": " "},
                       {"passes": "decompose-silu-mul"}, {"options": []}, {"backend": "unknown"}):
            self.rejects(SUBGRAPH, **change)
        with self.assertRaises(ConversionError):
            validate_spec([])

    def test_subgraph_limits(self):
        for change in ({"target": "CA22"}, {"dtype": "int8"}, {"passes": ["unknown"]}, {"shapes": {"input": [1, 3]}},
                       {"shapes": {"input": [0, 2]}}, {"shapes": {"x": [2]}}, {"options": {"device": 0}}):
            self.rejects(SUBGRAPH, **change)
        validate_spec({**SUBGRAPH, "backend": "rbln-silu", "target": "CA22", "options": {"device": 0}})

    def test_whole_model_limits(self):
        for change in ({"target": "MLA100"}, {"dtype": "float16"}, {"passes": ["decompose-silu-mul"]},
                       {"shapes": {"batch_size": 2, "max_seq_len": 4096}}, {"shapes": {"batch_size": 1}},
                       {"options": {"tensor_parallel_size": 2}}, {"options": {"unknown": 1}}):
            self.rejects(MODEL, **change)

    def test_files_with_duplicate_keys_or_nonfinite_numbers_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "spec.json"
            path.write_text(json.dumps(SUBGRAPH), encoding="utf-8")
            self.assertEqual(validate_spec(path)["backend"], "torch-silu")
            for text in ('{"a": 1, "a": 2}', '{"a": NaN}', "{"):
                path.write_text(text, encoding="utf-8")
                with self.subTest(text=text), self.assertRaises(ConversionError):
                    read_json(path)

    def test_canonical_json_is_independent_of_key_order(self):
        self.assertEqual(canonical_json({"b": 1, "a": "한"}), canonical_json({"a": "한", "b": 1}))


if __name__ == "__main__":
    unittest.main()
