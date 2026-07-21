import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from abiotic_mind.datasets import DatasetError, dataset_definition, detect_format, inspect_dataset, validate_and_register


class DatasetTests(TestCase):
    def test_detects_supported_formats(self) -> None:
        self.assertEqual(detect_format([{"instruction": "Hi", "output": "Hello"}]), "alpaca")
        self.assertEqual(detect_format([{"messages": [{"role": "user", "content": "Hi"}]}]), "openai")
        self.assertEqual(detect_format([{"conversations": [{"from": "human", "value": "Hi"}]}]), "sharegpt")
        self.assertEqual(detect_format([{"text": "Raw pretraining text"}]), "pretrain")
        self.assertEqual(
            detect_format(
                [
                    {
                        "conversations": [{"from": "human", "value": "Hi"}],
                        "chosen": {"from": "gpt", "value": "Hello"},
                        "rejected": {"from": "gpt", "value": "No"},
                    }
                ]
            ),
            "sharegpt_preference",
        )
        self.assertEqual(
            detect_format([{"messages": [{"role": "user", "content": "Hi"}], "label": True}]),
            "openai_kto",
        )

    def test_preference_definition_enables_ranking(self) -> None:
        definition = dataset_definition("preferences.jsonl", "sharegpt_preference")
        self.assertTrue(definition["ranking"])
        self.assertEqual(definition["columns"]["chosen"], "chosen")

    def test_registers_alpaca_dataset(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.json"
            source.write_text(json.dumps([{"instruction": "Hi", "input": "", "output": "Hello"}]), encoding="utf-8")
            summary = validate_and_register(source, name="hello-set", dataset_dir=root / "datasets")
            self.assertEqual(summary.rows, 1)
            info = json.loads((root / "datasets" / "dataset_info.json").read_text(encoding="utf-8"))
            self.assertIn("hello-set", info)

    def test_rejects_unknown_schema(self) -> None:
        with self.assertRaises(DatasetError):
            detect_format([{"question": "Hi", "answer": "Hello"}])

    def test_database_sample_is_bounded_for_large_rows(self) -> None:
        with TemporaryDirectory() as directory:
            source = Path(directory) / "large.jsonl"
            source.write_text(
                json.dumps({"instruction": "Summarize", "output": "x" * 40_000}) + "\n",
                encoding="utf-8",
            )
            summary = inspect_dataset(source)
            self.assertTrue(summary.sample["_sample_truncated"])
            self.assertLess(len(json.dumps(summary.sample).encode("utf-8")), 16 * 1024)
