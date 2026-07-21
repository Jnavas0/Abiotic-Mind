from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import yaml

from abiotic_mind.config import ConfigurationError, TrainingConfig, write_training_yaml


class TrainingConfigTests(TestCase):
    def test_generates_safe_qlora_configuration(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = TrainingConfig(
                model_name_or_path="Qwen/Qwen2.5-7B-Instruct",
                dataset="support_v2",
                template="qwen",
                output_name="support-model",
            )
            path = write_training_yaml(config, dataset_dir=root / "datasets", output_dir=root / "output", path=root / "run.yaml")
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["stage"], "sft")
            self.assertEqual(payload["quantization_bit"], 4)
            self.assertEqual(payload["quantization_method"], "bnb")
            self.assertEqual(payload["lora_target"], "all")
            self.assertEqual(payload["report_to"], "none")

    def test_rejects_shell_characters(self) -> None:
        config = TrainingConfig(model_name_or_path="Qwen/model;rm", dataset="data", template="qwen", output_name="run")
        with self.assertRaises(ConfigurationError):
            config.validate()

    def test_rejects_local_path_traversal_as_model_id(self) -> None:
        config = TrainingConfig(
            model_name_or_path="owner/../../etc",
            dataset="training",
            template="qwen",
            output_name="adapter",
        )
        with self.assertRaises(ConfigurationError):
            config.validate()

    def test_maps_orpo_to_llamafactory_preference_loss(self) -> None:
        config = TrainingConfig(
            model_name_or_path="Qwen/Qwen3-0.6B",
            dataset="preferences",
            template="qwen3",
            output_name="orpo-adapter",
            stage="orpo",
            bf16=False,
        )
        payload = config.to_llamafactory(dataset_dir=Path("data"), output_dir=Path("output"))
        self.assertEqual(payload["stage"], "dpo")
        self.assertEqual(payload["pref_loss"], "orpo")
        self.assertTrue(payload["fp16"])
        self.assertFalse(payload["bf16"])
