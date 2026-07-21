from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import yaml


_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class ConfigurationError(ValueError):
    """Raised when a requested training job is unsafe or invalid."""


@dataclass(slots=True)
class TrainingConfig:
    model_name_or_path: str
    dataset: str
    template: str
    output_name: str
    stage: Literal["sft", "pt", "dpo", "kto", "orpo"] = "sft"
    finetuning_type: Literal["lora", "freeze", "full"] = "lora"
    quantization_bit: Literal[4, 8] | None = 4
    learning_rate: float = 2e-4
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    cutoff_len: int = 2048
    lora_rank: int = 16
    lora_alpha: int = 32
    val_size: float = 0.1
    logging_steps: int = 5
    save_steps: int = 250
    bf16: bool = True
    trust_remote_code: bool = False

    def validate(self) -> None:
        segments = self.model_name_or_path.split("/")
        if (
            not _MODEL_ID.fullmatch(self.model_name_or_path)
            or any(segment.endswith((".", "-")) for segment in segments)
            or any(".." in segment or "--" in segment for segment in segments)
        ):
            raise ConfigurationError("Model must be a valid Hugging Face repository ID.")
        for label, value in (
            ("dataset", self.dataset),
            ("template", self.template),
            ("output_name", self.output_name),
        ):
            if not _SAFE_NAME.fullmatch(value):
                raise ConfigurationError(f"{label} contains unsupported characters.")
        if not 1e-7 <= self.learning_rate <= 1e-2:
            raise ConfigurationError("Learning rate must be between 1e-7 and 1e-2.")
        if not 0.01 <= self.num_train_epochs <= 100:
            raise ConfigurationError("Epoch count must be between 0.01 and 100.")
        if not 1 <= self.per_device_train_batch_size <= 128:
            raise ConfigurationError("Batch size must be between 1 and 128.")
        if not 1 <= self.gradient_accumulation_steps <= 1024:
            raise ConfigurationError("Gradient accumulation must be between 1 and 1024.")
        if not 128 <= self.cutoff_len <= 131072:
            raise ConfigurationError("Cutoff length must be between 128 and 131072.")
        if not 1 <= self.lora_rank <= 1024:
            raise ConfigurationError("LoRA rank must be between 1 and 1024.")
        if not 0 <= self.val_size < 1:
            raise ConfigurationError("Validation split must be at least 0 and below 1.")

    def to_llamafactory(self, *, dataset_dir: Path, output_dir: Path) -> dict[str, Any]:
        self.validate()
        config: dict[str, Any] = {
            "model_name_or_path": self.model_name_or_path,
            "trust_remote_code": self.trust_remote_code,
            "stage": "dpo" if self.stage == "orpo" else self.stage,
            "do_train": True,
            "finetuning_type": self.finetuning_type,
            "dataset": self.dataset,
            "dataset_dir": str(dataset_dir.resolve()),
            "template": self.template,
            "cutoff_len": self.cutoff_len,
            "output_dir": str(output_dir.resolve()),
            "overwrite_output_dir": False,
            "plot_loss": True,
            "logging_steps": self.logging_steps,
            "save_steps": self.save_steps,
            "save_only_model": False,
            "report_to": "none",
            "per_device_train_batch_size": self.per_device_train_batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "learning_rate": self.learning_rate,
            "num_train_epochs": self.num_train_epochs,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.1,
            "bf16": self.bf16,
            "fp16": not self.bf16,
            "ddp_timeout": 180000000,
        }
        if self.stage == "orpo":
            config["pref_loss"] = "orpo"
        if self.finetuning_type == "lora":
            config.update(
                lora_target="all",
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
            )
            if self.quantization_bit:
                config.update(
                    quantization_bit=self.quantization_bit,
                    quantization_method="bnb",
                )
        if self.val_size:
            config.update(
                val_size=self.val_size,
                per_device_eval_batch_size=1,
                eval_strategy="steps",
                eval_steps=max(self.logging_steps * 10, 50),
            )
        return config

    def public_dict(self) -> dict[str, Any]:
        return asdict(self)


def write_training_yaml(config: TrainingConfig, *, dataset_dir: Path, output_dir: Path, path: Path) -> Path:
    payload = config.to_llamafactory(dataset_dir=dataset_dir, output_dir=output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)
    return path
