from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


SafeName = str


def _bounded_json(value: dict[str, Any], label: str, *, limit: int = 65_536) -> dict[str, Any]:
    try:
        size = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{label} must be valid JSON") from exc
    if size > limit:
        raise ValueError(f"{label} must be at most {limit} bytes")
    return value


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=12, max_length=200)
    display_name: str = Field(min_length=1, max_length=100)
    organization_name: str = Field(min_length=1, max_length=100)

    @field_validator("password")
    @classmethod
    def password_strength(cls, value: str) -> str:
        classes = sum((any(c.islower() for c in value), any(c.isupper() for c in value), any(c.isdigit() for c in value)))
        if classes < 2:
            raise ValueError("password must combine at least two of lowercase, uppercase, and digits")
        return value


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=200)
    organization_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class GoogleAuthRequest(BaseModel):
    credential: str = Field(min_length=100, max_length=10_000)
    organization_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    organization_name: str | None = Field(default=None, min_length=1, max_length=100)


class EmailRequest(BaseModel):
    email: EmailStr


class VerifyTokenRequest(BaseModel):
    token: str = Field(min_length=20, max_length=300)


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=20, max_length=300)
    password: str = Field(min_length=12, max_length=200)

    @field_validator("password")
    @classmethod
    def password_strength(cls, value: str) -> str:
        classes = sum((any(c.islower() for c in value), any(c.isupper() for c in value), any(c.isdigit() for c in value)))
        if classes < 2:
            raise ValueError("password must combine at least two of lowercase, uppercase, and digits")
        return value


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    verification_required: bool = False


class ProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class CredentialRequest(BaseModel):
    token: str = Field(min_length=8, max_length=500)


class AgentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=100)


class AgentHeartbeat(BaseModel):
    version: str = Field(max_length=32)
    capabilities: dict[str, Any] = Field(default_factory=dict)

    @field_validator("capabilities")
    @classmethod
    def capabilities_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_json(value, "capabilities")


class TrainingRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9 ._-]*$")
    project_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    dataset_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    model_name_or_path: str = Field(
        min_length=3,
        max_length=193,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$",
    )
    runner_kind: Literal["local", "cloud"]
    agent_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")
    template: str = Field(default="qwen", min_length=1, max_length=100, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    stage: Literal["sft", "pt", "dpo", "kto", "orpo"] = "sft"
    finetuning_type: Literal["lora", "freeze", "full"] = "lora"
    quantization_bit: Literal[4, 8] | None = 4
    learning_rate: float = Field(default=2e-4, ge=1e-7, le=1e-2)
    num_train_epochs: float = Field(default=3.0, ge=0.01, le=100)
    per_device_train_batch_size: int = Field(default=1, ge=1, le=128)
    gradient_accumulation_steps: int = Field(default=8, ge=1, le=1024)
    cutoff_len: int = Field(default=2048, ge=128, le=131072)
    lora_rank: int = Field(default=16, ge=1, le=1024)
    lora_alpha: int = Field(default=32, ge=1, le=4096)
    val_size: float = Field(default=0.1, ge=0, lt=1)
    logging_steps: int = Field(default=5, ge=1, le=10_000)
    save_steps: int = Field(default=250, ge=1, le=100_000)
    bf16: bool = True
    trust_remote_code: bool = False
    max_runtime_seconds: int = Field(default=14_400, ge=600, le=86_400)

    @field_validator("model_name_or_path")
    @classmethod
    def valid_huggingface_id(cls, value: str) -> str:
        segments = value.split("/")
        if any(segment.endswith((".", "-")) or ".." in segment or "--" in segment for segment in segments):
            raise ValueError("model must be a valid Hugging Face repository ID")
        return value


class JobAction(BaseModel):
    action: Literal["pause", "resume", "cancel"]


class AgentEvent(BaseModel):
    event_type: Literal["log", "metric", "status"] = "log"
    level: Literal["debug", "info", "warning", "error"] = "info"
    message: str = Field(default="", max_length=16_000)
    metrics: dict[str, Any] = Field(default_factory=dict)
    progress: float | None = Field(default=None, ge=0, le=1)

    @field_validator("metrics")
    @classmethod
    def metrics_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_json(value, "metrics")


class AgentFinish(BaseModel):
    status: Literal["succeeded", "failed", "cancelled"]
    error: str | None = Field(default=None, max_length=8_000)
    artifact_size_bytes: int | None = Field(default=None, ge=0)
    artifact_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    metrics: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metrics")
    @classmethod
    def metrics_size(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _bounded_json(value, "metrics")


class ModelSearchResult(BaseModel):
    id: str
    downloads: int = 0
    likes: int = 0
    pipeline_tag: str | None = None
    private: bool = False
    gated: bool = False
    updated_at: str | None = None
