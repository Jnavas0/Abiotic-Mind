from __future__ import annotations

import base64
import hashlib
from functools import lru_cache
from pathlib import Path
from secrets import token_urlsafe
from urllib.parse import urlsplit

from pydantic import Field, PrivateAttr, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration shared by the API and dispatcher.

    Development defaults are intentionally convenient. ``validate_runtime``
    refuses those defaults when ``environment=production``.
    """

    model_config = SettingsConfigDict(
        env_prefix="ABIOTIC_",
        env_file=(".env", ".env.local"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "development"
    runtime_role: str = "api"
    log_level: str = "INFO"
    public_url: str = "http://127.0.0.1:7331"
    frontend_url: str = "http://localhost:3000"
    database_url: str = f"sqlite:///{Path.home() / '.abiotic-mind' / 'control.db'}"
    database_pool_size: int = Field(default=10, ge=1, le=100)
    database_max_overflow: int = Field(default=20, ge=0, le=200)
    database_pool_recycle_seconds: int = Field(default=1800, ge=60, le=86_400)
    forwarded_allow_ips: str = "127.0.0.1"
    redis_url: str | None = None
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    allowed_hosts: str = "localhost,127.0.0.1,testserver"
    jwt_signing_key: SecretStr | None = None
    encryption_key: SecretStr | None = None
    metrics_bearer_token: SecretStr | None = None
    access_token_minutes: int = Field(default=15, ge=5, le=60)
    refresh_token_days: int = Field(default=30, ge=1, le=90)
    agent_lease_seconds: int = Field(default=120, ge=30, le=600)
    upload_limit_bytes: int = Field(default=2 * 1024 * 1024 * 1024, ge=1024)
    default_gpu_seconds_limit: int = Field(default=36_000, ge=0)
    default_storage_bytes_limit: int = Field(default=10 * 1024 * 1024 * 1024, ge=1024)
    allow_signup_cloud_credit: bool = False
    google_client_id: str | None = None
    require_verified_email: bool = False
    cookie_secure: bool = False
    cookie_domain: str | None = None
    smtp_host: str | None = None
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_from_address: str | None = None
    smtp_starttls: bool = True

    storage_backend: str = "local"
    storage_path: Path = Path.home() / ".abiotic-mind" / "storage"
    s3_endpoint_url: str | None = None
    s3_presign_endpoint_url: str | None = None
    s3_region: str = "us-east-1"
    s3_bucket: str = "abiotic-mind"
    s3_access_key_id: SecretStr | None = None
    s3_secret_access_key: SecretStr | None = None
    s3_presign_seconds: int = Field(default=900, ge=60, le=3600)
    s3_auto_create_bucket: bool = False

    cloud_provider: str = "disabled"
    cloud_training_enabled: bool = False
    allow_trust_remote_code: bool = False
    validate_huggingface_repositories: bool = False
    require_safetensors: bool = True
    runpod_api_url: str = "https://rest.runpod.io/v1"
    runpod_api_key: SecretStr | None = None
    runpod_image: str = ""
    runpod_gpu_type_ids: str = "NVIDIA GeForce RTX 4090,NVIDIA RTX A6000,NVIDIA A40"
    runpod_cloud_type: str = "SECURE"
    cloud_max_runtime_seconds: int = Field(default=14_400, ge=600, le=86_400)
    cloud_startup_timeout_seconds: int = Field(default=900, ge=120, le=3600)
    cloud_dispatch_reconcile_seconds: int = Field(default=120, ge=30, le=600)
    cloud_lease_recovery_seconds: int = Field(default=300, ge=60, le=3600)

    dispatcher_interval_seconds: int = Field(default=5, ge=1, le=60)

    _development_signing_key: str = PrivateAttr(default_factory=lambda: token_urlsafe(48))

    @field_validator("environment")
    @classmethod
    def normalize_environment(cls, value: str) -> str:
        value = value.lower().strip()
        if value not in {"development", "test", "production"}:
            raise ValueError("environment must be development, test, or production")
        return value

    @field_validator("runtime_role")
    @classmethod
    def normalize_runtime_role(cls, value: str) -> str:
        value = value.lower().strip()
        if value not in {"api", "dispatcher"}:
            raise ValueError("runtime_role must be api or dispatcher")
        return value

    @field_validator("google_client_id")
    @classmethod
    def validate_google_client_id(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        value = value.strip()
        if len(value) > 255 or not value.endswith(".apps.googleusercontent.com"):
            raise ValueError("google_client_id must be a Google OAuth web client ID")
        return value

    @property
    def origins(self) -> list[str]:
        return [origin.strip().rstrip("/") for origin in self.allowed_origins.split(",") if origin.strip()]

    @property
    def hosts(self) -> list[str]:
        return [host.strip() for host in self.allowed_hosts.split(",") if host.strip()]

    @property
    def managed_cloud_enabled(self) -> bool:
        return self.cloud_training_enabled or self.cloud_provider != "disabled"

    @property
    def signing_key(self) -> str:
        if self.jwt_signing_key is not None:
            return self.jwt_signing_key.get_secret_value()
        if self.environment == "production":
            return ""
        return self._development_signing_key

    @property
    def fernet_key(self) -> bytes:
        if self.encryption_key:
            return self.encryption_key.get_secret_value().encode("ascii")
        digest = hashlib.sha256((self.signing_key + ":credentials").encode()).digest()
        return base64.urlsafe_b64encode(digest)

    def validate_runtime(self) -> None:
        if self.environment != "production":
            return
        problems: list[str] = []
        if not self.database_url.startswith(("postgresql://", "postgresql+psycopg://")):
            problems.append("production requires PostgreSQL")
        public = urlsplit(self.public_url)
        if public.scheme != "https" or not public.hostname or public.username or public.password:
            problems.append("production public URL must use HTTPS")
        if self.cloud_provider not in {"disabled", "runpod"}:
            problems.append("cloud provider must be disabled or runpod")
        if self.runtime_role == "api":
            if not self.redis_url:
                problems.append("production API requires Redis")
            if self.jwt_signing_key is None or len(self.signing_key) < 32:
                problems.append("set a random JWT signing key of at least 32 characters")
            if self.encryption_key is None:
                problems.append("set an independent Fernet encryption key")
            elif self.encryption_key.get_secret_value() == self.signing_key:
                problems.append("Fernet and JWT keys must be different")
            if not self.metrics_bearer_token or len(self.metrics_bearer_token.get_secret_value()) < 32:
                problems.append("set a random metrics bearer token of at least 32 characters")
            elif self.metrics_bearer_token.get_secret_value() == self.signing_key:
                problems.append("metrics and JWT keys must be different")
            if self.storage_backend != "s3" or not self.s3_access_key_id or not self.s3_secret_access_key:
                problems.append("production API requires S3-compatible object storage credentials")
            if self.s3_auto_create_bucket:
                problems.append("production must not auto-create object-storage buckets")
            if self.s3_presign_endpoint_url and not self.s3_presign_endpoint_url.startswith("https://"):
                problems.append("production presigned object URLs must use HTTPS")
            if not self.cookie_secure:
                problems.append("production cookies must be secure")
            frontend = urlsplit(self.frontend_url)
            if frontend.scheme != "https" or not frontend.hostname or frontend.username or frontend.password:
                problems.append("production frontend URL must use HTTPS")
            if not self.require_verified_email:
                problems.append("production requires verified email accounts")
            if not self.google_client_id:
                problems.append("production requires a Google OAuth web client ID")
            if self.require_verified_email and (not self.smtp_host or not self.smtp_from_address):
                problems.append("configure SMTP for email verification and account recovery")
            if self.default_gpu_seconds_limit > 0 and not self.allow_signup_cloud_credit:
                problems.append("signup cloud credit requires explicit ABIOTIC_ALLOW_SIGNUP_CLOUD_CREDIT=true")
            if not self.validate_huggingface_repositories:
                problems.append("production requires Hugging Face repository validation before dispatch")
            if not self.origins or "*" in self.origins:
                problems.append("production requires explicit CORS origins")
            elif any(urlsplit(origin).scheme != "https" or not urlsplit(origin).hostname for origin in self.origins):
                problems.append("production CORS origins must use HTTPS")
            if not self.hosts or "*" in self.hosts:
                problems.append("production requires explicit allowed hosts")
            if not self.forwarded_allow_ips.strip() or "*" in self.forwarded_allow_ips:
                problems.append("production requires explicit trusted proxy addresses")
        elif self.cloud_provider != "runpod" or not self.runpod_api_key:
            problems.append("production dispatcher requires a RunPod API key")
        elif not self.runpod_image or "@sha256:" not in self.runpod_image:
            problems.append("production dispatcher requires a digest-pinned runner image")
        if problems:
            raise RuntimeError("Unsafe production configuration: " + "; ".join(problems))


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_runtime()
    return settings
