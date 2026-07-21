from __future__ import annotations

import hashlib
import re
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from cryptography.fernet import Fernet, InvalidToken

from .settings import Settings


_password_hasher = PasswordHasher(time_cost=3, memory_cost=65536, parallelism=2)
_dummy_password_hash = _password_hasher.hash("abiotic-mind-dummy-password-verification")
_slug_characters = re.compile(r"[^a-z0-9]+")


class AuthenticationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class AccessClaims:
    user_id: str
    organization_id: str
    session_id: str


def normalize_email(value: str) -> str:
    return value.strip().lower()


def slugify(value: str, suffix: str | None = None) -> str:
    result = _slug_characters.sub("-", value.lower()).strip("-")[:60] or "workspace"
    return f"{result}-{suffix[:6]}" if suffix else result


def hash_password(password: str) -> str:
    return _password_hasher.hash(password)


def verify_password(password: str, encoded: str) -> bool:
    try:
        return _password_hasher.verify(encoded, password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def verify_password_or_dummy(password: str, encoded: str | None) -> bool:
    """Keep unknown-account logins on the same Argon2 path as real accounts."""

    return verify_password(password, encoded or _dummy_password_hash)


def token_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def new_refresh_token() -> str:
    return "am_refresh_" + secrets.token_urlsafe(48)


def new_agent_token(agent_id: str) -> str:
    return f"am_agent_{agent_id}.{secrets.token_urlsafe(40)}"


def agent_id_from_token(token: str) -> str:
    prefix, separator, _secret = token.partition(".")
    if not separator or not prefix.startswith("am_agent_"):
        raise AuthenticationError("Invalid agent token")
    agent_id = prefix.removeprefix("am_agent_")
    if not re.fullmatch(r"[a-f0-9]{32}", agent_id):
        raise AuthenticationError("Invalid agent token")
    return agent_id


def new_lease_token() -> str:
    return "am_lease_" + secrets.token_urlsafe(40)


def new_one_time_token(purpose: str) -> str:
    return f"am_{purpose}_" + secrets.token_urlsafe(40)


def issue_access_token(*, user_id: str, organization_id: str, session_id: str, settings: Settings) -> str:
    now = datetime.now(UTC)
    claims = {
        "sub": user_id,
        "org": organization_id,
        "sid": session_id,
        "typ": "access",
        "iat": int(now.timestamp()),
        "nbf": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=settings.access_token_minutes)).timestamp()),
        "iss": "abiotic-mind",
        "aud": "abiotic-mind-api",
    }
    return jwt.encode(claims, settings.signing_key, algorithm="HS256")


def decode_access_token(token: str, settings: Settings) -> AccessClaims:
    try:
        payload: dict[str, Any] = jwt.decode(
            token,
            settings.signing_key,
            algorithms=["HS256"],
            audience="abiotic-mind-api",
            issuer="abiotic-mind",
            options={"require": ["sub", "org", "sid", "typ", "exp", "iat"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthenticationError("Session is invalid or expired") from exc
    if payload.get("typ") != "access":
        raise AuthenticationError("Invalid token type")
    return AccessClaims(
        user_id=str(payload["sub"]),
        organization_id=str(payload["org"]),
        session_id=str(payload["sid"]),
    )


def refresh_expiry(settings: Settings) -> datetime:
    return datetime.now(UTC) + timedelta(days=settings.refresh_token_days)


class SecretBox:
    def __init__(self, settings: Settings):
        self._fernet = Fernet(settings.fernet_key)

    def encrypt(self, value: str) -> str:
        return self._fernet.encrypt(value.encode("utf-8")).decode("ascii")

    def decrypt(self, value: str) -> str:
        try:
            return self._fernet.decrypt(value.encode("ascii")).decode("utf-8")
        except InvalidToken as exc:
            raise RuntimeError("Stored credential cannot be decrypted with the configured key") from exc
