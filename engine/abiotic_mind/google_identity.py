from __future__ import annotations

from dataclasses import dataclass

import cachecontrol
import requests
from email_validator import EmailNotValidError, validate_email
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request
from google.oauth2 import id_token


class GoogleIdentityError(ValueError):
    """Raised when Google cannot verify an identity credential."""


@dataclass(frozen=True, slots=True)
class GoogleIdentity:
    subject: str
    email: str
    display_name: str
    hosted_domain: str | None

    @property
    def authoritative_email(self) -> bool:
        return self.email.endswith("@gmail.com") or bool(self.hosted_domain)


class GoogleIdentityVerifier:
    """Verify Google ID tokens with cached, rotating Google signing keys."""

    def __init__(self, client_id: str | None):
        self.client_id = client_id
        session = cachecontrol.CacheControl(requests.Session())
        self.request = Request(session=session)

    @property
    def enabled(self) -> bool:
        return bool(self.client_id)

    def verify(self, credential: str) -> GoogleIdentity:
        if not self.client_id:
            raise GoogleIdentityError("Google sign-in is not configured")
        try:
            claims = id_token.verify_oauth2_token(credential, self.request, self.client_id)
        except (ValueError, GoogleAuthError, requests.RequestException) as exc:
            raise GoogleIdentityError("Google could not verify this sign-in") from exc

        subject = str(claims.get("sub", "")).strip()
        raw_email = str(claims.get("email", "")).strip()
        display_name = str(claims.get("name", "")).strip()
        hosted_domain = str(claims.get("hd", "")).strip().lower() or None
        if not subject or len(subject) > 255 or not raw_email or len(raw_email) > 320:
            raise GoogleIdentityError("Google returned an incomplete identity")
        if claims.get("email_verified") is not True:
            raise GoogleIdentityError("Google has not verified this email address")
        try:
            normalized_email = validate_email(raw_email, check_deliverability=False).normalized
        except EmailNotValidError as exc:
            raise GoogleIdentityError("Google returned an invalid email address") from exc
        if not normalized_email:
            raise GoogleIdentityError("Google returned an invalid email address")
        email = normalized_email.lower()
        if not display_name:
            display_name = email.split("@", 1)[0]
        return GoogleIdentity(
            subject=subject,
            email=email,
            display_name=display_name[:100],
            hosted_domain=hosted_domain,
        )
