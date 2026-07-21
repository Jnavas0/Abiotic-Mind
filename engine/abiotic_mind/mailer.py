from __future__ import annotations

import smtplib
from email.message import EmailMessage
from html import escape

from .settings import Settings


class Mailer:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def configured(self) -> bool:
        return bool(self.settings.smtp_host and self.settings.smtp_from_address)

    def _send(self, *, recipient: str, subject: str, text: str, html: str) -> None:
        if not self.configured:
            if self.settings.environment == "production":
                raise RuntimeError("SMTP is not configured")
            return
        message = EmailMessage()
        message["From"] = self.settings.smtp_from_address
        message["To"] = recipient
        message["Subject"] = subject
        message.set_content(text)
        message.add_alternative(html, subtype="html")
        with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=20) as client:
            if self.settings.smtp_starttls:
                client.starttls()
            if self.settings.smtp_username:
                client.login(
                    self.settings.smtp_username,
                    self.settings.smtp_password.get_secret_value() if self.settings.smtp_password else "",
                )
            client.send_message(message)

    def send_verification(self, recipient: str, display_name: str, raw_token: str) -> None:
        url = f"{self.settings.frontend_url.rstrip('/')}#verify={raw_token}"
        safe_name, safe_url = escape(display_name), escape(url, quote=True)
        self._send(
            recipient=recipient,
            subject="Verify your Abiotic Mind workspace",
            text=f"Hi {display_name}, verify your email to activate Abiotic Mind: {url}\nThis link expires in 24 hours.",
            html=f"<p>Hi {safe_name},</p><p>Verify your email to activate your Abiotic Mind workspace.</p><p><a href=\"{safe_url}\">Verify email</a></p><p>This link expires in 24 hours.</p>",
        )

    def send_password_reset(self, recipient: str, display_name: str, raw_token: str) -> None:
        url = f"{self.settings.frontend_url.rstrip('/')}#reset={raw_token}"
        safe_name, safe_url = escape(display_name), escape(url, quote=True)
        self._send(
            recipient=recipient,
            subject="Reset your Abiotic Mind password",
            text=f"Hi {display_name}, reset your Abiotic Mind password: {url}\nThis link expires in one hour. If you did not request it, ignore this email.",
            html=f"<p>Hi {safe_name},</p><p><a href=\"{safe_url}\">Reset your Abiotic Mind password</a></p><p>This link expires in one hour. If you did not request it, ignore this email.</p>",
        )
