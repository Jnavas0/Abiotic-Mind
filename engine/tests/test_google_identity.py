from __future__ import annotations

import unittest
from unittest.mock import patch

from abiotic_mind.google_identity import GoogleIdentityError, GoogleIdentityVerifier


class GoogleIdentityVerifierTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client_id = "123456789-abiotic.apps.googleusercontent.com"
        self.verifier = GoogleIdentityVerifier(self.client_id)

    @patch("abiotic_mind.google_identity.id_token.verify_oauth2_token")
    def test_verifies_audience_and_returns_stable_subject(self, verify) -> None:
        verify.return_value = {
            "sub": "stable-google-subject",
            "email": "Professional@Gmail.com",
            "email_verified": True,
            "name": "Professional User",
        }

        identity = self.verifier.verify("signed-google-id-token")

        self.assertEqual(identity.subject, "stable-google-subject")
        self.assertEqual(identity.email, "professional@gmail.com")
        self.assertEqual(identity.display_name, "Professional User")
        self.assertTrue(identity.authoritative_email)
        verify.assert_called_once_with("signed-google-id-token", self.verifier.request, self.client_id)

    @patch("abiotic_mind.google_identity.id_token.verify_oauth2_token")
    def test_rejects_unverified_or_invalid_emails(self, verify) -> None:
        verify.return_value = {
            "sub": "stable-google-subject",
            "email": "member@example.com",
            "email_verified": False,
        }
        with self.assertRaisesRegex(GoogleIdentityError, "has not verified"):
            self.verifier.verify("unverified-token")

        verify.return_value = {
            "sub": "stable-google-subject",
            "email": "not-an-email",
            "email_verified": True,
        }
        with self.assertRaisesRegex(GoogleIdentityError, "invalid email"):
            self.verifier.verify("invalid-email-token")

    def test_requires_configuration(self) -> None:
        with self.assertRaisesRegex(GoogleIdentityError, "not configured"):
            GoogleIdentityVerifier(None).verify("credential")


if __name__ == "__main__":
    unittest.main()
