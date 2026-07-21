from __future__ import annotations

import hashlib
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from abiotic_mind.control_plane import create_app
from abiotic_mind.db import Agent, Organization, TrainingJob, UsageRecord, User, new_id
from abiotic_mind.google_identity import GoogleIdentity, GoogleIdentityVerifier
from abiotic_mind.mailer import Mailer
from abiotic_mind.security import new_agent_token, new_lease_token, token_digest
from abiotic_mind.settings import Settings


DATASET = b'{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"}]}\n'


class ControlPlaneTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        settings = Settings(
            _env_file=None,
            environment="test",
            public_url="http://testserver",
            database_url=f"sqlite:///{root / 'test.db'}",
            storage_path=root / "objects",
            jwt_signing_key="test-signing-key-that-is-longer-than-32-bytes",
            allowed_origins="http://localhost:3000",
        )
        self.client_context = TestClient(create_app(settings))
        self.client = self.client_context.__enter__()

    def tearDown(self) -> None:
        self.client_context.__exit__(None, None, None)
        self.temporary.cleanup()

    def register(self, email: str, organization: str) -> tuple[dict[str, str], dict]:
        response = self.client.post(
            "/v1/auth/register",
            json={
                "email": email,
                "password": "A-professional-password-123",
                "display_name": "Researcher",
                "organization_name": organization,
            },
        )
        self.assertEqual(response.status_code, 201, response.text)
        headers = {"Authorization": f"Bearer {response.json()['access_token']}"}
        profile = self.client.get("/v1/me", headers=headers)
        self.assertEqual(profile.status_code, 200, profile.text)
        return headers, profile.json()

    def upload(self, headers: dict[str, str], project_id: str, name: str = "support") -> dict:
        response = self.client.post(
            "/v1/datasets",
            headers=headers,
            data={"project_id": project_id, "name": name},
            files={"file": (f"{name}.jsonl", DATASET, "application/json")},
        )
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_real_local_job_lifecycle(self) -> None:
        headers, profile = self.register("pro@example.com", "Pro Lab")
        project_id = profile["projects"][0]["id"]
        dataset = self.upload(headers, project_id)
        created_agent = self.client.post("/v1/agents", headers=headers, json={"name": "RTX workstation"})
        self.assertEqual(created_agent.status_code, 201, created_agent.text)
        agent_token = created_agent.json()["token"]
        agent_id = created_agent.json()["agent"]["id"]

        request = {
            "name": "Support adapter",
            "project_id": project_id,
            "dataset_id": dataset["id"],
            "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
            "runner_kind": "local",
            "agent_id": agent_id,
            "max_runtime_seconds": 3600,
        }
        first = self.client.post(
            "/v1/jobs",
            headers={**headers, "Idempotency-Key": "job-2026-001"},
            json=request,
        )
        repeated = self.client.post(
            "/v1/jobs",
            headers={**headers, "Idempotency-Key": "job-2026-001"},
            json=request,
        )
        self.assertEqual(first.status_code, 201, first.text)
        self.assertEqual(first.json()["id"], repeated.json()["id"])
        job_id = first.json()["id"]

        agent_headers = {"Authorization": f"Bearer {agent_token}"}
        heartbeat = self.client.post(
            "/v1/agent/heartbeat",
            headers=agent_headers,
            json={"version": "1.0.0", "capabilities": {"gpus": [{"name": "RTX 4090"}]}},
        )
        self.assertEqual(heartbeat.status_code, 200, heartbeat.text)
        lease = self.client.post("/v1/agent/lease", headers=agent_headers)
        self.assertEqual(lease.status_code, 200, lease.text)
        self.assertEqual(lease.json()["max_runtime_seconds"], 3600)
        lease_headers = {**agent_headers, "X-Abiotic-Lease": lease.json()["lease_token"]}
        downloaded = self.client.get(f"/v1/agent/jobs/{job_id}/dataset", headers=lease_headers)
        self.assertEqual(downloaded.content, DATASET)

        artifact = b"verified adapter archive"
        digest = hashlib.sha256(artifact).hexdigest()
        uploaded = self.client.put(
            f"/v1/agent/jobs/{job_id}/artifact",
            headers=lease_headers,
            files={"file": ("adapter.tar.gz", artifact, "application/gzip")},
        )
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        finished = self.client.post(
            f"/v1/agent/jobs/{job_id}/finish",
            headers=lease_headers,
            json={
                "status": "succeeded",
                "artifact_size_bytes": len(artifact),
                "artifact_sha256": digest,
                "metrics": {"loss": 0.41},
            },
        )
        self.assertEqual(finished.status_code, 200, finished.text)
        job = self.client.get(f"/v1/jobs/{job_id}", headers=headers).json()
        self.assertEqual(job["status"], "succeeded")
        self.assertTrue(job["artifact_ready"])
        self.assertEqual(job["metrics"]["loss"], 0.41)
        deleted_artifact = self.client.delete(f"/v1/jobs/{job_id}/artifact", headers=headers)
        self.assertEqual(deleted_artifact.status_code, 204, deleted_artifact.text)
        self.assertFalse(self.client.get(f"/v1/jobs/{job_id}", headers=headers).json()["artifact_ready"])
        archived_dataset = self.client.delete(f"/v1/datasets/{dataset['id']}", headers=headers)
        self.assertEqual(archived_dataset.status_code, 204, archived_dataset.text)
        self.assertEqual(self.client.get("/v1/datasets", headers=headers).json(), [])

    def test_tenant_resources_are_isolated(self) -> None:
        alpha_headers, alpha = self.register("alpha@example.com", "Alpha")
        beta_headers, beta = self.register("beta@example.com", "Beta")
        beta_dataset = self.upload(beta_headers, beta["projects"][0]["id"], "private-data")

        self.assertEqual(self.client.get("/v1/datasets", headers=alpha_headers).json(), [])
        delete_attempt = self.client.delete(f"/v1/datasets/{beta_dataset['id']}", headers=alpha_headers)
        self.assertEqual(delete_attempt.status_code, 404)
        self.assertEqual(len(self.client.get("/v1/datasets", headers=beta_headers).json()), 1)

    def test_cloud_completion_meters_from_provider_allocation(self) -> None:
        headers, profile = self.register("metering@example.com", "Metering Lab")
        project_id = profile["projects"][0]["id"]
        dataset = self.upload(headers, project_id, "metering-data")
        self.client.app.state.control.settings.cloud_training_enabled = True
        created = self.client.post(
            "/v1/jobs",
            headers=headers,
            json={
                "name": "Metered cloud adapter",
                "project_id": project_id,
                "dataset_id": dataset["id"],
                "model_name_or_path": "Qwen/Qwen2.5-0.5B-Instruct",
                "runner_kind": "cloud",
                "max_runtime_seconds": 3600,
            },
        )
        self.assertEqual(created.status_code, 201, created.text)
        job_id = created.json()["id"]
        agent_id = new_id()
        raw_agent_token = new_agent_token(agent_id)
        lease_token = new_lease_token()
        now = datetime.now(UTC)
        database = self.client.app.state.control.database
        with database.session_factory() as session:
            job = session.get(TrainingJob, job_id)
            agent = Agent(
                id=agent_id,
                organization_id=job.organization_id,
                created_by=job.created_by,
                name="Metered cloud runner",
                token_digest=token_digest(raw_agent_token),
                token_expires_at=now + timedelta(hours=2),
                target_job_id=job.id,
                kind="cloud",
                status="busy",
            )
            session.add(agent)
            job.assigned_agent_id = agent.id
            job.status = "running"
            job.provider = "runpod"
            job.provider_resource_id = "pod-metered"
            job.provider_cost_per_hour = 0.75
            job.provider_allocated_at = now - timedelta(minutes=20)
            job.started_at = now - timedelta(minutes=5)
            job.lease_digest = token_digest(lease_token)
            job.lease_expires_at = now + timedelta(minutes=5)
            session.commit()

        agent_headers = {
            "Authorization": f"Bearer {raw_agent_token}",
            "X-Abiotic-Lease": lease_token,
        }
        artifact = b"cloud adapter archive"
        uploaded = self.client.put(
            f"/v1/agent/jobs/{job_id}/artifact",
            headers=agent_headers,
            files={"file": ("adapter.tar.gz", artifact, "application/gzip")},
        )
        self.assertEqual(uploaded.status_code, 200, uploaded.text)
        finished = self.client.post(
            f"/v1/agent/jobs/{job_id}/finish",
            headers=agent_headers,
            json={
                "status": "succeeded",
                "artifact_size_bytes": len(artifact),
                "artifact_sha256": hashlib.sha256(artifact).hexdigest(),
            },
        )
        self.assertEqual(finished.status_code, 200, finished.text)
        serialized = self.client.get(f"/v1/jobs/{job_id}", headers=headers)
        self.assertEqual(serialized.status_code, 200, serialized.text)
        self.assertGreaterEqual(serialized.json()["estimated_cost"], 0.249)
        with database.session_factory() as session:
            job = session.get(TrainingJob, job_id)
            usage = session.query(UsageRecord).filter_by(job_id=job_id).one()
            self.assertGreaterEqual(job.billed_gpu_seconds, 1199)
            self.assertGreaterEqual(usage.quantity_seconds, 1199)

    def test_invalid_agent_cannot_lease(self) -> None:
        response = self.client.post(
            "/v1/agent/lease",
            headers={"Authorization": "Bearer am_agent_00000000000000000000000000000000.invalid"},
        )
        self.assertEqual(response.status_code, 401)

    def test_refresh_token_reuse_revokes_the_rotated_family(self) -> None:
        self.register("sessions@example.com", "Session Lab")
        original = self.client.cookies.get("abiotic_refresh")
        self.assertIsNotNone(original)
        rotated = self.client.post("/v1/auth/refresh")
        self.assertEqual(rotated.status_code, 200, rotated.text)
        replacement = self.client.cookies.get("abiotic_refresh")
        self.assertNotEqual(original, replacement)

        reused = self.client.post(
            "/v1/auth/refresh",
            headers={"Cookie": f"abiotic_refresh={original}"},
        )
        self.assertEqual(reused.status_code, 401, reused.text)
        family_revoked = self.client.post(
            "/v1/auth/refresh",
            headers={"Cookie": f"abiotic_refresh={replacement}"},
        )
        self.assertEqual(family_revoked.status_code, 401, family_revoked.text)

    def test_dataset_upload_enforces_workspace_storage_quota(self) -> None:
        headers, profile = self.register("quota@example.com", "Quota Lab")
        database = self.client.app.state.control.database
        with database.session_factory() as session:
            organization = session.get(Organization, profile["organization"]["id"])
            organization.storage_bytes_limit = 1
            session.commit()

        response = self.client.post(
            "/v1/datasets",
            headers=headers,
            data={"project_id": profile["projects"][0]["id"], "name": "too-large"},
            files={"file": ("too-large.jsonl", DATASET, "application/json")},
        )
        self.assertEqual(response.status_code, 413, response.text)

    def test_untrusted_host_is_rejected(self) -> None:
        response = self.client.get("/healthz", headers={"Host": "untrusted.example"})
        self.assertEqual(response.status_code, 400)

    def test_verified_email_and_password_recovery(self) -> None:
        self.client_context.__exit__(None, None, None)
        root = Path(self.temporary.name)
        settings = Settings(
            _env_file=None,
            environment="test",
            public_url="http://testserver",
            frontend_url="http://frontend.test",
            database_url=f"sqlite:///{root / 'verified.db'}",
            storage_path=root / "verified-objects",
            jwt_signing_key="verified-test-key-that-is-longer-than-32-bytes",
            allowed_origins="http://frontend.test",
            require_verified_email=True,
            smtp_host="smtp.test",
            smtp_from_address="security@example.test",
        )
        self.client_context = TestClient(create_app(settings))
        self.client = self.client_context.__enter__()
        captured: dict[str, str] = {}

        def capture_verification(_mailer: Mailer, _email: str, _name: str, token: str) -> None:
            captured["verify"] = token

        with patch.object(Mailer, "send_verification", capture_verification):
            registered = self.client.post(
                "/v1/auth/register",
                json={
                    "email": "verified@example.com",
                    "password": "Initial-professional-123",
                    "display_name": "Verified Pro",
                    "organization_name": "Verified Lab",
                },
            )
        self.assertEqual(registered.status_code, 201, registered.text)
        self.assertTrue(registered.json()["verification_required"])
        blocked = self.client.post(
            "/v1/auth/login",
            json={"email": "verified@example.com", "password": "Initial-professional-123"},
        )
        self.assertEqual(blocked.status_code, 403)
        verified = self.client.post("/v1/auth/verify-email", json={"token": captured["verify"]})
        self.assertEqual(verified.status_code, 200, verified.text)

        def capture_reset(_mailer: Mailer, _email: str, _name: str, token: str) -> None:
            captured["reset"] = token

        with patch.object(Mailer, "send_password_reset", capture_reset):
            requested = self.client.post("/v1/auth/forgot-password", json={"email": "verified@example.com"})
        self.assertEqual(requested.status_code, 202)
        reset = self.client.post(
            "/v1/auth/reset-password",
            json={"token": captured["reset"], "password": "Replacement-professional-456"},
        )
        self.assertEqual(reset.status_code, 200, reset.text)
        old_login = self.client.post(
            "/v1/auth/login",
            json={"email": "verified@example.com", "password": "Initial-professional-123"},
        )
        new_login = self.client.post(
            "/v1/auth/login",
            json={"email": "verified@example.com", "password": "Replacement-professional-456"},
        )
        self.assertEqual(old_login.status_code, 401)
        self.assertEqual(new_login.status_code, 200, new_login.text)

    def test_google_sign_in_creates_and_reuses_a_verified_account(self) -> None:
        self.client_context.__exit__(None, None, None)
        root = Path(self.temporary.name)
        settings = Settings(
            _env_file=None,
            environment="test",
            public_url="http://testserver",
            database_url=f"sqlite:///{root / 'google.db'}",
            storage_path=root / "google-objects",
            jwt_signing_key="google-test-key-that-is-longer-than-32-bytes",
            allowed_origins="http://localhost:3000",
            google_client_id="123456789-abiotic.apps.googleusercontent.com",
        )
        self.client_context = TestClient(create_app(settings))
        self.client = self.client_context.__enter__()

        providers = self.client.get("/v1/auth/providers")
        self.assertEqual(providers.status_code, 200, providers.text)
        self.assertEqual(
            providers.json(),
            {
                "google": {
                    "enabled": True,
                    "client_id": "123456789-abiotic.apps.googleusercontent.com",
                }
            },
        )

        identity = GoogleIdentity(
            subject="google-user-123",
            email="professional@gmail.com",
            display_name="Google Professional",
            hosted_domain=None,
        )
        credential = "signed-google-credential-" * 6
        with patch.object(GoogleIdentityVerifier, "verify", return_value=identity) as verify:
            signed_in = self.client.post(
                "/v1/auth/google",
                json={"credential": credential, "organization_name": "Google Research"},
            )
            signed_in_again = self.client.post(
                "/v1/auth/google",
                json={"credential": credential},
            )
        self.assertEqual(signed_in.status_code, 200, signed_in.text)
        self.assertEqual(signed_in_again.status_code, 200, signed_in_again.text)
        self.assertEqual(verify.call_count, 2)

        headers = {"Authorization": f"Bearer {signed_in.json()['access_token']}"}
        profile = self.client.get("/v1/me", headers=headers)
        self.assertEqual(profile.status_code, 200, profile.text)
        self.assertEqual(profile.json()["user"]["email"], "professional@gmail.com")
        self.assertTrue(profile.json()["user"]["email_verified"])
        self.assertEqual(profile.json()["organization"]["name"], "Google Research")

        database = self.client.app.state.control.database
        with database.session_factory() as session:
            users = session.query(User).filter_by(email="professional@gmail.com").all()
            self.assertEqual(len(users), 1)
            self.assertEqual(users[0].google_subject, "google-user-123")
            self.assertIsNone(users[0].password_hash)

        password_login = self.client.post(
            "/v1/auth/login",
            json={"email": "professional@gmail.com", "password": "not-a-password"},
        )
        self.assertEqual(password_login.status_code, 401, password_login.text)

    def test_google_only_auto_links_authoritative_email_accounts(self) -> None:
        self.client.app.state.control.settings.google_client_id = "123456789-abiotic.apps.googleusercontent.com"
        self.client.app.state.control.google.client_id = "123456789-abiotic.apps.googleusercontent.com"
        self.register("linked@gmail.com", "Linked Lab")
        self.register("untrusted@example.com", "Existing Lab")

        credential = "signed-google-credential-" * 6
        gmail = GoogleIdentity(
            subject="google-gmail-456",
            email="linked@gmail.com",
            display_name="Linked User",
            hosted_domain=None,
        )
        with patch.object(GoogleIdentityVerifier, "verify", return_value=gmail):
            linked = self.client.post("/v1/auth/google", json={"credential": credential})
        self.assertEqual(linked.status_code, 200, linked.text)

        third_party = GoogleIdentity(
            subject="google-third-party-789",
            email="untrusted@example.com",
            display_name="Existing User",
            hosted_domain=None,
        )
        with patch.object(GoogleIdentityVerifier, "verify", return_value=third_party):
            blocked = self.client.post("/v1/auth/google", json={"credential": credential})
        self.assertEqual(blocked.status_code, 409, blocked.text)
        self.assertIn("password sign-in", blocked.json()["detail"])


if __name__ == "__main__":
    unittest.main()
