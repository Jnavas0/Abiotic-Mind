from __future__ import annotations

import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

from abiotic_mind.cloud import CloudProviderError, CloudResource, RunPodProvider
from abiotic_mind.db import Agent, Database, Dataset, Organization, Project, TrainingJob, UsageRecord, User
from abiotic_mind.dispatcher import Dispatcher
from abiotic_mind.settings import Settings


class CloudProviderTest(unittest.TestCase):
    @staticmethod
    def settings() -> Settings:
        return Settings(
            _env_file=None,
            environment="test",
            jwt_signing_key="x" * 48,
            cloud_provider="runpod",
            runpod_api_key="runpod-secret",
            runpod_image="registry.example/runner:testing",
        )

    @patch("abiotic_mind.cloud.httpx.post")
    def test_runpod_uses_isolated_runner_payload(self, post: Mock) -> None:
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"id": "pod-123", "adjustedCostPerHr": 0.69}
        post.return_value = response
        settings = Settings(
            _env_file=None,
            environment="test",
            jwt_signing_key="x" * 48,
            cloud_provider="runpod",
            runpod_api_key="runpod-secret",
            runpod_image="registry.example/abiotic-runner:sha-123",
            public_url="https://api.abiotic.example",
        )

        resource = RunPodProvider(settings).create_runner(job_id="abc123", agent_token="single-job-token")

        self.assertEqual(resource.id, "pod-123")
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["cloudType"], "SECURE")
        self.assertEqual(payload["imageName"], "registry.example/abiotic-runner:sha-123")
        self.assertFalse(payload["supportPublicIp"])
        self.assertEqual(payload["env"]["ABIOTIC_AGENT_TOKEN"], "single-job-token")
        self.assertNotIn("RUNPOD_API_KEY", payload["env"])

    @patch("abiotic_mind.cloud.httpx.get")
    def test_runpod_finds_existing_job_runner(self, get: Mock) -> None:
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [
            {
                "id": "pod-terminated",
                "name": "abiotic-abc123",
                "desiredStatus": "TERMINATED",
            },
            {
                "id": "pod-recovered",
                "name": "abiotic-abc123",
                "adjustedCostPerHr": "0.74",
                "desiredStatus": "RUNNING",
            }
        ]
        get.return_value = response
        settings = Settings(
            _env_file=None,
            environment="test",
            jwt_signing_key="x" * 48,
            cloud_provider="runpod",
            runpod_api_key="runpod-secret",
            runpod_image="registry.example/runner:testing",
        )

        resource = RunPodProvider(settings).find_runner(job_id="abc123")

        self.assertEqual(resource, CloudResource("pod-recovered", 0.74, "RUNNING"))
        self.assertEqual(get.call_args.kwargs["params"], {"name": "abiotic-abc123"})

    @patch("abiotic_mind.cloud.httpx.post")
    def test_timeout_is_marked_uncertain_to_prevent_duplicate_gpu(self, post: Mock) -> None:
        post.side_effect = httpx.ReadTimeout("provider response was lost")
        with self.assertRaises(CloudProviderError) as raised:
            RunPodProvider(self.settings()).create_runner(job_id="abc123", agent_token="single-job-token")
        self.assertTrue(raised.exception.uncertain)

    def test_production_rejects_unsafe_defaults(self) -> None:
        settings = Settings(_env_file=None, environment="production")
        with self.assertRaises(RuntimeError):
            settings.validate_runtime()

    def test_production_roles_accept_only_complete_role_scoped_settings(self) -> None:
        api = Settings(
            _env_file=None,
            environment="production",
            runtime_role="api",
            public_url="https://api.abiotic.example",
            frontend_url="https://app.abiotic.example",
            database_url="postgresql+psycopg://abiotic:secret@postgres/abiotic",
            redis_url="redis://redis/0",
            allowed_origins="https://app.abiotic.example",
            allowed_hosts="api.abiotic.example,localhost,127.0.0.1",
            forwarded_allow_ips="10.0.0.0/8",
            jwt_signing_key="j" * 48,
            encryption_key="MDAwMDAwMDAwMDAwMDAwMDAwMDAwMDAwMDAwMDAwMDA=",
            metrics_bearer_token="m" * 48,
            google_client_id="123456789-abiotic.apps.googleusercontent.com",
            cookie_secure=True,
            require_verified_email=True,
            smtp_host="smtp.example",
            smtp_from_address="security@example.com",
            storage_backend="s3",
            s3_access_key_id="access",
            s3_secret_access_key="secret",
            default_gpu_seconds_limit=0,
            validate_huggingface_repositories=True,
        )
        api.validate_runtime()

        dispatcher = Settings(
            _env_file=None,
            environment="production",
            runtime_role="dispatcher",
            public_url="https://api.abiotic.example",
            database_url="postgresql+psycopg://abiotic:secret@postgres/abiotic",
            cloud_provider="runpod",
            runpod_api_key="runpod-secret",
            runpod_image="registry.example/runner@sha256:" + "a" * 64,
        )
        dispatcher.validate_runtime()

        api.forwarded_allow_ips = "*"
        with self.assertRaises(RuntimeError):
            api.validate_runtime()


class CloudRecoveryTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.settings = Settings(
            _env_file=None,
            environment="test",
            database_url=f"sqlite:///{root / 'cloud.db'}",
            jwt_signing_key="test-signing-key-that-is-longer-than-32-bytes",
            cloud_provider="runpod",
            runpod_api_key="runpod-secret",
            runpod_image="registry.example/runner:testing",
            cloud_startup_timeout_seconds=120,
            cloud_lease_recovery_seconds=60,
        )
        self.database = Database(self.settings)
        self.dispatcher = Dispatcher(self.settings, self.database)
        self.provider = Mock()
        self.dispatcher.provider = self.provider

    def tearDown(self) -> None:
        self.database.engine.dispose()
        self.temporary.cleanup()

    def seed_job(self, *, status: str) -> tuple[str, str]:
        now = datetime.now(UTC)
        with self.database.session_factory() as session:
            user = User(
                id="1" * 32,
                email="cloud@example.test",
                password_hash="unused",
                display_name="Cloud User",
            )
            organization = Organization(id="2" * 32, name="Cloud Lab", slug="cloud-lab")
            project = Project(id="3" * 32, organization_id=organization.id, name="Default", slug="default")
            dataset = Dataset(
                id="4" * 32,
                organization_id=organization.id,
                project_id=project.id,
                created_by=user.id,
                name="training",
                original_filename="training.jsonl",
                format_name="sharegpt",
                rows=1,
                size_bytes=10,
                sha256="a" * 64,
                object_key="training.jsonl",
            )
            agent = Agent(
                id="5" * 32,
                organization_id=organization.id,
                created_by=user.id,
                name="Cloud runner",
                token_digest="b" * 64,
                target_job_id="6" * 32,
                kind="cloud",
                status="provisioning",
                created_at=now - timedelta(minutes=20),
            )
            job = TrainingJob(
                id="6" * 32,
                organization_id=organization.id,
                project_id=project.id,
                created_by=user.id,
                dataset_id=dataset.id,
                name="Cloud training",
                model_id="Qwen/Qwen2.5-0.5B-Instruct",
                runner_kind="cloud",
                status=status,
                config_json={"stage": "sft"},
                artifact_object_key="artifact.tar.gz",
                updated_at=now - timedelta(minutes=20),
            )
            session.add_all([user, organization, project, dataset, agent, job])
            session.commit()
            return job.id, agent.id

    def test_interrupted_dispatch_reconnects_existing_pod(self) -> None:
        job_id, agent_id = self.seed_job(status="provisioning")
        self.provider.find_runner.return_value = CloudResource("pod-existing", 0.63, "RUNNING")

        recovered = self.dispatcher.recover_stale_provisioning()

        self.assertEqual(recovered, 1)
        with self.database.session_factory() as session:
            job = session.get(TrainingJob, job_id)
            agent = session.get(Agent, agent_id)
            self.assertEqual(job.status, "queued")
            self.assertEqual(job.provider_resource_id, "pod-existing")
            self.assertEqual(agent.status, "starting")

    def test_expired_cloud_lease_releases_and_retries(self) -> None:
        job_id, agent_id = self.seed_job(status="running")
        with self.database.session_factory() as session:
            job = session.get(TrainingJob, job_id)
            job.provider = "runpod"
            job.provider_resource_id = "pod-stale"
            job.assigned_agent_id = agent_id
            job.started_at = datetime.now(UTC) - timedelta(minutes=10)
            job.provider_allocated_at = datetime.now(UTC) - timedelta(minutes=15)
            job.lease_digest = "c" * 64
            job.lease_expires_at = datetime.now(UTC) - timedelta(minutes=5)
            session.commit()

        recovered = self.dispatcher.recover_stale_cloud_runs()

        self.assertEqual(recovered, 1)
        self.provider.delete_runner.assert_called_once_with("pod-stale")
        with self.database.session_factory() as session:
            job = session.get(TrainingJob, job_id)
            agent = session.get(Agent, agent_id)
            self.assertEqual(job.status, "queued")
            self.assertIsNone(job.provider_resource_id)
            self.assertEqual(job.dispatch_attempts, 1)
            self.assertGreaterEqual(job.billed_gpu_seconds, 899)
            self.assertIsNotNone(agent.revoked_at)
            usage = session.query(UsageRecord).filter_by(job_id=job_id).all()
            self.assertEqual(len(usage), 1)
            self.assertGreaterEqual(usage[0].quantity_seconds, 899)


if __name__ == "__main__":
    unittest.main()
