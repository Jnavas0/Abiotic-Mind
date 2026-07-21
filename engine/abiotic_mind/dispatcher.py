from __future__ import annotations

import signal
import time
from datetime import UTC, datetime, timedelta

import structlog
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from .cloud import CloudProviderError, cloud_provider
from .db import Agent, Database, JobEvent, Organization, TrainingJob, UsageRecord, new_id, utcnow
from .security import new_agent_token, token_digest
from .settings import Settings, get_settings


log = structlog.get_logger()


class Dispatcher:
    def __init__(self, settings: Settings | None = None, database: Database | None = None):
        self.settings = settings or get_settings()
        self.database = database or Database(self.settings)
        if self.settings.environment != "production":
            self.database.create_schema()
        self.provider = cloud_provider(self.settings)

    @staticmethod
    def _as_utc(value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)

    @staticmethod
    def _active_cloud_agent(session: Session, job: TrainingJob) -> Agent | None:
        return session.scalar(
            select(Agent)
            .where(
                Agent.target_job_id == job.id,
                Agent.kind == "cloud",
                Agent.revoked_at.is_(None),
            )
            .order_by(Agent.created_at.desc())
            .limit(1)
        )

    @staticmethod
    def _revoke_agent(agent: Agent | None, *, now: datetime) -> None:
        if not agent:
            return
        agent.revoked_at = now
        agent.status = "revoked"

    def _charge_cloud_attempt(
        self,
        session: Session,
        job: TrainingJob,
        agent: Agent | None,
        *,
        now: datetime,
    ) -> None:
        started = (
            self._as_utc(job.provider_allocated_at)
            or self._as_utc(agent.created_at if agent else None)
            or self._as_utc(job.started_at)
        )
        if started:
            seconds = max(0, int((now - started).total_seconds()))
            job.billed_gpu_seconds = (job.billed_gpu_seconds or 0) + seconds
            reference = f"{job.id}:attempt:{job.dispatch_attempts}"
            if seconds and not session.scalar(select(UsageRecord.id).where(UsageRecord.reference == reference)):
                session.add(
                    UsageRecord(
                        organization_id=job.organization_id,
                        job_id=job.id,
                        provider=job.provider or self.provider.name,
                        provider_resource_id=job.provider_resource_id,
                        quantity_seconds=seconds,
                        cost_per_hour=job.provider_cost_per_hour,
                        source="attempt",
                        reference=reference,
                        occurred_at=now,
                    )
                )
        job.started_at = None
        job.provider_allocated_at = None

    @staticmethod
    def _period_start(now: datetime) -> datetime:
        return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)

    @staticmethod
    def _add_event(session: Session, job: TrainingJob, message: str, *, level: str = "warning") -> None:
        session.add(
            JobEvent(
                organization_id=job.organization_id,
                job_id=job.id,
                event_type="status",
                level=level,
                message=message,
            )
        )

    def _retry_or_fail(
        self,
        session: Session,
        job: TrainingJob,
        agent: Agent | None,
        *,
        error: str,
        now: datetime,
    ) -> None:
        self._revoke_agent(agent, now=now)
        job.provider = None
        job.provider_resource_id = None
        job.provider_cost_per_hour = None
        job.provider_allocated_at = None
        job.provider_released_at = None
        job.assigned_agent_id = None
        job.lease_digest = None
        job.lease_expires_at = None
        if job.desired_state == "cancelled":
            job.status = "cancelled"
            job.finished_at = now
            job.reserved_gpu_seconds = 0
            job.next_dispatch_at = None
            job.error_message = None
            self._add_event(session, job, "Cloud run cancelled and GPU released", level="info")
            return

        job.dispatch_attempts = (job.dispatch_attempts or 0) + 1
        job.error_message = error[:2000]
        if job.dispatch_attempts >= 8:
            job.status = "failed"
            job.finished_at = now
            job.reserved_gpu_seconds = 0
            job.next_dispatch_at = None
            self._add_event(session, job, "Cloud runner failed after eight recovery attempts")
        else:
            delay = min(900, 15 * (2 ** (job.dispatch_attempts - 1)))
            job.status = "queued"
            job.next_dispatch_at = now + timedelta(seconds=delay)
            self._add_event(session, job, f"{error}; retrying in {delay} seconds")

    def dispatch_one(self) -> bool:
        with self.database.session_factory() as session:
            now = datetime.now(UTC)
            query = (
                select(TrainingJob)
                .where(
                    TrainingJob.runner_kind == "cloud",
                    TrainingJob.status == "queued",
                    TrainingJob.provider_resource_id.is_(None),
                    TrainingJob.desired_state == "running",
                    or_(TrainingJob.next_dispatch_at.is_(None), TrainingJob.next_dispatch_at <= now),
                )
                .order_by(TrainingJob.created_at.asc())
                .limit(1)
            )
            if session.bind and session.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            job = session.scalar(query)
            if not job:
                return False
            organization = session.get(Organization, job.organization_id)
            used = session.scalar(
                select(func.coalesce(func.sum(UsageRecord.quantity_seconds), 0)).where(
                    UsageRecord.organization_id == job.organization_id,
                    UsageRecord.occurred_at >= self._period_start(now),
                )
            ) or 0
            reserved = session.scalar(
                select(func.coalesce(func.sum(TrainingJob.reserved_gpu_seconds), 0)).where(
                    TrainingJob.organization_id == job.organization_id,
                    TrainingJob.runner_kind == "cloud",
                    TrainingJob.status.in_({"queued", "provisioning", "running", "paused"}),
                )
            ) or 0
            if not organization or used + reserved > organization.gpu_seconds_limit:
                job.status = "failed"
                job.finished_at = now
                job.error_message = "Cloud GPU allowance was exhausted before capacity could be allocated"
                job.reserved_gpu_seconds = 0
                self._add_event(session, job, job.error_message)
                session.commit()
                return True
            agent = Agent(
                id=new_id(),
                organization_id=job.organization_id,
                created_by=job.created_by,
                name=f"Cloud runner {job.id[:8]}",
                token_digest="pending",
                token_expires_at=datetime.now(UTC)
                + timedelta(
                    seconds=job.reserved_gpu_seconds
                    + self.settings.cloud_startup_timeout_seconds
                    + self.settings.cloud_lease_recovery_seconds
                    + 600
                ),
                target_job_id=job.id,
                kind="cloud",
                status="provisioning",
            )
            raw_token = new_agent_token(agent.id)
            agent.token_digest = token_digest(raw_token)
            job.status = "provisioning"
            job.provider = self.provider.name
            job.next_dispatch_at = datetime.now(UTC) + timedelta(
                seconds=self.settings.cloud_dispatch_reconcile_seconds
            )
            session.add(agent)
            session.add(
                JobEvent(
                    organization_id=job.organization_id,
                    job_id=job.id,
                    event_type="status",
                    message="Provisioning isolated cloud GPU runner",
                )
            )
            session.commit()
            job_id = job.id
            agent_id = agent.id

        try:
            resource = self.provider.create_runner(job_id=job_id, agent_token=raw_token)
        except CloudProviderError as exc:
            with self.database.session_factory() as session:
                job = session.get(TrainingJob, job_id)
                agent = session.get(Agent, agent_id)
                if job and job.status == "provisioning":
                    if exc.uncertain:
                        job.error_message = "Cloud provider response was interrupted; reconciling before retry"
                        self._add_event(
                            session,
                            job,
                            "Cloud provider response was interrupted; checking for an existing GPU before retry",
                        )
                    else:
                        self._retry_or_fail(
                            session,
                            job,
                            agent,
                            error="Cloud capacity is unavailable",
                            now=datetime.now(UTC),
                        )
                session.commit()
            log.warning("cloud_dispatch_failed", job_id=job_id, error=str(exc))
            return False

        with self.database.session_factory() as session:
            job = session.get(TrainingJob, job_id)
            agent = session.get(Agent, agent_id)
            if not job or job.desired_state == "cancelled":
                self.provider.delete_runner(resource.id)
                if job:
                    allocated_at = datetime.now(UTC)
                    job.provider_resource_id = resource.id
                    job.provider_cost_per_hour = resource.cost_per_hour
                    job.provider_allocated_at = allocated_at
                    self._charge_cloud_attempt(session, job, agent, now=allocated_at)
                    job.status = "cancelled"
                    job.finished_at = utcnow()
                    job.reserved_gpu_seconds = 0
                    job.provider_released_at = utcnow()
                self._revoke_agent(agent, now=datetime.now(UTC))
                session.commit()
                return True
            job.provider_resource_id = resource.id
            job.provider_cost_per_hour = resource.cost_per_hour
            job.provider_allocated_at = datetime.now(UTC)
            job.error_message = None
            job.next_dispatch_at = None
            job.provider_released_at = None
            job.status = "queued"
            if agent:
                agent.status = "starting"
            session.add(
                JobEvent(
                    organization_id=job.organization_id,
                    job_id=job.id,
                    event_type="status",
                    message="Cloud GPU allocated; runner is starting",
                    data_json={"provider": self.provider.name, "cost_per_hour": resource.cost_per_hour},
                )
            )
            session.commit()
        log.info("cloud_dispatched", job_id=job_id, provider_resource_id=resource.id)
        return True

    def reconcile(self) -> int:
        released = 0
        with self.database.session_factory() as session:
            jobs = session.scalars(
                select(TrainingJob).where(
                    TrainingJob.runner_kind == "cloud",
                    TrainingJob.provider_resource_id.is_not(None),
                    TrainingJob.provider_released_at.is_(None),
                    TrainingJob.status.in_({"succeeded", "failed", "cancelled"}),
                )
            ).all()
            for job in jobs:
                agent = self._active_cloud_agent(session, job)
                try:
                    self.provider.delete_runner(job.provider_resource_id or "")
                except CloudProviderError as exc:
                    log.warning("cloud_release_failed", job_id=job.id, error=str(exc))
                    continue
                job.provider_released_at = utcnow()
                if not job.started_at and not job.billed_gpu_seconds:
                    self._charge_cloud_attempt(session, job, agent, now=datetime.now(UTC))
                self._revoke_agent(agent, now=datetime.now(UTC))
                released += 1
                session.add(
                    JobEvent(
                        organization_id=job.organization_id,
                        job_id=job.id,
                        event_type="status",
                        message="Cloud GPU released",
                    )
                )
            session.commit()
        return released

    def recover_stale_provisioning(self) -> int:
        now = datetime.now(UTC)
        cutoff = now - timedelta(seconds=self.settings.cloud_startup_timeout_seconds)
        count = 0
        with self.database.session_factory() as session:
            query = select(TrainingJob).where(
                    TrainingJob.runner_kind == "cloud",
                    TrainingJob.status == "provisioning",
                    or_(
                        TrainingJob.next_dispatch_at <= now,
                        TrainingJob.updated_at < cutoff,
                    ),
                )
            if session.bind and session.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            jobs = session.scalars(query).all()
            for job in jobs:
                agent = self._active_cloud_agent(session, job)
                try:
                    resource = self.provider.find_runner(job_id=job.id)
                except CloudProviderError as exc:
                    log.warning("cloud_discovery_failed", job_id=job.id, error=str(exc))
                    continue
                if resource and agent and job.desired_state != "cancelled":
                    job.provider_resource_id = resource.id
                    job.provider_cost_per_hour = resource.cost_per_hour
                    job.provider_allocated_at = self._as_utc(agent.created_at) or now
                    job.status = "queued"
                    job.error_message = None
                    job.next_dispatch_at = None
                    agent.status = "starting"
                    self._add_event(
                        session,
                        job,
                        "Recovered cloud GPU allocation after dispatcher restart",
                        level="info",
                    )
                else:
                    if resource:
                        try:
                            self.provider.delete_runner(resource.id)
                        except CloudProviderError as exc:
                            log.warning("orphan_cloud_release_failed", job_id=job.id, error=str(exc))
                            continue
                        self._charge_cloud_attempt(session, job, agent, now=now)
                    self._retry_or_fail(
                        session,
                        job,
                        agent,
                        error="Cloud runner provisioning was interrupted",
                        now=now,
                    )
                count += 1
            session.commit()
        return count

    def recover_stale_cloud_runs(self) -> int:
        """Release and retry cloud Pods that can no longer renew their lease."""

        now = datetime.now(UTC)
        startup_cutoff = now - timedelta(seconds=self.settings.cloud_startup_timeout_seconds)
        lease_cutoff = now - timedelta(seconds=self.settings.cloud_lease_recovery_seconds)
        count = 0
        with self.database.session_factory() as session:
            query = select(TrainingJob).where(
                TrainingJob.runner_kind == "cloud",
                TrainingJob.provider_resource_id.is_not(None),
                TrainingJob.provider_released_at.is_(None),
                TrainingJob.status.in_({"queued", "running", "paused"}),
            )
            if session.bind and session.bind.dialect.name == "postgresql":
                query = query.with_for_update(skip_locked=True)
            jobs = session.scalars(query).all()
            for job in jobs:
                agent = self._active_cloud_agent(session, job)
                updated_at = self._as_utc(job.updated_at) or now
                lease_expires_at = self._as_utc(job.lease_expires_at)
                should_recover = job.desired_state == "cancelled"
                if job.status == "queued" and updated_at < startup_cutoff:
                    should_recover = True
                if job.status in {"running", "paused"} and lease_expires_at and lease_expires_at < lease_cutoff:
                    should_recover = True
                if not should_recover:
                    continue
                resource_id = job.provider_resource_id or ""
                try:
                    self.provider.delete_runner(resource_id)
                except CloudProviderError as exc:
                    log.warning("stale_cloud_release_failed", job_id=job.id, error=str(exc))
                    continue
                self._charge_cloud_attempt(session, job, agent, now=now)
                reason = (
                    "Cloud run was cancelled"
                    if job.desired_state == "cancelled"
                    else "Cloud runner stopped renewing its signed lease"
                )
                self._retry_or_fail(session, job, agent, error=reason, now=now)
                count += 1
            session.commit()
        return count


def run() -> None:
    settings = get_settings()
    dispatcher = Dispatcher(settings)
    stopping = False

    def stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    log.info("dispatcher_started", provider=settings.cloud_provider)
    while not stopping:
        try:
            dispatcher.reconcile()
            dispatcher.recover_stale_provisioning()
            dispatcher.recover_stale_cloud_runs()
            dispatcher.dispatch_one()
        except Exception:
            log.exception("dispatcher_iteration_failed")
        time.sleep(settings.dispatcher_interval_seconds)


if __name__ == "__main__":
    run()
