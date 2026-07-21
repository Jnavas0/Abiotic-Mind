import asyncio
import hashlib
import os
import re
import tempfile
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    BackgroundTasks,
    Cookie,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest
from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from . import __version__
from .config import ConfigurationError, TrainingConfig
from .datasets import DatasetError, inspect_dataset
from .db import (
    Agent,
    AuditEvent,
    Credential,
    Database,
    Dataset,
    JobEvent,
    Membership,
    OneTimeToken,
    Organization,
    Project,
    RefreshSession,
    TrainingJob,
    UsageRecord,
    User,
    new_id,
    utcnow,
)
from .google_identity import GoogleIdentityError, GoogleIdentityVerifier
from .mailer import Mailer
from .rate_limit import RateLimitExceeded, RateLimiter
from .schemas import (
    AgentCreate,
    AgentEvent,
    AgentFinish,
    AgentHeartbeat,
    CredentialRequest,
    EmailRequest,
    GoogleAuthRequest,
    JobAction,
    LoginRequest,
    ProjectCreate,
    RegisterRequest,
    ResetPasswordRequest,
    TokenResponse,
    TrainingRequest,
    VerifyTokenRequest,
)
from .security import (
    AccessClaims,
    AuthenticationError,
    SecretBox,
    agent_id_from_token,
    decode_access_token,
    hash_password,
    issue_access_token,
    new_agent_token,
    new_lease_token,
    new_one_time_token,
    new_refresh_token,
    normalize_email,
    refresh_expiry,
    slugify,
    token_digest,
    verify_password_or_dummy,
)
from .settings import Settings, get_settings
from .storage import ObjectStorage


REQUESTS = Counter("abiotic_http_requests_total", "HTTP requests", ["method", "route", "status"])
_SAFE_DATASET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_TERMINAL_STATUSES = {"succeeded", "failed", "cancelled"}
_ACTIVE_STATUSES = {"queued", "provisioning", "running", "paused"}


def _as_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


@dataclass(slots=True)
class Actor:
    user: User
    organization: Organization
    membership: Membership
    session: RefreshSession


@dataclass(slots=True)
class ControlState:
    settings: Settings
    database: Database
    storage: ObjectStorage
    secret_box: SecretBox
    limiter: RateLimiter
    hf: HfApi
    mailer: Mailer
    google: GoogleIdentityVerifier


def _audit(
    session: Session,
    *,
    organization_id: str,
    action: str,
    resource_type: str,
    resource_id: str | None = None,
    user_id: str | None = None,
    agent_id: str | None = None,
    ip_address: str | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    session.add(
        AuditEvent(
            organization_id=organization_id,
            actor_user_id=user_id,
            actor_agent_id=agent_id,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            ip_address=ip_address,
            detail_json=detail or {},
        )
    )


def _client_ip(request: Request) -> str:
    # Uvicorn normalizes request.client only for configured trusted proxies.
    # Reading X-Forwarded-For directly would let public clients bypass limits.
    return request.client.host if request.client else "unknown"


def _require_trusted_origin(request: Request, settings: Settings) -> None:
    origin = request.headers.get("origin")
    normalized = origin.rstrip("/") if origin else None
    if normalized and normalized not in settings.origins:
        raise HTTPException(403, "Request origin is not allowed")
    if settings.environment == "production" and not normalized:
        raise HTTPException(403, "Request origin is required")


def _set_refresh_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        "abiotic_refresh",
        token,
        max_age=settings.refresh_token_days * 86400,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="none" if settings.cookie_secure else "lax",
        domain=settings.cookie_domain,
        path="/v1/auth",
    )


def _clear_refresh_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        "abiotic_refresh",
        domain=settings.cookie_domain,
        path="/v1/auth",
        secure=settings.cookie_secure,
        httponly=True,
        samesite="none" if settings.cookie_secure else "lax",
    )


def _new_session(
    session: Session,
    *,
    user_id: str,
    organization_id: str,
    settings: Settings,
    family_id: str | None = None,
) -> tuple[RefreshSession, str]:
    raw = new_refresh_token()
    record = RefreshSession(
        id=new_id(),
        user_id=user_id,
        organization_id=organization_id,
        family_id=family_id or new_id(),
        token_digest=token_digest(raw),
        expires_at=refresh_expiry(settings),
    )
    session.add(record)
    return record, raw


def _storage_bytes_used(session: Session, organization_id: str) -> int:
    datasets = session.scalar(
        select(func.coalesce(func.sum(Dataset.size_bytes), 0)).where(
            Dataset.organization_id == organization_id,
            Dataset.status == "ready",
        )
    ) or 0
    artifacts = session.scalar(
        select(func.coalesce(func.sum(TrainingJob.artifact_size_bytes), 0)).where(
            TrainingJob.organization_id == organization_id,
            TrainingJob.artifact_size_bytes.is_not(None),
        )
    ) or 0
    return int(datasets) + int(artifacts)


def _usage_period_start() -> datetime:
    return datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def _token_response(record: RefreshSession, settings: Settings, *, verification_required: bool = False) -> TokenResponse:
    return TokenResponse(
        access_token=issue_access_token(
            user_id=record.user_id,
            organization_id=record.organization_id,
            session_id=record.id,
            settings=settings,
        ),
        expires_in=settings.access_token_minutes * 60,
        verification_required=verification_required,
    )


def _new_one_time_record(
    session: Session,
    *,
    user_id: str,
    purpose: str,
    lifetime: timedelta,
) -> tuple[OneTimeToken, str]:
    raw = new_one_time_token(purpose)
    record = OneTimeToken(
        id=new_id(),
        user_id=user_id,
        purpose=purpose,
        token_digest=token_digest(raw),
        expires_at=datetime.now(UTC) + lifetime,
    )
    session.add(record)
    return record, raw


def _serialize_job(job: TrainingJob, *, dataset: Dataset | None = None, agent: Agent | None = None) -> dict[str, Any]:
    started = _as_utc(job.started_at)
    finished = _as_utc(job.finished_at)
    elapsed = None
    if started:
        elapsed = int(((finished or datetime.now(UTC)) - started).total_seconds())
    billing_started = _as_utc(job.provider_allocated_at) if job.runner_kind == "cloud" else started
    billing_elapsed = None
    if billing_started:
        billing_elapsed = int(((finished or datetime.now(UTC)) - billing_started).total_seconds())
    estimated_cost = None
    if job.provider_cost_per_hour is not None:
        metered_seconds = job.billed_gpu_seconds or 0
        if job.status in _ACTIVE_STATUSES and billing_elapsed is not None:
            metered_seconds += max(0, billing_elapsed)
        elif not metered_seconds and billing_elapsed is not None:
            metered_seconds = max(0, billing_elapsed)
        estimated_cost = round(metered_seconds / 3600 * job.provider_cost_per_hour, 4)
    return {
        "id": job.id,
        "name": job.name,
        "project_id": job.project_id,
        "dataset_id": job.dataset_id,
        "dataset_name": dataset.name if dataset else None,
        "model_id": job.model_id,
        "runner_kind": job.runner_kind,
        "agent_id": job.assigned_agent_id or job.requested_agent_id,
        "agent_name": agent.name if agent else None,
        "status": job.status,
        "desired_state": job.desired_state,
        "progress": job.progress,
        "metrics": job.metrics_json or {},
        "log_tail": (job.log_tail or "").splitlines()[-200:],
        "error": job.error_message,
        "config": job.config_json,
        "provider": job.provider,
        "provider_resource_id": job.provider_resource_id,
        "provider_cost_per_hour": job.provider_cost_per_hour,
        "estimated_cost": estimated_cost,
        "artifact_ready": bool(
            job.artifact_object_key and job.artifact_size_bytes is not None and job.status == "succeeded"
        ),
        "artifact_size_bytes": job.artifact_size_bytes,
        "max_runtime_seconds": job.max_runtime_seconds,
        "billed_gpu_seconds": job.billed_gpu_seconds,
        "created_at": job.created_at.isoformat(),
        "started_at": job.started_at.isoformat() if job.started_at else None,
        "finished_at": job.finished_at.isoformat() if job.finished_at else None,
        "elapsed_seconds": elapsed,
    }


def _serialize_agent(agent: Agent) -> dict[str, Any]:
    last_seen = _as_utc(agent.last_heartbeat_at)
    online = bool(last_seen and last_seen > datetime.now(UTC) - timedelta(seconds=45) and not agent.revoked_at)
    return {
        "id": agent.id,
        "name": agent.name,
        "kind": agent.kind,
        "status": "online" if online else ("revoked" if agent.revoked_at else "offline"),
        "version": agent.version,
        "capabilities": agent.capabilities_json or {},
        "last_heartbeat_at": agent.last_heartbeat_at.isoformat() if agent.last_heartbeat_at else None,
        "created_at": agent.created_at.isoformat(),
    }


def create_app(
    settings: Settings | None = None,
    *,
    database: Database | None = None,
    storage: ObjectStorage | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    state = ControlState(
        settings=settings,
        database=database or Database(settings),
        storage=storage or ObjectStorage(settings),
        secret_box=SecretBox(settings),
        limiter=RateLimiter(settings),
        hf=HfApi(),
        mailer=Mailer(settings),
        google=GoogleIdentityVerifier(settings.google_client_id),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if settings.environment != "production":
            state.database.create_schema()
        yield

    app = FastAPI(
        title="Abiotic Mind Control Plane",
        version=__version__,
        docs_url="/docs" if settings.environment != "production" else None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.control = state
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.hosts)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Abiotic-Lease", "X-Request-ID"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        supplied_request_id = request.headers.get("x-request-id", "")
        request_id = supplied_request_id if _SAFE_REQUEST_ID.fullmatch(supplied_request_id) else uuid.uuid4().hex
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        if request.url.path.startswith("/v1/"):
            response.headers["Cache-Control"] = "no-store"
        if settings.cookie_secure:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        route = request.scope.get("route")
        route_name = getattr(route, "path", "unmatched")
        REQUESTS.labels(request.method, route_name, str(response.status_code)).inc()
        return response

    @app.exception_handler(RateLimitExceeded)
    async def rate_limit_handler(_request: Request, exc: RateLimitExceeded):
        return Response(content=str(exc), status_code=429, headers={"Retry-After": "60"})

    def db_session():
        yield from state.database.session()

    Db = Annotated[Session, Depends(db_session)]

    def current_actor(
        authorization: Annotated[str | None, Header()] = None,
        session: Session = Depends(db_session),
    ) -> Actor:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "Authentication required", headers={"WWW-Authenticate": "Bearer"})
        try:
            claims: AccessClaims = decode_access_token(authorization.removeprefix("Bearer ").strip(), settings)
        except AuthenticationError as exc:
            raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc
        refresh = session.get(RefreshSession, claims.session_id)
        now = datetime.now(UTC)
        if (
            not refresh
            or refresh.user_id != claims.user_id
            or refresh.organization_id != claims.organization_id
            or refresh.revoked_at
            or (_as_utc(refresh.expires_at) or now) <= now
        ):
            raise HTTPException(401, "Session was revoked", headers={"WWW-Authenticate": "Bearer"})
        user = session.get(User, claims.user_id)
        organization = session.get(Organization, claims.organization_id)
        membership = session.get(Membership, (claims.user_id, claims.organization_id))
        if not user or not user.active or not organization or organization.suspended or not membership:
            raise HTTPException(403, "Account or organization is unavailable")
        if settings.require_verified_email and not user.email_verified:
            raise HTTPException(403, "Verify your email before continuing")
        return Actor(user=user, organization=organization, membership=membership, session=refresh)

    CurrentActor = Annotated[Actor, Depends(current_actor)]

    def current_agent(
        authorization: Annotated[str | None, Header()] = None,
        session: Session = Depends(db_session),
    ) -> Agent:
        if not authorization:
            raise HTTPException(401, "Agent authentication required")
        raw = authorization.split(" ", 1)[1].strip() if " " in authorization else authorization
        try:
            agent_id = agent_id_from_token(raw)
        except AuthenticationError as exc:
            raise HTTPException(401, "Invalid agent credentials") from exc
        agent = session.get(Agent, agent_id)
        expires = _as_utc(agent.token_expires_at) if agent else None
        if (
            not agent
            or agent.revoked_at
            or (expires and expires <= datetime.now(UTC))
            or not secrets_compare(agent.token_digest, token_digest(raw))
        ):
            raise HTTPException(401, "Invalid agent credentials")
        organization = session.get(Organization, agent.organization_id)
        if not organization or organization.suspended:
            raise HTTPException(403, "Agent workspace is suspended")
        return agent

    CurrentAgent = Annotated[Agent, Depends(current_agent)]

    def require_role(actor: Actor, *roles: str) -> None:
        if actor.membership.role not in roles:
            raise HTTPException(403, f"This action requires one of: {', '.join(roles)}")

    @app.get("/healthz")
    def health() -> dict[str, Any]:
        return {
            "status": "alive",
            "version": __version__,
            "environment": settings.environment,
            "storage": settings.storage_backend,
            "cloud": "enabled" if settings.managed_cloud_enabled else "disabled",
        }

    @app.get("/readyz")
    def readiness(session: Db) -> dict[str, str]:
        try:
            session.execute(select(1))
            if not state.limiter.ready() or not state.storage.ready():
                raise RuntimeError("dependency unavailable")
        except Exception as exc:
            raise HTTPException(503, "Control-plane dependency is unavailable") from exc
        return {"status": "ready"}

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics(authorization: Annotated[str | None, Header()] = None) -> Response:
        if settings.metrics_bearer_token:
            expected = f"Bearer {settings.metrics_bearer_token.get_secret_value()}"
            if not authorization or not secrets_compare(authorization, expected):
                raise HTTPException(401, "Metrics authentication required")
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/auth/providers")
    def auth_providers() -> dict[str, Any]:
        return {
            "google": {
                "enabled": state.google.enabled,
                "client_id": settings.google_client_id if state.google.enabled else None,
            }
        }

    @app.post("/v1/auth/register", response_model=TokenResponse, status_code=201)
    def register(payload: RegisterRequest, request: Request, response: Response, background_tasks: BackgroundTasks, session: Db) -> TokenResponse:
        ip = _client_ip(request)
        state.limiter.check(f"register:{ip}", limit=8, window_seconds=3600)
        email = normalize_email(str(payload.email))
        if session.scalar(select(User).where(User.email == email)):
            raise HTTPException(409, "An account with this email already exists")
        user = User(
            id=new_id(),
            email=email,
            password_hash=hash_password(payload.password),
            display_name=payload.display_name.strip(),
            email_verified=not settings.require_verified_email,
        )
        base_slug = slugify(payload.organization_name)
        slug = base_slug
        if session.scalar(select(Organization.id).where(Organization.slug == slug)):
            slug = slugify(base_slug, user.id)
        organization = Organization(
            id=new_id(),
            name=payload.organization_name.strip(),
            slug=slug,
            gpu_seconds_limit=settings.default_gpu_seconds_limit,
            storage_bytes_limit=settings.default_storage_bytes_limit,
        )
        project = Project(id=new_id(), organization_id=organization.id, name="Default project", slug="default")
        session.add_all(
            [
                user,
                organization,
                Membership(user_id=user.id, organization_id=organization.id, role="owner"),
                project,
            ]
        )
        refresh, raw_refresh = _new_session(session, user_id=user.id, organization_id=organization.id, settings=settings)
        verification_token = None
        if settings.require_verified_email:
            _record, verification_token = _new_one_time_record(
                session,
                user_id=user.id,
                purpose="verify",
                lifetime=timedelta(hours=24),
            )
        _audit(
            session,
            organization_id=organization.id,
            user_id=user.id,
            action="account.registered",
            resource_type="user",
            resource_id=user.id,
            ip_address=ip,
        )
        try:
            session.commit()
        except IntegrityError as exc:
            session.rollback()
            raise HTTPException(409, "Account or workspace already exists") from exc
        _set_refresh_cookie(response, raw_refresh, settings)
        if verification_token:
            background_tasks.add_task(state.mailer.send_verification, user.email, user.display_name, verification_token)
        return _token_response(refresh, settings, verification_required=not user.email_verified)

    @app.post("/v1/auth/verify-email")
    def verify_email(payload: VerifyTokenRequest, session: Db) -> dict[str, Any]:
        record = session.scalar(
            select(OneTimeToken).where(
                OneTimeToken.token_digest == token_digest(payload.token),
                OneTimeToken.purpose == "verify",
            )
        )
        now = datetime.now(UTC)
        if not record or record.used_at or (_as_utc(record.expires_at) or now) <= now:
            raise HTTPException(400, "Verification link is invalid or expired")
        user = session.get(User, record.user_id)
        if not user:
            raise HTTPException(400, "Verification link is invalid or expired")
        user.email_verified = True
        record.used_at = now
        session.execute(
            update(OneTimeToken)
            .where(
                OneTimeToken.user_id == user.id,
                OneTimeToken.purpose == "verify",
                OneTimeToken.used_at.is_(None),
                OneTimeToken.id != record.id,
            )
            .values(used_at=now)
        )
        session.commit()
        return {"verified": True}

    @app.post("/v1/auth/resend-verification", status_code=202)
    def resend_verification(payload: EmailRequest, request: Request, background_tasks: BackgroundTasks, session: Db) -> dict[str, bool]:
        email = normalize_email(str(payload.email))
        state.limiter.check(f"verify-email-ip:{_client_ip(request)}", limit=30, window_seconds=3600)
        state.limiter.check(f"verify-email:{_client_ip(request)}:{email}", limit=4, window_seconds=3600)
        user = session.scalar(select(User).where(User.email == email))
        if user and not user.email_verified and state.mailer.configured:
            now = datetime.now(UTC)
            session.execute(
                update(OneTimeToken)
                .where(OneTimeToken.user_id == user.id, OneTimeToken.purpose == "verify", OneTimeToken.used_at.is_(None))
                .values(used_at=now)
            )
            _record, raw = _new_one_time_record(session, user_id=user.id, purpose="verify", lifetime=timedelta(hours=24))
            session.commit()
            background_tasks.add_task(state.mailer.send_verification, user.email, user.display_name, raw)
        return {"accepted": True}

    @app.post("/v1/auth/forgot-password", status_code=202)
    def forgot_password(payload: EmailRequest, request: Request, background_tasks: BackgroundTasks, session: Db) -> dict[str, bool]:
        email = normalize_email(str(payload.email))
        state.limiter.check(f"password-reset-ip:{_client_ip(request)}", limit=30, window_seconds=3600)
        state.limiter.check(f"password-reset:{_client_ip(request)}:{email}", limit=4, window_seconds=3600)
        user = session.scalar(select(User).where(User.email == email, User.active.is_(True)))
        if user and state.mailer.configured:
            now = datetime.now(UTC)
            session.execute(
                update(OneTimeToken)
                .where(OneTimeToken.user_id == user.id, OneTimeToken.purpose == "reset", OneTimeToken.used_at.is_(None))
                .values(used_at=now)
            )
            _record, raw = _new_one_time_record(session, user_id=user.id, purpose="reset", lifetime=timedelta(hours=1))
            session.commit()
            background_tasks.add_task(state.mailer.send_password_reset, user.email, user.display_name, raw)
        return {"accepted": True}

    @app.post("/v1/auth/reset-password")
    def reset_password(payload: ResetPasswordRequest, session: Db) -> dict[str, bool]:
        record = session.scalar(
            select(OneTimeToken).where(
                OneTimeToken.token_digest == token_digest(payload.token),
                OneTimeToken.purpose == "reset",
            )
        )
        now = datetime.now(UTC)
        if not record or record.used_at or (_as_utc(record.expires_at) or now) <= now:
            raise HTTPException(400, "Password reset link is invalid or expired")
        user = session.get(User, record.user_id)
        if not user:
            raise HTTPException(400, "Password reset link is invalid or expired")
        user.password_hash = hash_password(payload.password)
        record.used_at = now
        session.execute(
            update(RefreshSession).where(RefreshSession.user_id == user.id, RefreshSession.revoked_at.is_(None)).values(revoked_at=now)
        )
        session.commit()
        return {"reset": True}

    @app.post("/v1/auth/login", response_model=TokenResponse)
    def login(payload: LoginRequest, request: Request, response: Response, session: Db) -> TokenResponse:
        ip = _client_ip(request)
        email = normalize_email(str(payload.email))
        state.limiter.check(f"login-ip:{ip}", limit=100, window_seconds=900)
        state.limiter.check(f"login:{ip}:{email}", limit=10, window_seconds=900)
        user = session.scalar(select(User).where(User.email == email))
        if not verify_password_or_dummy(payload.password, user.password_hash if user else None) or not user:
            raise HTTPException(401, "Email or password is incorrect")
        if settings.require_verified_email and not user.email_verified:
            raise HTTPException(403, "Verify your email before signing in")
        memberships = session.scalars(select(Membership).where(Membership.user_id == user.id)).all()
        if not memberships:
            raise HTTPException(403, "This account has no active workspace")
        if payload.organization_id:
            membership = next(
                (item for item in memberships if item.organization_id == payload.organization_id),
                None,
            )
            if not membership:
                raise HTTPException(403, "This account does not belong to the requested workspace")
        else:
            membership = memberships[0]
        organization = session.get(Organization, membership.organization_id)
        if not user.active or not organization or organization.suspended:
            raise HTTPException(403, "Account or workspace is suspended")
        refresh, raw_refresh = _new_session(session, user_id=user.id, organization_id=organization.id, settings=settings)
        _audit(
            session,
            organization_id=organization.id,
            user_id=user.id,
            action="session.created",
            resource_type="session",
            resource_id=refresh.id,
            ip_address=ip,
        )
        session.commit()
        _set_refresh_cookie(response, raw_refresh, settings)
        return _token_response(refresh, settings)

    @app.post("/v1/auth/google", response_model=TokenResponse)
    def google_auth(payload: GoogleAuthRequest, request: Request, response: Response, session: Db) -> TokenResponse:
        ip = _client_ip(request)
        state.limiter.check(f"google-login-ip:{ip}", limit=30, window_seconds=900)
        try:
            identity = state.google.verify(payload.credential)
        except GoogleIdentityError as exc:
            raise HTTPException(401, str(exc)) from exc
        state.limiter.check(f"google-login-subject:{identity.subject}", limit=20, window_seconds=900)

        user = session.scalar(select(User).where(User.google_subject == identity.subject))
        email_user = session.scalar(select(User).where(User.email == identity.email))
        created = False
        if user and email_user and user.id != email_user.id:
            raise HTTPException(409, "This Google identity conflicts with an existing account")
        if not user and email_user:
            if email_user.google_subject and email_user.google_subject != identity.subject:
                raise HTTPException(409, "This email is linked to another Google identity")
            if not identity.authoritative_email:
                raise HTTPException(
                    409,
                    "This account must use password sign-in because Google cannot safely link this email automatically",
                )
            email_user.google_subject = identity.subject
            email_user.email_verified = True
            user = email_user

        if not user:
            user = User(
                id=new_id(),
                email=identity.email,
                password_hash=None,
                google_subject=identity.subject,
                display_name=identity.display_name,
                active=True,
                email_verified=True,
            )
            requested_name = (payload.organization_name or "").strip()
            organization_name = requested_name or f"{identity.display_name}'s workspace"
            organization_name = organization_name[:100]
            base_slug = slugify(organization_name)
            slug = base_slug
            if session.scalar(select(Organization.id).where(Organization.slug == slug)):
                slug = slugify(base_slug, user.id)
            organization = Organization(
                id=new_id(),
                name=organization_name,
                slug=slug,
                gpu_seconds_limit=settings.default_gpu_seconds_limit,
                storage_bytes_limit=settings.default_storage_bytes_limit,
                suspended=False,
            )
            project = Project(id=new_id(), organization_id=organization.id, name="Default project", slug="default")
            membership = Membership(user_id=user.id, organization_id=organization.id, role="owner")
            session.add_all([user, organization, membership, project])
            created = True
        else:
            memberships = session.scalars(select(Membership).where(Membership.user_id == user.id)).all()
            if not memberships:
                raise HTTPException(403, "This account has no active workspace")
            if payload.organization_id:
                membership = next(
                    (item for item in memberships if item.organization_id == payload.organization_id),
                    None,
                )
                if not membership:
                    raise HTTPException(403, "This account does not belong to the requested workspace")
            else:
                membership = memberships[0]
            organization = session.get(Organization, membership.organization_id)

        if not user.active or not organization or organization.suspended:
            raise HTTPException(403, "Account or workspace is suspended")
        refresh, raw_refresh = _new_session(
            session,
            user_id=user.id,
            organization_id=organization.id,
            settings=settings,
        )
        _audit(
            session,
            organization_id=organization.id,
            user_id=user.id,
            action="account.google_registered" if created else "session.google_created",
            resource_type="user" if created else "session",
            resource_id=user.id if created else refresh.id,
            ip_address=ip,
        )
        try:
            session.commit()
        except IntegrityError as exc:
            session.rollback()
            raise HTTPException(409, "Google account sign-in conflicted with another request; try again") from exc
        _set_refresh_cookie(response, raw_refresh, settings)
        return _token_response(refresh, settings)

    @app.post("/v1/auth/refresh", response_model=TokenResponse)
    def refresh(
        request: Request,
        response: Response,
        session: Db,
        raw_refresh: Annotated[str | None, Cookie(alias="abiotic_refresh")] = None,
    ) -> TokenResponse:
        _require_trusted_origin(request, settings)
        if not raw_refresh:
            raise HTTPException(401, "No refresh session")
        refresh_query = select(RefreshSession).where(RefreshSession.token_digest == token_digest(raw_refresh))
        if session.bind and session.bind.dialect.name == "postgresql":
            refresh_query = refresh_query.with_for_update()
        record = session.scalar(refresh_query)
        now = datetime.now(UTC)
        if not record:
            raise HTTPException(401, "Refresh session is invalid or expired")
        if record.revoked_at:
            result = session.execute(
                update(RefreshSession)
                .where(RefreshSession.family_id == record.family_id, RefreshSession.revoked_at.is_(None))
                .values(revoked_at=now)
            )
            if result.rowcount:
                _audit(
                    session,
                    organization_id=record.organization_id,
                    user_id=record.user_id,
                    action="session.reuse_detected",
                    resource_type="session_family",
                    resource_id=record.family_id,
                    ip_address=_client_ip(request),
                )
            session.commit()
            raise HTTPException(401, "Refresh token reuse detected; session family was revoked")
        if (_as_utc(record.expires_at) or now) <= now:
            record.revoked_at = now
            session.commit()
            raise HTTPException(401, "Refresh session is invalid or expired")
        record.revoked_at = now
        replacement, replacement_raw = _new_session(
            session,
            user_id=record.user_id,
            organization_id=record.organization_id,
            settings=settings,
            family_id=record.family_id,
        )
        session.commit()
        _set_refresh_cookie(response, replacement_raw, settings)
        return _token_response(replacement, settings)

    @app.post("/v1/auth/logout", status_code=204)
    def logout(response: Response, session: Db, actor: CurrentActor) -> Response:
        actor.session.revoked_at = utcnow()
        session.commit()
        _clear_refresh_cookie(response, settings)
        response.status_code = 204
        return response

    @app.get("/v1/me")
    def me(actor: CurrentActor, session: Db) -> dict[str, Any]:
        memberships = session.execute(
            select(Membership, Organization)
            .join(Organization, Organization.id == Membership.organization_id)
            .where(Membership.user_id == actor.user.id)
        ).all()
        projects = session.scalars(
            select(Project).where(Project.organization_id == actor.organization.id).order_by(Project.created_at)
        ).all()
        return {
            "user": {
                "id": actor.user.id,
                "email": actor.user.email,
                "display_name": actor.user.display_name,
                "email_verified": actor.user.email_verified,
            },
            "organization": {
                "id": actor.organization.id,
                "name": actor.organization.name,
                "slug": actor.organization.slug,
                "plan": actor.organization.plan,
                "role": actor.membership.role,
            },
            "organizations": [
                {"id": org.id, "name": org.name, "slug": org.slug, "role": membership.role}
                for membership, org in memberships
            ],
            "projects": [{"id": project.id, "name": project.name, "slug": project.slug} for project in projects],
        }

    @app.post("/v1/projects", status_code=201)
    def create_project(payload: ProjectCreate, request: Request, actor: CurrentActor, session: Db) -> dict[str, str]:
        require_role(actor, "owner", "admin", "member")
        slug = slugify(payload.name)
        if session.scalar(
            select(Project.id).where(Project.organization_id == actor.organization.id, Project.slug == slug)
        ):
            slug = slugify(slug, new_id())
        project = Project(organization_id=actor.organization.id, name=payload.name.strip(), slug=slug)
        session.add(project)
        session.flush()
        _audit(
            session,
            organization_id=actor.organization.id,
            user_id=actor.user.id,
            action="project.created",
            resource_type="project",
            resource_id=project.id,
            ip_address=_client_ip(request),
        )
        session.commit()
        return {"id": project.id, "name": project.name, "slug": project.slug}

    @app.get("/v1/models/huggingface")
    async def search_huggingface(
        request: Request,
        actor: CurrentActor,
        q: str = Query("qwen instruct", min_length=2, max_length=120),
        limit: int = Query(12, ge=1, le=30),
    ) -> list[dict[str, Any]]:
        state.limiter.check(
            f"huggingface-search:{actor.user.id}:{_client_ip(request)}",
            limit=60,
            window_seconds=60,
        )

        def search() -> list[dict[str, Any]]:
            models = state.hf.list_models(
                search=q,
                pipeline_tag="text-generation",
                sort="downloads",
                direction=-1,
                limit=limit,
                full=True,
            )
            return [
                {
                    "id": model.id,
                    "downloads": model.downloads or 0,
                    "likes": model.likes or 0,
                    "pipeline_tag": model.pipeline_tag,
                    "private": bool(model.private),
                    "gated": bool(getattr(model, "gated", False)),
                    "updated_at": model.last_modified.isoformat() if model.last_modified else None,
                }
                for model in models
            ]

        try:
            return await asyncio.to_thread(search)
        except Exception as exc:
            raise HTTPException(502, "Hugging Face search is temporarily unavailable") from exc

    @app.put("/v1/credentials/huggingface")
    async def connect_huggingface(payload: CredentialRequest, request: Request, actor: CurrentActor, session: Db) -> dict[str, Any]:
        state.limiter.check(f"huggingface-connect:{actor.user.id}", limit=10, window_seconds=3600)
        token = payload.token.strip()
        try:
            profile = await asyncio.to_thread(HfApi(token=token).whoami)
        except Exception as exc:
            raise HTTPException(400, "Hugging Face rejected this token") from exc
        credential = session.scalar(
            select(Credential).where(Credential.user_id == actor.user.id, Credential.provider == "huggingface")
        )
        if credential:
            credential.encrypted_value = state.secret_box.encrypt(token)
            credential.last_four = token[-4:]
            credential.updated_at = utcnow()
        else:
            credential = Credential(
                organization_id=actor.organization.id,
                user_id=actor.user.id,
                provider="huggingface",
                encrypted_value=state.secret_box.encrypt(token),
                last_four=token[-4:],
            )
            session.add(credential)
        _audit(
            session,
            organization_id=actor.organization.id,
            user_id=actor.user.id,
            action="credential.connected",
            resource_type="credential",
            resource_id=credential.id,
            ip_address=_client_ip(request),
            detail={"provider": "huggingface"},
        )
        session.commit()
        return {"connected": True, "last_four": credential.last_four, "username": profile.get("name")}

    @app.get("/v1/credentials")
    def credentials(actor: CurrentActor, session: Db) -> list[dict[str, Any]]:
        records = session.scalars(select(Credential).where(Credential.user_id == actor.user.id)).all()
        return [
            {
                "provider": record.provider,
                "connected": True,
                "last_four": record.last_four,
                "updated_at": record.updated_at.isoformat(),
            }
            for record in records
        ]

    @app.delete("/v1/credentials/{provider}", status_code=204)
    def remove_credential(provider: str, request: Request, actor: CurrentActor, session: Db) -> Response:
        record = session.scalar(
            select(Credential).where(Credential.user_id == actor.user.id, Credential.provider == provider)
        )
        if record:
            session.delete(record)
            _audit(
                session,
                organization_id=actor.organization.id,
                user_id=actor.user.id,
                action="credential.removed",
                resource_type="credential",
                resource_id=record.id,
                ip_address=_client_ip(request),
                detail={"provider": provider},
            )
            session.commit()
        return Response(status_code=204)

    @app.get("/v1/datasets")
    def list_datasets(
        actor: CurrentActor,
        session: Db,
        project_id: str | None = None,
        include_archived: bool = False,
    ) -> list[dict[str, Any]]:
        query = select(Dataset).where(Dataset.organization_id == actor.organization.id)
        if not include_archived:
            query = query.where(Dataset.status == "ready")
        if project_id:
            query = query.where(Dataset.project_id == project_id)
        records = session.scalars(query.order_by(Dataset.created_at.desc())).all()
        return [
            {
                "id": item.id,
                "project_id": item.project_id,
                "name": item.name,
                "file_name": item.original_filename,
                "format": item.format_name,
                "rows": item.rows,
                "size_bytes": item.size_bytes,
                "sha256": item.sha256,
                "status": item.status,
                "sample": item.sample_json,
                "created_at": item.created_at.isoformat(),
            }
            for item in records
        ]

    @app.post("/v1/datasets", status_code=201)
    async def upload_dataset(
        request: Request,
        actor: CurrentActor,
        session: Db,
        project_id: Annotated[str, Form()],
        name: Annotated[str, Form()],
        file: Annotated[UploadFile, File()],
    ) -> dict[str, Any]:
        state.limiter.check(f"dataset-upload:{actor.organization.id}", limit=30, window_seconds=3600)
        project = session.scalar(
            select(Project).where(Project.id == project_id, Project.organization_id == actor.organization.id)
        )
        if not project:
            raise HTTPException(404, "Project not found")
        if not _SAFE_DATASET_NAME.fullmatch(name):
            raise HTTPException(400, "Dataset name may use letters, numbers, dots, dashes, and underscores")
        suffix = Path(file.filename or "dataset.jsonl").suffix.lower()
        if suffix not in {".json", ".jsonl"}:
            raise HTTPException(400, "Datasets must be JSON or JSONL")
        if session.scalar(select(Dataset.id).where(Dataset.project_id == project_id, Dataset.name == name)):
            raise HTTPException(409, "A dataset with this name already exists in the project")

        digest = hashlib.sha256()
        total = 0
        temp_path: Path | None = None
        object_key: str | None = None
        object_stored = False
        committed = False
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
                temp_path = Path(handle.name)
                while chunk := await file.read(8 * 1024 * 1024):
                    total += len(chunk)
                    if total > settings.upload_limit_bytes:
                        raise HTTPException(413, "Dataset exceeds the deployment upload limit")
                    digest.update(chunk)
                    handle.write(chunk)
            summary = await asyncio.to_thread(inspect_dataset, temp_path)
            dataset_id = new_id()
            original = Path(file.filename or f"{name}{suffix}").name[:255]
            object_key = f"orgs/{actor.organization.id}/projects/{project.id}/datasets/{dataset_id}/{name}{suffix}"
            await asyncio.to_thread(state.storage.put_path, object_key, temp_path, content_type="application/json")
            object_stored = True
            organization_query = select(Organization).where(Organization.id == actor.organization.id)
            if session.bind and session.bind.dialect.name == "postgresql":
                organization_query = organization_query.with_for_update()
            organization = session.scalar(organization_query)
            if not organization:
                raise HTTPException(404, "Workspace not found")
            if _storage_bytes_used(session, organization.id) + total > organization.storage_bytes_limit:
                raise HTTPException(413, "Workspace storage allowance would be exceeded")
            record = Dataset(
                id=dataset_id,
                organization_id=actor.organization.id,
                project_id=project.id,
                created_by=actor.user.id,
                name=name,
                original_filename=original,
                format_name=summary.format,
                rows=summary.rows,
                size_bytes=total,
                sha256=digest.hexdigest(),
                object_key=object_key,
                sample_json=summary.sample,
            )
            session.add(record)
            _audit(
                session,
                organization_id=actor.organization.id,
                user_id=actor.user.id,
                action="dataset.uploaded",
                resource_type="dataset",
                resource_id=record.id,
                ip_address=_client_ip(request),
                detail={"rows": record.rows, "bytes": record.size_bytes, "format": record.format_name},
            )
            session.commit()
            committed = True
            return {
                "id": record.id,
                "name": record.name,
                "format": record.format_name,
                "rows": record.rows,
                "size_bytes": record.size_bytes,
                "sha256": record.sha256,
                "status": record.status,
                "sample": record.sample_json,
            }
        except IntegrityError as exc:
            session.rollback()
            raise HTTPException(409, "A dataset with this name already exists") from exc
        except (DatasetError, UnicodeDecodeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            await file.close()
            if temp_path:
                temp_path.unlink(missing_ok=True)
            if object_stored and not committed and object_key:
                try:
                    await asyncio.to_thread(state.storage.delete, object_key)
                except Exception:
                    pass

    @app.delete("/v1/datasets/{dataset_id}", status_code=204)
    async def delete_dataset(dataset_id: str, request: Request, actor: CurrentActor, session: Db) -> Response:
        record = session.scalar(
            select(Dataset).where(Dataset.id == dataset_id, Dataset.organization_id == actor.organization.id)
        )
        if not record:
            raise HTTPException(404, "Dataset not found")
        active = session.scalar(
            select(TrainingJob.id).where(
                TrainingJob.dataset_id == record.id,
                TrainingJob.status.in_(_ACTIVE_STATUSES),
            ).limit(1)
        )
        if active:
            raise HTTPException(409, "Dataset is in use by an active training run")
        history = session.scalar(select(TrainingJob.id).where(TrainingJob.dataset_id == record.id).limit(1))
        object_key = record.object_key
        action = "dataset.archived" if history else "dataset.deleted"
        if history:
            record.status = "archived"
        else:
            session.delete(record)
        _audit(
            session,
            organization_id=actor.organization.id,
            user_id=actor.user.id,
            action=action,
            resource_type="dataset",
            resource_id=record.id,
            ip_address=_client_ip(request),
        )
        session.commit()
        await asyncio.to_thread(state.storage.delete, object_key)
        return Response(status_code=204)

    @app.post("/v1/agents", status_code=201)
    def create_agent(payload: AgentCreate, request: Request, actor: CurrentActor, session: Db) -> dict[str, Any]:
        require_role(actor, "owner", "admin", "member")
        agent = Agent(
            id=new_id(),
            organization_id=actor.organization.id,
            created_by=actor.user.id,
            name=payload.name.strip(),
            token_digest="pending",
            kind="local",
        )
        raw_token = new_agent_token(agent.id)
        agent.token_digest = token_digest(raw_token)
        session.add(agent)
        _audit(
            session,
            organization_id=actor.organization.id,
            user_id=actor.user.id,
            action="agent.enrolled",
            resource_type="agent",
            resource_id=agent.id,
            ip_address=_client_ip(request),
        )
        session.commit()
        return {
            "agent": _serialize_agent(agent),
            "token": raw_token,
            "control_plane_url": settings.public_url.rstrip("/"),
            "note": "This token is shown once. Store it in the agent environment or operating-system secret store.",
        }

    @app.get("/v1/agents")
    def list_agents(actor: CurrentActor, session: Db) -> list[dict[str, Any]]:
        records = session.scalars(
            select(Agent)
            .where(Agent.organization_id == actor.organization.id, Agent.kind == "local")
            .order_by(Agent.created_at.desc())
        ).all()
        return [_serialize_agent(item) for item in records]

    @app.delete("/v1/agents/{agent_id}", status_code=204)
    def revoke_agent(agent_id: str, request: Request, actor: CurrentActor, session: Db) -> Response:
        require_role(actor, "owner", "admin")
        agent = session.scalar(
            select(Agent).where(Agent.id == agent_id, Agent.organization_id == actor.organization.id)
        )
        if not agent:
            raise HTTPException(404, "Agent not found")
        agent.revoked_at = utcnow()
        agent.status = "revoked"
        _audit(
            session,
            organization_id=actor.organization.id,
            user_id=actor.user.id,
            action="agent.revoked",
            resource_type="agent",
            resource_id=agent.id,
            ip_address=_client_ip(request),
        )
        session.commit()
        return Response(status_code=204)

    @app.post("/v1/jobs", status_code=201)
    def create_job(
        payload: TrainingRequest,
        request: Request,
        actor: CurrentActor,
        session: Db,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> dict[str, Any]:
        state.limiter.check(f"job-create:{actor.organization.id}", limit=120, window_seconds=3600)
        if idempotency_key and len(idempotency_key) > 128:
            raise HTTPException(400, "Idempotency-Key is too long")
        if idempotency_key:
            prior = session.scalar(
                select(TrainingJob).where(
                    TrainingJob.organization_id == actor.organization.id,
                    TrainingJob.idempotency_key == idempotency_key,
                )
            )
            if prior:
                dataset = session.get(Dataset, prior.dataset_id)
                agent = session.get(Agent, prior.assigned_agent_id or prior.requested_agent_id) if (prior.assigned_agent_id or prior.requested_agent_id) else None
                return _serialize_job(prior, dataset=dataset, agent=agent)
        project = session.scalar(
            select(Project).where(Project.id == payload.project_id, Project.organization_id == actor.organization.id)
        )
        dataset = session.scalar(
            select(Dataset).where(
                Dataset.id == payload.dataset_id,
                Dataset.project_id == payload.project_id,
                Dataset.organization_id == actor.organization.id,
                Dataset.status == "ready",
            )
        )
        if not project or not dataset:
            raise HTTPException(404, "Project or ready dataset not found")
        requested_agent = None
        if payload.runner_kind == "local":
            if payload.agent_id:
                requested_agent = session.scalar(
                    select(Agent).where(
                        Agent.id == payload.agent_id,
                        Agent.organization_id == actor.organization.id,
                        Agent.kind == "local",
                        Agent.revoked_at.is_(None),
                    )
                )
                if not requested_agent:
                    raise HTTPException(404, "Local agent not found")
            reserved_seconds = 0
        else:
            if not settings.managed_cloud_enabled:
                raise HTTPException(503, "Cloud GPU training is not configured on this deployment")
            organization_query = select(Organization).where(Organization.id == actor.organization.id)
            if session.bind and session.bind.dialect.name == "postgresql":
                organization_query = organization_query.with_for_update()
            organization = session.scalar(organization_query)
            if not organization:
                raise HTTPException(404, "Workspace not found")
            used = session.scalar(
                select(func.coalesce(func.sum(UsageRecord.quantity_seconds), 0)).where(
                    UsageRecord.organization_id == actor.organization.id,
                    UsageRecord.occurred_at >= _usage_period_start(),
                )
            ) or 0
            reserved = session.scalar(
                select(func.coalesce(func.sum(TrainingJob.reserved_gpu_seconds), 0)).where(
                    TrainingJob.organization_id == actor.organization.id,
                    TrainingJob.runner_kind == "cloud",
                    TrainingJob.status.in_(_ACTIVE_STATUSES),
                )
            ) or 0
            reserved_seconds = min(payload.max_runtime_seconds, settings.cloud_max_runtime_seconds)
            if used + reserved + reserved_seconds > organization.gpu_seconds_limit:
                raise HTTPException(402, "Cloud GPU allowance is exhausted or fully reserved by active runs")

        if payload.trust_remote_code and not settings.allow_trust_remote_code:
            raise HTTPException(400, "Remote model code is disabled by the deployment security policy")

        compatible_formats = {
            "sft": {"alpaca", "sharegpt", "openai"},
            "pt": {"pretrain"},
            "dpo": {"alpaca_preference", "sharegpt_preference"},
            "orpo": {"alpaca_preference", "sharegpt_preference"},
            "kto": {"openai_kto"},
        }
        if dataset.format_name not in compatible_formats[payload.stage]:
            expected = {
                "sft": "a supervised instruction or messages dataset",
                "pt": "a pre-training text dataset",
                "dpo": "a chosen/rejected preference dataset",
                "orpo": "a chosen/rejected preference dataset",
                "kto": "an OpenAI messages dataset with a boolean label",
            }[payload.stage]
            raise HTTPException(400, f"{payload.stage.upper()} training requires {expected}")

        if settings.validate_huggingface_repositories:
            hf_credential = session.scalar(
                select(Credential).where(
                    Credential.user_id == actor.user.id,
                    Credential.provider == "huggingface",
                )
            )
            hf_token = state.secret_box.decrypt(hf_credential.encrypted_value) if hf_credential else None
            try:
                model_info = HfApi(token=hf_token).model_info(payload.model_name_or_path, files_metadata=False)
            except HfHubHTTPError as exc:
                status = getattr(exc.response, "status_code", 502)
                if status in {401, 403, 404}:
                    raise HTTPException(400, "Hugging Face model is unavailable to this account") from exc
                raise HTTPException(502, "Hugging Face could not validate the model repository") from exc
            except Exception as exc:
                raise HTTPException(502, "Hugging Face could not validate the model repository") from exc
            if getattr(model_info, "gated", False) and not hf_token:
                raise HTTPException(400, "Connect a Hugging Face token accepted for this gated model")
            siblings = getattr(model_info, "siblings", None) or []
            has_safetensors = any(
                str(getattr(sibling, "rfilename", "")).endswith(".safetensors") for sibling in siblings
            )
            if settings.require_safetensors and not has_safetensors:
                raise HTTPException(400, "This deployment requires model weights in safetensors format")

        output_name = re.sub(r"[^A-Za-z0-9._-]", "-", payload.name).strip("-")[:80] or "abiotic-run"
        try:
            training_config = TrainingConfig(
                model_name_or_path=payload.model_name_or_path,
                dataset=dataset.name,
                template=payload.template,
                output_name=output_name,
                stage=payload.stage,
                finetuning_type=payload.finetuning_type,
                quantization_bit=payload.quantization_bit,
                learning_rate=payload.learning_rate,
                num_train_epochs=payload.num_train_epochs,
                per_device_train_batch_size=payload.per_device_train_batch_size,
                gradient_accumulation_steps=payload.gradient_accumulation_steps,
                cutoff_len=payload.cutoff_len,
                lora_rank=payload.lora_rank,
                lora_alpha=payload.lora_alpha,
                val_size=payload.val_size,
                logging_steps=payload.logging_steps,
                save_steps=payload.save_steps,
                bf16=payload.bf16,
                trust_remote_code=payload.trust_remote_code,
            )
            training_config.validate()
        except ConfigurationError as exc:
            raise HTTPException(400, str(exc)) from exc
        job = TrainingJob(
            id=new_id(),
            organization_id=actor.organization.id,
            project_id=project.id,
            created_by=actor.user.id,
            dataset_id=dataset.id,
            name=payload.name.strip(),
            model_id=payload.model_name_or_path,
            runner_kind=payload.runner_kind,
            requested_agent_id=requested_agent.id if requested_agent else None,
            config_json=training_config.public_dict(),
            idempotency_key=idempotency_key,
            max_runtime_seconds=payload.max_runtime_seconds,
            reserved_gpu_seconds=reserved_seconds,
            artifact_object_key=f"orgs/{actor.organization.id}/projects/{project.id}/artifacts/{new_id()}/adapter.tar.gz",
        )
        session.add(job)
        session.add(
            JobEvent(
                organization_id=actor.organization.id,
                job_id=job.id,
                event_type="status",
                message="Training run queued",
                data_json={"runner_kind": job.runner_kind},
            )
        )
        _audit(
            session,
            organization_id=actor.organization.id,
            user_id=actor.user.id,
            action="job.created",
            resource_type="training_job",
            resource_id=job.id,
            ip_address=_client_ip(request),
            detail={"runner_kind": job.runner_kind, "model_id": job.model_id},
        )
        try:
            session.commit()
        except IntegrityError as exc:
            session.rollback()
            if idempotency_key:
                prior = session.scalar(
                    select(TrainingJob).where(
                        TrainingJob.organization_id == actor.organization.id,
                        TrainingJob.idempotency_key == idempotency_key,
                    )
                )
                if prior:
                    return _serialize_job(prior, dataset=dataset, agent=requested_agent)
            raise HTTPException(409, "Training run could not be created") from exc
        return _serialize_job(job, dataset=dataset, agent=requested_agent)

    @app.get("/v1/jobs")
    def list_jobs(
        actor: CurrentActor,
        session: Db,
        project_id: str | None = None,
        status: str | None = None,
        limit: int = Query(50, ge=1, le=200),
    ) -> list[dict[str, Any]]:
        query = select(TrainingJob).where(TrainingJob.organization_id == actor.organization.id)
        if project_id:
            query = query.where(TrainingJob.project_id == project_id)
        if status:
            query = query.where(TrainingJob.status == status)
        jobs = session.scalars(query.order_by(TrainingJob.created_at.desc()).limit(limit)).all()
        dataset_ids = {job.dataset_id for job in jobs}
        agent_ids = {job.assigned_agent_id or job.requested_agent_id for job in jobs if job.assigned_agent_id or job.requested_agent_id}
        datasets = {item.id: item for item in session.scalars(select(Dataset).where(Dataset.id.in_(dataset_ids))).all()} if dataset_ids else {}
        agents = {item.id: item for item in session.scalars(select(Agent).where(Agent.id.in_(agent_ids))).all()} if agent_ids else {}
        return [
            _serialize_job(job, dataset=datasets.get(job.dataset_id), agent=agents.get(job.assigned_agent_id or job.requested_agent_id))
            for job in jobs
        ]

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, actor: CurrentActor, session: Db) -> dict[str, Any]:
        job = session.scalar(
            select(TrainingJob).where(TrainingJob.id == job_id, TrainingJob.organization_id == actor.organization.id)
        )
        if not job:
            raise HTTPException(404, "Training run not found")
        dataset = session.get(Dataset, job.dataset_id)
        agent = session.get(Agent, job.assigned_agent_id or job.requested_agent_id) if (job.assigned_agent_id or job.requested_agent_id) else None
        result = _serialize_job(job, dataset=dataset, agent=agent)
        events = session.scalars(
            select(JobEvent).where(JobEvent.job_id == job.id).order_by(JobEvent.created_at.desc()).limit(200)
        ).all()
        result["events"] = [
            {
                "id": event.id,
                "type": event.event_type,
                "level": event.level,
                "message": event.message,
                "data": event.data_json,
                "created_at": event.created_at.isoformat(),
            }
            for event in reversed(events)
        ]
        return result

    @app.post("/v1/jobs/{job_id}/actions")
    def job_action(job_id: str, payload: JobAction, request: Request, actor: CurrentActor, session: Db) -> dict[str, Any]:
        job = session.scalar(
            select(TrainingJob).where(TrainingJob.id == job_id, TrainingJob.organization_id == actor.organization.id)
        )
        if not job:
            raise HTTPException(404, "Training run not found")
        if job.status in _TERMINAL_STATUSES:
            raise HTTPException(409, "Training run has already finished")
        if payload.action == "cancel":
            job.desired_state = "cancelled"
            if job.status == "queued":
                job.status = "cancelled"
                job.finished_at = utcnow()
                job.reserved_gpu_seconds = 0
        elif payload.action == "pause":
            if job.runner_kind == "cloud":
                raise HTTPException(409, "Cloud runs cannot be paused safely; cancel and create a new run instead")
            job.desired_state = "paused"
        else:
            job.desired_state = "running"
        session.add(
            JobEvent(
                organization_id=actor.organization.id,
                job_id=job.id,
                event_type="status",
                message=f"{payload.action.capitalize()} requested",
            )
        )
        _audit(
            session,
            organization_id=actor.organization.id,
            user_id=actor.user.id,
            action=f"job.{payload.action}_requested",
            resource_type="training_job",
            resource_id=job.id,
            ip_address=_client_ip(request),
        )
        session.commit()
        return _serialize_job(job)

    @app.get("/v1/jobs/{job_id}/artifact")
    def artifact(job_id: str, actor: CurrentActor, session: Db) -> dict[str, Any]:
        job = session.scalar(
            select(TrainingJob).where(TrainingJob.id == job_id, TrainingJob.organization_id == actor.organization.id)
        )
        if not job or job.status != "succeeded" or not job.artifact_object_key or job.artifact_size_bytes is None:
            raise HTTPException(404, "Training artifact is not available")
        url = state.storage.presign_get(job.artifact_object_key)
        if url:
            return {"url": url, "expires_in": settings.s3_presign_seconds}
        return {"url": f"{settings.public_url.rstrip('/')}/v1/jobs/{job.id}/artifact/file", "expires_in": None}

    @app.get("/v1/jobs/{job_id}/artifact/file")
    def artifact_file(job_id: str, actor: CurrentActor, session: Db) -> FileResponse:
        job = session.scalar(
            select(TrainingJob).where(TrainingJob.id == job_id, TrainingJob.organization_id == actor.organization.id)
        )
        if not job or job.status != "succeeded" or not job.artifact_object_key or job.artifact_size_bytes is None:
            raise HTTPException(404, "Training artifact is not available")
        path = state.storage.local_path(job.artifact_object_key)
        if not path or not path.exists():
            raise HTTPException(404, "Training artifact is missing")
        return FileResponse(path, filename=f"{job.name}-adapter.tar.gz", media_type="application/gzip")

    @app.delete("/v1/jobs/{job_id}/artifact", status_code=204)
    async def delete_artifact(job_id: str, request: Request, actor: CurrentActor, session: Db) -> Response:
        job = session.scalar(
            select(TrainingJob).where(
                TrainingJob.id == job_id,
                TrainingJob.organization_id == actor.organization.id,
            )
        )
        if not job or job.status != "succeeded" or not job.artifact_object_key or job.artifact_size_bytes is None:
            raise HTTPException(404, "Training artifact is not available")
        if job.created_by != actor.user.id:
            require_role(actor, "owner", "admin")
        object_key = job.artifact_object_key
        job.artifact_size_bytes = None
        job.artifact_sha256 = None
        _audit(
            session,
            organization_id=actor.organization.id,
            user_id=actor.user.id,
            action="job.artifact_deleted",
            resource_type="training_job",
            resource_id=job.id,
            ip_address=_client_ip(request),
        )
        session.commit()
        await asyncio.to_thread(state.storage.delete, object_key)
        return Response(status_code=204)

    @app.get("/v1/overview")
    def overview(actor: CurrentActor, session: Db) -> dict[str, Any]:
        period_start = _usage_period_start()
        used = session.scalar(
            select(func.coalesce(func.sum(UsageRecord.quantity_seconds), 0)).where(
                UsageRecord.organization_id == actor.organization.id,
                UsageRecord.occurred_at >= period_start,
            )
        ) or 0
        reserved = session.scalar(
            select(func.coalesce(func.sum(TrainingJob.reserved_gpu_seconds), 0)).where(
                TrainingJob.organization_id == actor.organization.id,
                TrainingJob.runner_kind == "cloud",
                TrainingJob.status.in_(_ACTIVE_STATUSES),
            )
        ) or 0
        jobs = session.scalars(
            select(TrainingJob)
            .where(TrainingJob.organization_id == actor.organization.id)
            .order_by(TrainingJob.created_at.desc())
            .limit(10)
        ).all()
        agents = session.scalars(
            select(Agent).where(
                Agent.organization_id == actor.organization.id,
                Agent.kind == "local",
                Agent.revoked_at.is_(None),
            )
        ).all()
        datasets_count = session.scalar(
            select(func.count()).select_from(Dataset).where(Dataset.organization_id == actor.organization.id)
        ) or 0
        return {
            "usage": {
                "gpu_seconds_used": int(used),
                "gpu_seconds_reserved": int(reserved),
                "gpu_seconds_limit": actor.organization.gpu_seconds_limit,
                "storage_bytes_used": _storage_bytes_used(session, actor.organization.id),
                "storage_bytes_limit": actor.organization.storage_bytes_limit,
                "period_start": period_start.isoformat(),
            },
            "counts": {
                "datasets": datasets_count,
                "agents_online": sum(1 for item in agents if _serialize_agent(item)["status"] == "online"),
                "active_jobs": sum(1 for job in jobs if job.status in _ACTIVE_STATUSES),
                "completed_jobs": session.scalar(
                    select(func.count()).select_from(TrainingJob).where(
                        TrainingJob.organization_id == actor.organization.id,
                        TrainingJob.status == "succeeded",
                    )
                ) or 0,
            },
            "jobs": [_serialize_job(job) for job in jobs],
            "cloud_enabled": settings.managed_cloud_enabled,
        }

    @app.get("/v1/audit-events")
    def audit_events(
        actor: CurrentActor,
        session: Db,
        limit: int = Query(100, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        require_role(actor, "owner", "admin")
        records = session.scalars(
            select(AuditEvent)
            .where(AuditEvent.organization_id == actor.organization.id)
            .order_by(AuditEvent.created_at.desc())
            .limit(limit)
        ).all()
        return [
            {
                "id": record.id,
                "action": record.action,
                "resource_type": record.resource_type,
                "resource_id": record.resource_id,
                "actor_user_id": record.actor_user_id,
                "actor_agent_id": record.actor_agent_id,
                "ip_address": record.ip_address,
                "detail": record.detail_json,
                "created_at": record.created_at.isoformat(),
            }
            for record in records
        ]

    def verify_lease(session: Session, agent: Agent, job_id: str, lease_token: str | None) -> TrainingJob:
        if not lease_token:
            raise HTTPException(401, "Lease token required")
        job = session.scalar(
            select(TrainingJob).where(
                TrainingJob.id == job_id,
                TrainingJob.organization_id == agent.organization_id,
                TrainingJob.assigned_agent_id == agent.id,
            )
        )
        now = datetime.now(UTC)
        if (
            not job
            or not job.lease_digest
            or not secrets_compare(job.lease_digest, token_digest(lease_token))
            or (_as_utc(job.lease_expires_at) or now) <= now
        ):
            raise HTTPException(409, "Job lease is invalid or expired")
        return job

    @app.post("/v1/agent/heartbeat")
    def agent_heartbeat(payload: AgentHeartbeat, agent: CurrentAgent, session: Db) -> dict[str, Any]:
        agent.status = "online"
        agent.version = payload.version
        agent.capabilities_json = payload.capabilities
        agent.last_heartbeat_at = utcnow()
        session.commit()
        return {"ok": True, "server_time": utcnow().isoformat()}

    @app.post("/v1/agent/lease", response_model=None)
    def lease_job(agent: CurrentAgent, session: Db) -> Response | dict[str, Any]:
        now = datetime.now(UTC)
        session.execute(
            update(TrainingJob)
            .where(
                TrainingJob.organization_id == agent.organization_id,
                TrainingJob.runner_kind == "local",
                TrainingJob.status.in_({"running", "paused"}),
                TrainingJob.lease_expires_at.is_not(None),
                TrainingJob.lease_expires_at < now,
            )
            .values(status="queued", assigned_agent_id=None, lease_digest=None, lease_expires_at=None)
        )
        conditions = [
            TrainingJob.organization_id == agent.organization_id,
            TrainingJob.runner_kind == agent.kind,
            TrainingJob.status == "queued",
            TrainingJob.desired_state == "running",
            or_(TrainingJob.requested_agent_id.is_(None), TrainingJob.requested_agent_id == agent.id),
        ]
        if agent.target_job_id:
            conditions.append(TrainingJob.id == agent.target_job_id)
        query = select(TrainingJob).where(*conditions).order_by(TrainingJob.created_at.asc()).limit(1)
        if session.bind and session.bind.dialect.name == "postgresql":
            query = query.with_for_update(skip_locked=True)
        job = session.scalar(query)
        if not job:
            agent.last_heartbeat_at = utcnow()
            agent.status = "online"
            session.commit()
            return Response(status_code=204)
        lease_token = new_lease_token()
        job.assigned_agent_id = agent.id
        job.lease_digest = token_digest(lease_token)
        job.lease_expires_at = now + timedelta(seconds=settings.agent_lease_seconds)
        job.status = "running"
        if not job.started_at:
            job.started_at = now
        agent.status = "busy"
        agent.last_heartbeat_at = now
        session.add(
            JobEvent(
                organization_id=job.organization_id,
                job_id=job.id,
                event_type="status",
                message=f"Run leased to {agent.name}",
                data_json={"agent_id": agent.id, "agent_kind": agent.kind},
            )
        )
        dataset = session.get(Dataset, job.dataset_id)
        if not dataset:
            job.status = "failed"
            job.error_message = "Dataset record is missing"
            job.finished_at = now
            session.commit()
            return Response(status_code=204)
        hf_credential = session.scalar(
            select(Credential).where(Credential.user_id == job.created_by, Credential.provider == "huggingface")
        )
        organization = session.get(Organization, job.organization_id)
        max_artifact_bytes = 0
        if organization:
            max_artifact_bytes = min(
                settings.upload_limit_bytes,
                max(0, organization.storage_bytes_limit - _storage_bytes_used(session, organization.id)),
            )
        session.commit()
        dataset_url = state.storage.presign_get(dataset.object_key)
        if not dataset_url:
            dataset_url = f"{settings.public_url.rstrip('/')}/v1/agent/jobs/{job.id}/dataset"
        artifact_url = state.storage.presign_put(job.artifact_object_key or "", content_type="application/gzip")
        return {
            "job_id": job.id,
            "lease_token": lease_token,
            "lease_seconds": settings.agent_lease_seconds,
            "desired_state": job.desired_state,
            "training_config": job.config_json,
            "dataset": {
                "name": dataset.name,
                "format": dataset.format_name,
                "file_name": f"{dataset.name}{Path(dataset.original_filename).suffix.lower()}",
                "sha256": dataset.sha256,
                "size_bytes": dataset.size_bytes,
                "url": dataset_url,
                "requires_agent_auth": state.storage.backend == "local",
            },
            "artifact": {
                "url": artifact_url,
                "requires_agent_auth": state.storage.backend == "local",
                "object_key": job.artifact_object_key,
            },
            "huggingface_token": state.secret_box.decrypt(hf_credential.encrypted_value) if hf_credential else None,
            "max_runtime_seconds": min(job.max_runtime_seconds, settings.cloud_max_runtime_seconds)
            if job.runner_kind == "cloud"
            else job.max_runtime_seconds,
            "max_artifact_bytes": max_artifact_bytes,
        }

    @app.get("/v1/agent/jobs/{job_id}/dataset")
    def agent_dataset(
        job_id: str,
        agent: CurrentAgent,
        session: Db,
        lease_token: Annotated[str | None, Header(alias="X-Abiotic-Lease")] = None,
    ) -> FileResponse:
        job = verify_lease(session, agent, job_id, lease_token)
        dataset = session.get(Dataset, job.dataset_id)
        path = state.storage.local_path(dataset.object_key) if dataset else None
        if not path or not path.exists():
            raise HTTPException(404, "Dataset object is missing")
        return FileResponse(path, filename=dataset.original_filename, media_type="application/json")

    @app.post("/v1/agent/jobs/{job_id}/events")
    def agent_event(
        job_id: str,
        payload: AgentEvent,
        agent: CurrentAgent,
        session: Db,
        lease_token: Annotated[str | None, Header(alias="X-Abiotic-Lease")] = None,
    ) -> dict[str, Any]:
        job = verify_lease(session, agent, job_id, lease_token)
        job.lease_expires_at = datetime.now(UTC) + timedelta(seconds=settings.agent_lease_seconds)
        if payload.progress is not None:
            job.progress = payload.progress
        if payload.metrics:
            job.metrics_json = {**(job.metrics_json or {}), **payload.metrics}
        if payload.message:
            combined = ((job.log_tail or "") + "\n" + payload.message).strip()
            job.log_tail = combined[-65_536:]
        if job.desired_state == "paused" and job.status == "running":
            job.status = "paused"
        elif job.desired_state == "running" and job.status == "paused":
            job.status = "running"
        session.add(
            JobEvent(
                organization_id=job.organization_id,
                job_id=job.id,
                event_type=payload.event_type,
                level=payload.level,
                message=payload.message[-16_000:],
                data_json=payload.metrics,
            )
        )
        agent.last_heartbeat_at = utcnow()
        session.commit()
        return {"ok": True, "desired_state": job.desired_state, "lease_seconds": settings.agent_lease_seconds}

    @app.put("/v1/agent/jobs/{job_id}/artifact")
    async def agent_artifact(
        job_id: str,
        agent: CurrentAgent,
        session: Db,
        lease_token: Annotated[str | None, Header(alias="X-Abiotic-Lease")] = None,
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        job = verify_lease(session, agent, job_id, lease_token)
        if state.storage.backend != "local":
            raise HTTPException(409, "Use the signed object-storage URL for this deployment")
        digest = hashlib.sha256()
        total = 0
        temp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as handle:
                temp_path = Path(handle.name)
                while chunk := await file.read(8 * 1024 * 1024):
                    total += len(chunk)
                    if total > settings.upload_limit_bytes:
                        raise HTTPException(413, "Artifact exceeds the local deployment upload limit")
                    digest.update(chunk)
                    handle.write(chunk)
            await asyncio.to_thread(
                state.storage.put_path,
                job.artifact_object_key or "",
                temp_path,
                content_type="application/gzip",
            )
            return {"size_bytes": total, "sha256": digest.hexdigest()}
        finally:
            await file.close()
            if temp_path:
                temp_path.unlink(missing_ok=True)

    @app.post("/v1/agent/jobs/{job_id}/finish")
    def agent_finish(
        job_id: str,
        payload: AgentFinish,
        agent: CurrentAgent,
        session: Db,
        lease_token: Annotated[str | None, Header(alias="X-Abiotic-Lease")] = None,
    ) -> dict[str, Any]:
        job = verify_lease(session, agent, job_id, lease_token)
        if job.status in _TERMINAL_STATUSES:
            return {"ok": True, "status": job.status}
        final_status = payload.status
        final_error = payload.error
        if payload.status == "succeeded":
            if payload.artifact_size_bytes is None or payload.artifact_sha256 is None:
                raise HTTPException(400, "Successful runs must report artifact size and SHA-256")
            head = state.storage.head(job.artifact_object_key or "")
            if not head:
                raise HTTPException(409, "Upload the training artifact before completing the run")
            if int(head["size"]) != payload.artifact_size_bytes:
                raise HTTPException(409, "Artifact size does not match uploaded object")
            organization_query = select(Organization).where(Organization.id == job.organization_id)
            if session.bind and session.bind.dialect.name == "postgresql":
                organization_query = organization_query.with_for_update()
            organization = session.scalar(organization_query)
            artifact_size = int(head["size"])
            if not organization:
                raise HTTPException(404, "Workspace not found")
            if _storage_bytes_used(session, organization.id) + artifact_size > organization.storage_bytes_limit:
                if job.artifact_object_key:
                    state.storage.delete(job.artifact_object_key)
                final_status = "failed"
                final_error = "Training completed, but its artifact exceeded the workspace storage allowance"
            else:
                job.artifact_size_bytes = artifact_size
                job.artifact_sha256 = payload.artifact_sha256
                job.progress = 1.0
        else:
            if job.artifact_object_key:
                state.storage.delete(job.artifact_object_key)
        finished = datetime.now(UTC)
        job.status = final_status
        job.error_message = final_error
        job.metrics_json = {**(job.metrics_json or {}), **payload.metrics}
        job.finished_at = finished
        started = _as_utc(job.started_at)
        billing_started = started
        if job.runner_kind == "cloud":
            billing_started = _as_utc(job.provider_allocated_at) or _as_utc(agent.created_at) or started
        elapsed = max(0, int((finished - billing_started).total_seconds())) if billing_started else 0
        job.billed_gpu_seconds = (job.billed_gpu_seconds or 0) + elapsed
        if job.runner_kind == "cloud" and elapsed > 0:
            usage_reference = f"{job.id}:completion:{job.dispatch_attempts}"
            if not session.scalar(select(UsageRecord.id).where(UsageRecord.reference == usage_reference)):
                session.add(
                    UsageRecord(
                        organization_id=job.organization_id,
                        job_id=job.id,
                        provider=job.provider or "runpod",
                        provider_resource_id=job.provider_resource_id,
                        quantity_seconds=elapsed,
                        cost_per_hour=job.provider_cost_per_hour,
                        source="completion",
                        reference=usage_reference,
                        occurred_at=finished,
                    )
                )
        job.reserved_gpu_seconds = 0
        job.lease_digest = None
        job.lease_expires_at = None
        agent.status = "online"
        agent.last_heartbeat_at = finished
        session.add(
            JobEvent(
                organization_id=job.organization_id,
                job_id=job.id,
                event_type="status",
                level="error" if final_status == "failed" else "info",
                message=f"Training run {final_status}",
                data_json=payload.metrics,
            )
        )
        _audit(
            session,
            organization_id=job.organization_id,
            agent_id=agent.id,
            action=f"job.{final_status}",
            resource_type="training_job",
            resource_id=job.id,
            detail={"gpu_seconds": job.billed_gpu_seconds},
        )
        session.commit()
        return {"ok": True, "status": final_status}

    return app


def secrets_compare(first: str, second: str) -> bool:
    import hmac

    return hmac.compare_digest(first, second)
