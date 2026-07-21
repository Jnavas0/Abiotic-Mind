# Abiotic Mind

Abiotic Mind is an open-source, multi-tenant control plane for fine-tuning language models on local or managed cloud GPUs. It combines a professional React workspace with a FastAPI control plane, signed GPU agents, LLaMA-Factory, Hugging Face, PostgreSQL, Redis, and S3-compatible object storage.

This repository contains working execution code, not a simulated trainer. A queued job is leased by an authenticated agent, downloads a checksum-verified dataset, generates a reviewed LLaMA-Factory configuration, runs `llamafactory-cli train` without shell interpolation, uploads a compressed adapter artifact, and reports structured metrics back to the organization workspace.

## Capabilities

- Public account registration with Argon2id passwords or verified Google identity, short-lived JWT access tokens, rotated HTTP-only refresh sessions, refresh-reuse family revocation, verified email, and password recovery.
- Organization isolation for users, projects, datasets, credentials, agents, jobs, events, artifacts, quotas, and audit records.
- Streaming validation for JSON and JSONL supervised, pre-training, chosen/rejected preference, and KTO feedback datasets.
- Live Hugging Face model discovery and encrypted user tokens for private or gated repositories.
- LoRA, QLoRA, freeze, and full fine-tuning through LlamaFactory `v0.9.5`, pinned to its signed release commit. QLoRA includes pinned bitsandbytes `0.49.2`.
- SFT, pre-training, DPO, KTO, and ORPO configuration with bounded parameters and `trust_remote_code` disabled by default.
- Revocable local GPU agents for Windows, macOS, and Linux. Agents make outbound HTTPS requests and need no inbound port.
- Managed RunPod GPU execution through a provider adapter, isolated one-job agent credentials, capacity retry, crash-safe Pod discovery, stale-lease recovery, quota reservation, allocation-to-release usage metering, an auditable per-period ledger, cost estimation, and automatic Pod release.
- Signed S3-compatible dataset downloads and artifact uploads, with a local-storage fallback for development.
- Live progress, metrics, logs, pause/resume for local runs, cancellation, artifact retention controls, GPU/storage allowances, and audit events.
- A loopback-only LM Studio bridge for discovering and evaluating locally loaded GGUF models.
- Alembic migrations, CI vulnerability gates, release images with SBOM/provenance attestations, multi-tenant integration tests, security headers, Redis abuse limits, authenticated metrics, and production-startup safety checks.

## Architecture

```mermaid
flowchart TD
    UI[Abiotic Mind web app] --> API[Multi-tenant control plane]
    API --> PG[(PostgreSQL)]
    API --> R[(Redis)]
    API --> S3[(S3 object storage)]
    API --> D[Cloud dispatcher]
    D --> RP[RunPod GPU Pod]
    API <-->|signed lease| LA[Local GPU agent]
    RP --> LF[LLaMA-Factory]
    LA --> LF
    LF --> HF[Hugging Face Hub]
    UI -->|loopback only| LM[LM Studio bridge]
```

The control plane never connects into a customer's workstation. Local agents poll over HTTPS, lease only jobs from their organization, and renew an expiring job token while training. Cloud agents receive a time-limited token restricted to one job.

## Run a development stack

### Control plane

The smallest local setup uses SQLite and local object storage:

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r engine/requirements.txt
export ABIOTIC_JWT_SIGNING_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export PYTHONPATH="$PWD/engine"
python engine/api.py
```

In a second terminal:

```bash
npm ci
npm run dev
```

Open the printed frontend URL, create an account, upload a dataset, and enroll a runner. Development mode marks new email addresses verified because SMTP is optional; production refuses that configuration.

### Enable Google sign-in

Create an OAuth 2.0 **Web application** client in Google Cloud, configure the consent screen, and add each exact frontend scheme and host under **Authorized JavaScript origins** (for example, `https://app.abiotic.example`). Set the resulting public client ID on the API:

```dotenv
ABIOTIC_GOOGLE_CLIENT_ID=123456789-example.apps.googleusercontent.com
```

The frontend discovers the client ID from the control plane and renders Google's official button. Google returns a signed ID token to the browser; the browser sends it over HTTPS to Abiotic Mind, which verifies the signature, issuer, expiry, and audience before creating its own short-lived session. The raw Google credential is never persisted. Existing password accounts are auto-linked only when Google is authoritative for the email (Gmail or a verified Google Workspace domain); accounts using other email domains retain password sign-in to avoid unsafe email-based linking.

### PostgreSQL, Redis, and S3-compatible storage

Copy the example settings and replace every placeholder:

```bash
cp deploy/.env.example deploy/.env
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
docker compose --profile local-storage --env-file deploy/.env -f deploy/docker-compose.yml up --build
```

For a local-only Compose evaluation, set these values in `deploy/.env`:

```dotenv
ABIOTIC_ENVIRONMENT=development
ABIOTIC_PUBLIC_URL=http://127.0.0.1:7331
ABIOTIC_ALLOWED_ORIGINS=http://localhost:3000
ABIOTIC_COOKIE_SECURE=false
ABIOTIC_S3_PRESIGN_ENDPOINT_URL=http://127.0.0.1:9000
ABIOTIC_REQUIRE_VERIFIED_EMAIL=false
```

MinIO is isolated behind the `local-storage` profile and is only for development or self-hosted evaluation. Use a supported managed S3 service for a public deployment.

## How to use Abiotic Mind

Once the API and web app are running, the normal workflow is:

1. **Create a workspace.** Register with email and password, or use Google when the operator has configured it. The first user owns a new organization and default project.
2. **Choose model access.** Public Hugging Face models need no token. For private or gated weights, open **Settings**, add a fine-grained read token, and let Abiotic Mind verify and encrypt it.
3. **Add training data.** Open **Datasets**, choose the default project, and upload JSON or JSONL in one of the supported formats below. Abiotic Mind validates every row, calculates a checksum, and shows a sample before a GPU receives it.
4. **Provide compute.** For your own GPU, open **Runners**, create a one-time enrollment token, and run the displayed setup command on that machine. For managed compute, the deployment operator must enable cloud training and customer GPU allowance.
5. **Select a model.** Open **Models**, search Hugging Face, review the repository metadata, and select the model to train.
6. **Configure training.** Open **Training**, select the dataset and local or cloud runner, then choose SFT, pre-training, DPO, KTO, or ORPO plus LoRA, QLoRA, freeze, or full fine-tuning. Start with LoRA or QLoRA unless you know the workload needs full tuning.
7. **Monitor and export.** **Overview** shows queue state, progress, loss, logs, runtime, usage, and estimated cloud cost. A successful run exposes its checksum-tracked adapter artifact for download; delete artifacts and datasets there when retention is no longer required.
8. **Evaluate locally.** Start the loopback LM Studio bridge, open **Evaluate**, select a model loaded in LM Studio, and compare prompts without sending the inference request through the SaaS control plane.

For a first smoke test, use a small public model such as `Qwen/Qwen2.5-0.5B-Instruct`, the one-line OpenAI-messages dataset shown below, one local runner, SFT, and LoRA. Confirm that the job leases, reports progress, and publishes an adapter before enabling paid cloud capacity.

## Hosting

The web interface is deployed with OpenAI Sites. GitHub Pages is not a suitable primary host because Abiotic Mind needs runtime routing plus a separate authenticated API, database, Redis, object storage, and GPU dispatcher. For public SaaS, deploy the containerized control plane behind HTTPS on a platform that supports long-running services and private networking, then build the frontend with `NEXT_PUBLIC_ABIOTIC_API_URL` pointing at that API.

The minimum production topology is:

- the web interface on OpenAI Sites or another CDN-backed JavaScript host;
- the API and dispatcher as separate container services;
- managed PostgreSQL and Redis on private networks;
- managed S3-compatible storage with versioning and lifecycle rules;
- an SMTP provider, Google OAuth web client, secrets manager, monitoring, backups, and an HTTPS edge;
- local agents for customer-owned GPUs and an isolated cloud runner image for managed GPUs.

Do not expose PostgreSQL, Redis, MinIO, the dispatcher, or a local LM Studio bridge to the public internet. The public edge should route only the frontend and API, enforce upload limits and timeouts, and preserve the API's trusted-origin and secure-cookie settings.

## Enroll a local GPU runner

Open **Runners**, name the machine, and create a one-time token. The UI provides exact Bash and PowerShell commands. The manual equivalent on macOS or Linux is:

```bash
export ABIOTIC_CONTROL_PLANE_URL="https://api.example.com"
export ABIOTIC_AGENT_TOKEN="am_agent_..."
./scripts/setup-engine.sh
./scripts/start-agent.sh
```

On Windows PowerShell:

```powershell
$env:ABIOTIC_CONTROL_PLANE_URL="https://api.example.com"
$env:ABIOTIC_AGENT_TOKEN="am_agent_..."
.\scripts\setup-engine.ps1
.\scripts\start-agent.ps1
```

The setup script installs the application requirements and the pinned LLaMA-Factory release. NVIDIA CUDA is recommended for training. Apple Silicon can run compatible small-model workloads supported by the underlying stack, but the default cloud runner is CUDA-based.

The agent stores model caches and job workspaces under `~/.abiotic-mind-agent`. Set `ABIOTIC_AGENT_HOME` to use another volume. Set `ABIOTIC_RETAIN_WORKSPACES=false` to remove successful job workspaces after their artifact is uploaded.

## Enable managed cloud GPUs

1. Build and publish `engine/Dockerfile.runner` to a registry your provider can pull. Configure the resulting immutable `@sha256:` reference, not a mutable tag. Tagged GitHub releases publish API and runner images with SBOM and provenance attestations.
2. Create a RunPod API key with only the Pod permissions the dispatcher needs.
3. Set `ABIOTIC_CLOUD_TRAINING_ENABLED=true` on the API. Set `ABIOTIC_CLOUD_PROVIDER=runpod`, `ABIOTIC_RUNPOD_API_KEY`, and `ABIOTIC_RUNPOD_IMAGE` only on the dispatcher.
4. Make the API URL and S3 signed URLs reachable from the Pod.
5. Start the dispatcher:

```bash
docker compose --env-file deploy/.env -f deploy/docker-compose.yml --profile cloud up --build
```

The dispatcher uses RunPod's versioned REST API. Full job IDs produce deterministic Pod names, so it can reconnect after a process crash or an ambiguous provider timeout instead of allocating a duplicate GPU. Exited historical Pods are ignored. Terminal and dead-lease runs are reconciled until the Pod is deleted and its job-scoped token is revoked. Every billable attempt is written to the monthly usage ledger, including failed capacity and recovery paths. Keep provider-side spend limits and alerts enabled as an independent safety boundary.

### Grant customer entitlements

Production signups receive no managed GPU time unless an operator explicitly enables promotional credit. Grant a paid or contracted entitlement from the API container after the external billing system confirms it:

```bash
docker compose --env-file deploy/.env -f deploy/docker-compose.yml exec api \
  python -m abiotic_mind.admin set-entitlement \
  --organization customer-slug \
  --plan professional \
  --gpu-seconds 144000 \
  --storage-bytes 53687091200
```

The update is row-locked and audit-recorded. GPU seconds are a monthly allowance backed by timestamped usage records rather than job creation dates, so runs spanning a period boundary cannot disappear from metering. Abiotic Mind deliberately does not expose a customer-callable quota endpoint. Payment collection and tax handling remain deployment-specific; connect those systems to this operator command or the same database entitlement transaction before selling cloud capacity.

## LM Studio

LM Studio is an inference and evaluation source, not the source of Transformer weights used for training.

1. Load a GGUF model in LM Studio and start its local server on port `1234`.
2. Trust the frontend origin for the loopback bridge, then start it on `127.0.0.1:7332`:

```bash
export ABIOTIC_UI_ORIGINS="https://app.example.com,http://localhost:3000"
./scripts/start-engine.sh
```

3. Open **Evaluate** and discover the loaded models.

The bridge rejects non-loopback LM Studio URLs and does not expose a public listener.

## Dataset formats

OpenAI messages:

```json
{"messages":[{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi"}]}
```

Alpaca:

```json
{"instruction":"Summarize the note.","input":"The note text.","output":"The summary."}
```

ShareGPT uses a `conversations` array with `from` and `value`; pre-training data uses a non-empty `text` field. Every row is validated. The API records byte size and SHA-256 before storing the object.

## Production configuration

`ABIOTIC_ENVIRONMENT=production` fails closed unless all role-appropriate safeguards are present. The API requires:

- PostgreSQL and Redis are configured;
- JWT, Fernet, and metrics bearer keys are independently set;
- S3-compatible storage is configured;
- the API and frontend URLs use HTTPS;
- refresh cookies are secure, browser origins and HTTP hosts are explicit, and refresh rotation requests have a trusted origin;
- verified email is required, SMTP is configured, and a Google OAuth web client ID is set;
- Hugging Face repositories are validated before GPU dispatch and safetensors weights are required by default.
- trusted proxy addresses are explicit, browser origins use HTTPS, and object-storage buckets cannot be auto-created at runtime.

The dispatcher has a reduced secret set: PostgreSQL, the public API URL, a least-privilege RunPod key, and a digest-pinned runner image. It does not receive JWT, SMTP, Hugging Face, Redis, or object-storage credentials.

Apply migrations before starting a non-containerized production API:

```bash
export PYTHONPATH="$PWD/engine"
alembic -c engine/alembic.ini upgrade head
python engine/api.py
```

The service exposes `/healthz` for liveness, `/readyz` for PostgreSQL/Redis/object-storage readiness, and bearer-protected `/metrics` for Prometheus.

Build the web app with its real public endpoints:

```bash
NEXT_PUBLIC_ABIOTIC_API_URL=https://api.example.com \
NEXT_PUBLIC_ABIOTIC_LOCAL_URL=http://127.0.0.1:7332 \
npm run build
```

Before accepting customers, also configure managed database backups and point-in-time recovery, object versioning and lifecycle rules, a reverse proxy or load balancer with request-size and timeout limits, centralized logs and metrics, provider spend limits, incident alerts, SMTP reputation controls, a privacy policy, terms for model and dataset licenses, a data-retention policy, and a tested restore procedure. The repository cannot provision those account-specific services without operator credentials.

## Required environment variables

| Area | Variables |
| --- | --- |
| Core | `ABIOTIC_ENVIRONMENT`, `ABIOTIC_RUNTIME_ROLE`, `ABIOTIC_PUBLIC_URL`, `ABIOTIC_FRONTEND_URL`, `ABIOTIC_ALLOWED_ORIGINS`, `ABIOTIC_ALLOWED_HOSTS` |
| Database | `ABIOTIC_DATABASE_URL`, `ABIOTIC_REDIS_URL` |
| Secrets | `ABIOTIC_JWT_SIGNING_KEY`, `ABIOTIC_ENCRYPTION_KEY`, `ABIOTIC_METRICS_BEARER_TOKEN` |
| Object storage | `ABIOTIC_STORAGE_BACKEND=s3`, `ABIOTIC_S3_BUCKET`, `ABIOTIC_S3_ACCESS_KEY_ID`, `ABIOTIC_S3_SECRET_ACCESS_KEY`; optional internal and public endpoint URLs |
| Email | `ABIOTIC_REQUIRE_VERIFIED_EMAIL=true`, `ABIOTIC_SMTP_HOST`, `ABIOTIC_SMTP_PORT`, `ABIOTIC_SMTP_FROM_ADDRESS`; optional username/password and STARTTLS |
| Google identity | `ABIOTIC_GOOGLE_CLIENT_ID` from an OAuth 2.0 Web application whose authorized JavaScript origins exactly match the frontend |
| Customer controls | `ABIOTIC_DEFAULT_GPU_SECONDS_LIMIT`, `ABIOTIC_DEFAULT_STORAGE_BYTES_LIMIT`, `ABIOTIC_VALIDATE_HUGGINGFACE_REPOSITORIES`, `ABIOTIC_REQUIRE_SAFETENSORS` |
| Cloud API | `ABIOTIC_CLOUD_TRAINING_ENABLED=true` (no provider secret on this service) |
| Cloud dispatcher | `ABIOTIC_RUNTIME_ROLE=dispatcher`, `ABIOTIC_CLOUD_PROVIDER=runpod`, `ABIOTIC_RUNPOD_API_KEY`, digest-pinned `ABIOTIC_RUNPOD_IMAGE`, optional allowed GPU types and recovery windows |

All settings are defined and bounded in `engine/abiotic_mind/settings.py`.

## Verification

```bash
npm run lint
npm test
PYTHONPATH=engine python -m unittest discover -s engine/tests -v
ABIOTIC_ENVIRONMENT=test ABIOTIC_DATABASE_URL=sqlite:////tmp/abiotic.db PYTHONPATH=engine alembic -c engine/alembic.ini upgrade head
```

The backend suite exercises tenant isolation, idempotent job creation, signed agent leases, per-run runtime limits, refresh-token theft response, checksum-verified dataset delivery, supervised and preference data, bounded runner logging, artifact publication/deletion, storage quotas, agent secret isolation, cloud-provider payload isolation, interrupted-dispatch recovery, auditable cloud usage, Google token verification and safe account linking, email verification, password recovery, and role-scoped production configuration safety.

## License

Abiotic Mind is MIT licensed. LLaMA-Factory is Apache-2.0. Model weights, datasets, CUDA components, cloud services, and LM Studio retain their own terms. Users and operators are responsible for reviewing every model and dataset license before training or redistributing artifacts.
