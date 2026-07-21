# Security policy

## Reporting a vulnerability

Do not open a public issue for a suspected vulnerability. Send a private report to the deployment operator with:

- the affected version and endpoint;
- reproduction steps that avoid accessing other customers' data;
- the expected and observed behavior;
- any evidence needed to assess severity.

The operator should acknowledge a report within two business days, preserve relevant audit events, and rotate affected credentials before publishing details.

## Supported versions

Abiotic Mind follows the current `main` release until stable version branches are published. Production operators must keep PostgreSQL, Redis, the object store, the API image, and the GPU runner image patched.

## Security boundaries

- Web users authenticate with short-lived JWT access tokens and rotated, HTTP-only refresh cookies. Reuse of an invalidated refresh token revokes its entire session family.
- Google sign-in verifies the provider-signed ID token's signature, issuer, audience, expiry, stable subject, and verified email before issuing an Abiotic Mind session. Raw Google credentials are not stored. Automatic linking to an existing password account is limited to Gmail and verified Google Workspace identities; accounts on other email domains are not auto-linked and retain password sign-in.
- Passwords use Argon2id. Email verification and password-reset links are single-use and stored only as SHA-256 digests.
- Every database query that returns customer data is scoped to an organization.
- Local and cloud agents receive revocable tokens. Cloud tokens are single-job and time-limited.
- Hugging Face tokens are encrypted at rest and released only to the authenticated runner leasing the owner's job.
- Dataset and artifact object access uses short-lived signed URLs in production.
- LLaMA-Factory is invoked with an argument array; model, dataset, template, output, and numeric configuration values are validated before execution.
- `trust_remote_code` is disabled by default. Production also validates Hugging Face repository metadata and requires safetensors weights unless an operator explicitly changes that policy.
- Published runner images are intended to be referenced by immutable digest. Release automation emits software bills of materials and provenance attestations.
- Runner process output is bounded in memory, cancellation escalates from termination to a forced kill, and stale workspaces are removed before a retried lease starts.
- The LM Studio bridge binds only to loopback and rejects non-loopback upstream URLs. It is an evaluation boundary and never receives SaaS credentials.

## Public SaaS threat model

Treat the API, dispatcher, database, Redis, object store, SMTP account, image registry, and GPU-provider account as separate trust zones. The API must not receive the RunPod control key; the dispatcher must not receive JWT, SMTP, Redis, Hugging Face, or object-storage credentials. Restrict network paths and service identities to the minimum required for each role.

Customer content is untrusted. Keep model remote code disabled, scan uploaded data and produced archives according to your organization policy, enforce request and object-size limits at the edge, and run GPU workers without privileged containers or host mounts. Never place multiple customers' active jobs in the same worker container.

Model weights, datasets, and produced adapters can carry license, privacy, export-control, and supply-chain obligations. The operator must publish acceptable-use and retention policies and provide a process for deletion and legal requests before opening registration to the public.

## Operator responsibilities

Place the API behind TLS, keep secrets in a managed secret store, restrict database and Redis network access, enable encrypted backups, configure object-retention rules, and alert on repeated authentication failures, failed cloud releases, quota spikes, and stale runners.

Only trust proxy forwarding headers from known load-balancer addresses. Set the allowed hosts and browser origins explicitly, keep secure cookies enabled, and terminate TLS at a maintained edge that enforces upload limits and timeouts.

Keep provider-side spend limits and alerts in addition to application quotas. Reconcile running Pods independently so a database, dispatcher, or provider timeout cannot leave unnoticed billable capacity. Test restoration, key rotation, tenant offboarding, object deletion, and incident response before accepting paying customers.

Abiotic Mind records usage and enforces operator-granted entitlements; it is not a payment processor or tax system. A public deployment must connect an external billing system to the audited entitlement transaction and must not grant cloud time merely because a signup succeeded.
