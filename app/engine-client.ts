export const API_URL = (process.env.NEXT_PUBLIC_ABIOTIC_API_URL ?? "http://127.0.0.1:7331").replace(/\/$/, "");
export const LOCAL_BRIDGE_URL = (process.env.NEXT_PUBLIC_ABIOTIC_LOCAL_URL ?? "http://127.0.0.1:7332").replace(/\/$/, "");

let accessToken: string | null = null;
let refreshPromise: Promise<boolean> | null = null;

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
    this.name = "ApiError";
  }
}

async function parseError(response: Response) {
  const raw = await response.text().catch(() => "");
  let payload: { detail?: string } | null = null;
  try { payload = JSON.parse(raw) as { detail?: string }; } catch { payload = null; }
  return payload?.detail || raw || `Request failed (${response.status})`;
}

async function refreshSession(): Promise<boolean> {
  if (refreshPromise) return refreshPromise;
  refreshPromise = fetch(`${API_URL}/v1/auth/refresh`, {
    method: "POST",
    credentials: "include",
  })
    .then(async (response) => {
      if (!response.ok) {
        accessToken = null;
        return false;
      }
      const token = await response.json() as TokenResponse;
      accessToken = token.access_token;
      return true;
    })
    .catch(() => false)
    .finally(() => { refreshPromise = null; });
  return refreshPromise;
}

async function request<T>(path: string, init: RequestInit = {}, retry = true): Promise<T> {
  const headers = new Headers(init.headers);
  if (accessToken) headers.set("Authorization", `Bearer ${accessToken}`);
  const response = await fetch(`${API_URL}${path}`, {
    ...init,
    headers,
    credentials: "include",
  });
  if (response.status === 401 && retry && !path.startsWith("/v1/auth/")) {
    if (await refreshSession()) return request<T>(path, init, false);
  }
  if (!response.ok) throw new ApiError(await parseError(response), response.status);
  if (response.status === 204) return undefined as T;
  return response.json() as Promise<T>;
}

function json(body: unknown): RequestInit {
  return { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

export type TokenResponse = { access_token: string; token_type: "bearer"; expires_in: number; verification_required?: boolean };

export type AuthProviders = {
  google: { enabled: boolean; client_id: string | null };
};

export type Profile = {
  user: { id: string; email: string; display_name: string; email_verified: boolean };
  organization: { id: string; name: string; slug: string; plan: string; role: string };
  organizations: Array<{ id: string; name: string; slug: string; role: string }>;
  projects: Array<{ id: string; name: string; slug: string }>;
};

export async function restoreSession(): Promise<Profile | null> {
  if (!await refreshSession()) return null;
  try { return await getProfile(); } catch { return null; }
}

export async function registerAccount(payload: {
  email: string; password: string; display_name: string; organization_name: string;
}): Promise<Profile> {
  const token = await request<TokenResponse>("/v1/auth/register", { method: "POST", ...json(payload) }, false);
  accessToken = token.access_token;
  if (token.verification_required) throw new ApiError("Workspace created. Check your email to verify the account before signing in.", 202);
  return getProfile();
}

export async function loginAccount(email: string, password: string): Promise<Profile> {
  const token = await request<TokenResponse>("/v1/auth/login", { method: "POST", ...json({ email, password }) }, false);
  accessToken = token.access_token;
  return getProfile();
}

export function getAuthProviders(): Promise<AuthProviders> {
  return request("/v1/auth/providers", {}, false);
}

export async function continueWithGoogle(credential: string, organizationName?: string): Promise<Profile> {
  const token = await request<TokenResponse>(
    "/v1/auth/google",
    { method: "POST", ...json({ credential, organization_name: organizationName || undefined }) },
    false,
  );
  accessToken = token.access_token;
  return getProfile();
}

export async function logoutAccount(): Promise<void> {
  try {
    await refreshSession();
    await request<void>("/v1/auth/logout", { method: "POST" }, false);
  } catch {
    // Local state is still cleared; the refresh cookie expires on its normal server-side schedule.
  } finally { accessToken = null; }
}

export function getProfile(): Promise<Profile> { return request("/v1/me"); }

export function verifyEmail(token: string): Promise<{ verified: boolean }> {
  return request("/v1/auth/verify-email", { method: "POST", ...json({ token }) }, false);
}

export function resendVerification(email: string): Promise<{ accepted: boolean }> {
  return request("/v1/auth/resend-verification", { method: "POST", ...json({ email }) }, false);
}

export function requestPasswordReset(email: string): Promise<{ accepted: boolean }> {
  return request("/v1/auth/forgot-password", { method: "POST", ...json({ email }) }, false);
}

export function resetPassword(token: string, password: string): Promise<{ reset: boolean }> {
  return request("/v1/auth/reset-password", { method: "POST", ...json({ token, password }) }, false);
}

export type HubModel = {
  id: string; downloads: number; likes: number; pipeline_tag?: string; private?: boolean; gated?: boolean; updated_at?: string;
};

export function searchHubModels(query: string): Promise<HubModel[]> {
  return request(`/v1/models/huggingface?q=${encodeURIComponent(query)}&limit=16`);
}

export type DatasetRecord = {
  id: string; project_id: string; name: string; file_name: string; format: string; rows: number; size_bytes: number;
  sha256: string; status: string; sample: Record<string, unknown>; created_at: string;
};

export function listDatasets(projectId?: string): Promise<DatasetRecord[]> {
  return request(`/v1/datasets${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`);
}

export function uploadDataset(projectId: string, name: string, file: File): Promise<DatasetRecord> {
  const form = new FormData();
  form.append("project_id", projectId);
  form.append("name", name);
  form.append("file", file);
  return request("/v1/datasets", { method: "POST", body: form });
}

export function deleteDataset(id: string): Promise<void> {
  return request(`/v1/datasets/${id}`, { method: "DELETE" });
}

export type AgentRecord = {
  id: string; name: string; kind: "local" | "cloud"; status: "online" | "offline" | "revoked";
  version?: string; capabilities: { gpus?: Array<{ name: string; memory_total_mb?: number }>; disk_free_bytes?: number; llamafactory?: string | null };
  last_heartbeat_at?: string; created_at: string;
};

export function listAgents(): Promise<AgentRecord[]> { return request("/v1/agents"); }

export function enrollAgent(name: string): Promise<{ agent: AgentRecord; token: string; control_plane_url: string; note: string }> {
  return request("/v1/agents", { method: "POST", ...json({ name }) });
}

export function revokeAgent(id: string): Promise<void> { return request(`/v1/agents/${id}`, { method: "DELETE" }); }

export type TrainingPayload = {
  name: string; project_id: string; dataset_id: string; model_name_or_path: string; runner_kind: "local" | "cloud"; agent_id?: string;
  template: string; stage: "sft" | "pt" | "dpo" | "kto" | "orpo"; finetuning_type: "lora" | "freeze" | "full";
  quantization_bit: 4 | 8 | null; learning_rate: number; num_train_epochs: number; per_device_train_batch_size: number;
  gradient_accumulation_steps: number; cutoff_len: number; lora_rank: number; lora_alpha: number; val_size: number;
  logging_steps: number; save_steps: number; bf16: boolean; trust_remote_code: boolean; max_runtime_seconds: number;
};

export type JobRecord = {
  id: string; name: string; project_id: string; dataset_id: string; dataset_name?: string; model_id: string; runner_kind: "local" | "cloud";
  agent_id?: string; agent_name?: string; status: string; desired_state: string; progress: number; metrics: Record<string, number | string>;
  log_tail: string[]; error?: string; config: Record<string, unknown>; provider?: string; provider_resource_id?: string;
  provider_cost_per_hour?: number; estimated_cost?: number; artifact_ready: boolean; artifact_size_bytes?: number;
  max_runtime_seconds: number; billed_gpu_seconds: number; created_at: string; started_at?: string; finished_at?: string; elapsed_seconds?: number;
};

export function createTraining(payload: TrainingPayload): Promise<JobRecord> {
  return request("/v1/jobs", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Idempotency-Key": crypto.randomUUID() },
    body: JSON.stringify(payload),
  });
}

export function listJobs(limit = 50): Promise<JobRecord[]> { return request(`/v1/jobs?limit=${limit}`); }
export function getJob(id: string): Promise<JobRecord & { events: Array<Record<string, unknown>> }> { return request(`/v1/jobs/${id}`); }
export function jobAction(id: string, action: "pause" | "resume" | "cancel"): Promise<JobRecord> {
  return request(`/v1/jobs/${id}/actions`, { method: "POST", ...json({ action }) });
}
export function getArtifact(id: string): Promise<{ url: string; expires_in?: number }> { return request(`/v1/jobs/${id}/artifact`); }
export function deleteArtifact(id: string): Promise<void> { return request(`/v1/jobs/${id}/artifact`, { method: "DELETE" }); }

export type Overview = {
  usage: {
    gpu_seconds_used: number; gpu_seconds_reserved: number; gpu_seconds_limit: number; period_start: string;
    storage_bytes_used: number; storage_bytes_limit: number;
  };
  counts: { datasets: number; agents_online: number; active_jobs: number; completed_jobs: number };
  jobs: JobRecord[];
  cloud_enabled: boolean;
};

export function getOverview(): Promise<Overview> { return request("/v1/overview"); }

export function listCredentials(): Promise<Array<{ provider: string; connected: boolean; last_four: string; updated_at: string }>> {
  return request("/v1/credentials");
}

export function connectHuggingFace(token: string): Promise<{ connected: boolean; last_four: string; username?: string }> {
  return request("/v1/credentials/huggingface", { method: "PUT", ...json({ token }) });
}

export function removeCredential(provider: string): Promise<void> { return request(`/v1/credentials/${provider}`, { method: "DELETE" }); }

export type LocalModel = { id?: string; key?: string; display_name?: string; type?: string; architecture?: string; path?: string; size_bytes?: number };

async function localRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${LOCAL_BRIDGE_URL}${path}`, init);
  if (!response.ok) throw new ApiError(await parseError(response), response.status);
  return response.json() as Promise<T>;
}

export function localBridgeHealth(): Promise<{ status: string; llamafactory: { installed: boolean }; gpus: Array<Record<string, unknown>>; lm_studio: { connected: boolean; models: number } }> {
  return localRequest("/api/health");
}

export function listLmStudioModels(baseUrl = "http://127.0.0.1:1234"): Promise<LocalModel[]> {
  return localRequest(`/api/models/lmstudio?base_url=${encodeURIComponent(baseUrl)}`);
}

export function evaluateWithLmStudio(payload: {
  model: string; prompt: string; system: string; temperature: number; max_tokens: number; base_url: string;
}): Promise<{ content: string; usage?: Record<string, number>; model: string }> {
  return localRequest("/api/evaluate/lmstudio", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });
}
