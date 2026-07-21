"use client";

import {
  Activity, ArrowDownToLine, ArrowRight, Check, CircleAlert, Cloud, Code2, Copy, Cpu, Database,
  ExternalLink, FileJson, Gauge, HardDrive, Heart, KeyRound, LoaderCircle, MessageSquareText, Pause,
  Play, RefreshCw, Server, ShieldCheck, Sparkles, Square, Trash2, UploadCloud,
} from "lucide-react";
import { FormEvent, ReactNode, useEffect, useMemo, useRef, useState } from "react";
import {
  AgentRecord, connectHuggingFace, createTraining, DatasetRecord, deleteArtifact, deleteDataset, enrollAgent,
  evaluateWithLmStudio, getArtifact, getOverview, HubModel, JobRecord, jobAction, listAgents,
  listCredentials, listDatasets, listLmStudioModels, LocalModel, Overview, Profile, removeCredential,
  revokeAgent, searchHubModels, TrainingPayload, uploadDataset,
} from "./engine-client";

function compact(value: number) {
  return Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(value);
}

function bytes(value = 0) {
  if (!value) return "0 B";
  const unit = Math.min(Math.floor(Math.log(value) / Math.log(1024)), 4);
  return `${(value / 1024 ** unit).toFixed(unit ? 1 : 0)} ${["B", "KB", "MB", "GB", "TB"][unit]}`;
}

function duration(seconds = 0) {
  if (seconds < 60) return `${seconds}s`;
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  return hours ? `${hours}h ${minutes}m` : `${minutes}m`;
}

function date(value?: string) {
  return value ? new Intl.DateTimeFormat("en", { dateStyle: "medium", timeStyle: "short" }).format(new Date(value)) : "—";
}

function templateForModel(modelId: string) {
  const value = modelId.toLowerCase();
  if (value.includes("qwen3.5")) return "qwen3_5";
  if (value.includes("qwen3.6")) return "qwen3_6";
  if (value.includes("qwen3")) return "qwen3";
  if (value.includes("qwen")) return "qwen";
  if (value.includes("llama-4")) return "llama4";
  if (value.includes("llama-3") || value.includes("llama3")) return "llama3";
  if (value.includes("llama-2") || value.includes("llama2")) return "llama2";
  if (value.includes("gemma-4") || value.includes("gemma4")) return "gemma4";
  if (value.includes("gemma-3") || value.includes("gemma3")) return "gemma3";
  if (value.includes("gemma-2") || value.includes("gemma2")) return "gemma2";
  if (value.includes("gemma")) return "gemma";
  if (value.includes("mistral")) return "mistral";
  if (value.includes("phi-4") || value.includes("phi4")) return "phi4";
  return "default";
}

export function Notice({ type = "info", children }: { type?: "info" | "error" | "success"; children: ReactNode }) {
  const Icon = type === "error" ? CircleAlert : type === "success" ? Check : ShieldCheck;
  return <div className={`workspace-notice ${type}`}><Icon size={16} /><span>{children}</span></div>;
}

function Loading({ label }: { label: string }) {
  return <div className="panel loading-panel"><LoaderCircle className="spin" size={22} /><span>{label}</span></div>;
}

function Empty({ icon: Icon, title, copy, action }: { icon: typeof Database; title: string; copy: string; action?: ReactNode }) {
  return <div className="panel empty-state"><span><Icon size={25} /></span><h2>{title}</h2><p>{copy}</p>{action}</div>;
}

function Status({ value }: { value: string }) {
  const tone = value === "succeeded" || value === "online" ? "success" : ["failed", "cancelled", "revoked"].includes(value) ? "danger" : "active";
  return <span className={`run-status ${tone}`}><i />{value.replace("_", " ")}</span>;
}

export function OverviewWorkspace({ onNavigate }: { onNavigate: (destination: string) => void }) {
  const [data, setData] = useState<Overview | null>(null);
  const [error, setError] = useState("");
  const [acting, setActing] = useState("");

  async function load(silent = false) {
    if (!silent) setError("");
    try { setData(await getOverview()); }
    catch (reason) { if (!silent) setError(reason instanceof Error ? reason.message : "Control plane unavailable"); }
  }

  useEffect(() => {
    let active = true;
    getOverview().then((result) => { if (active) setData(result); }).catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : "Control plane unavailable"); });
    const timer = window.setInterval(() => void load(true), 5000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  async function act(job: JobRecord, action: "pause" | "resume" | "cancel") {
    setActing(job.id); setError("");
    try { await jobAction(job.id, action); await load(true); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Job action failed"); }
    finally { setActing(""); }
  }

  async function download(job: JobRecord) {
    setActing(job.id);
    try { window.location.assign((await getArtifact(job.id)).url); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Artifact unavailable"); }
    finally { setActing(""); }
  }

  async function removeArtifact(job: JobRecord) {
    if (!window.confirm(`Delete the published artifact for ${job.name}? Training history will be preserved.`)) return;
    setActing(job.id); setError("");
    try { await deleteArtifact(job.id); await load(true); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Artifact could not be deleted"); }
    finally { setActing(""); }
  }

  if (!data && !error) return <Loading label="Loading live training state" />;
  if (!data) return <Notice type="error">{error}</Notice>;
  const active = data.jobs.find((job) => ["queued", "provisioning", "running", "paused"].includes(job.status));
  const usage = data.usage.gpu_seconds_limit ? Math.min(100, data.usage.gpu_seconds_used / data.usage.gpu_seconds_limit * 100) : 0;

  return <div className="workspace-stack">
    {error && <Notice type="error">{error}</Notice>}
    <section className="stats-grid">
      {[
        { icon: Activity, label: "Active runs", value: data.counts.active_jobs, note: "local + cloud" },
        { icon: Server, label: "Runners online", value: data.counts.agents_online, note: "heartbeating now" },
        { icon: Database, label: "Storage", value: bytes(data.usage.storage_bytes_used), note: `${data.counts.datasets} validated datasets` },
        { icon: Gauge, label: "Cloud usage", value: duration(data.usage.gpu_seconds_used), note: `${usage.toFixed(0)}% this period` },
      ].map(({ icon: Icon, label, value, note }) => <article className="stat-card live-stat" key={label}><span className="stat-icon"><Icon size={17} /></span><span className="stat-copy"><small>{label}</small><strong>{value}</strong><em>{note}</em></span></article>)}
    </section>
    <section className="overview-grid">
      <article className="panel active-run-panel">
        <div className="panel-header"><div><h2>Current training run</h2><p>Live state from the execution agent</p></div>{active && <Status value={active.status} />}</div>
        {active ? <>
          <div className="active-run-head"><span className="library-model-mark">{active.model_id.split("/").at(-1)?.[0] ?? "M"}</span><div><h3>{active.name}</h3><p>{active.model_id} · {active.runner_kind === "cloud" ? active.provider ?? "cloud GPU" : active.agent_name ?? "local agent"}</p></div></div>
          <div className="progress-block"><span><strong>{Math.round(active.progress * 100)}%</strong><small>{active.metrics.loss !== undefined ? `Loss ${active.metrics.loss}` : "Waiting for trainer metrics"}</small></span><div className="usage-track"><i style={{ width: `${Math.max(2, active.progress * 100)}%` }} /></div></div>
          <dl className="live-run-details"><div><dt>Elapsed</dt><dd>{duration(active.elapsed_seconds)}</dd></div><div><dt>Runner</dt><dd>{active.runner_kind}</dd></div><div><dt>Method</dt><dd>{String(active.config.finetuning_type ?? "—")}</dd></div><div><dt>GPU time</dt><dd>{duration(active.billed_gpu_seconds || active.elapsed_seconds)}</dd></div></dl>
          <div className="job-actions">{active.runner_kind === "local" && active.status !== "queued" && <button onClick={() => act(active, active.status === "paused" ? "resume" : "pause")} disabled={acting === active.id}>{active.status === "paused" ? <Play size={15} /> : <Pause size={15} />}{active.status === "paused" ? "Resume" : "Pause"}</button>}<button className="danger-quiet" onClick={() => act(active, "cancel")} disabled={acting === active.id}><Square size={14} /> Cancel</button></div>
        </> : <div className="inline-empty"><Activity size={25} /><h3>No active run</h3><p>Start a local or managed cloud fine-tune when your data is ready.</p><button className="primary-button" onClick={() => onNavigate("Training")}><Play size={15} /> Configure training</button></div>}
      </article>
      <article className="panel usage-panel"><div className="panel-header"><div><h2>Cloud allowance</h2><p>Reserved and completed GPU time</p></div><Cloud size={19} /></div><div className="usage-meter"><div><strong>{duration(data.usage.gpu_seconds_used)}</strong><span>of {duration(data.usage.gpu_seconds_limit)}</span></div><div className="usage-track"><span style={{ width: `${usage}%` }} /></div><small>{duration(data.usage.gpu_seconds_reserved)} reserved by active runs</small></div><div className={`cloud-readiness ${data.cloud_enabled ? "ready" : "disabled"}`}><i /><span><strong>{data.cloud_enabled ? "Cloud dispatch ready" : "Cloud dispatch not configured"}</strong><small>{data.cloud_enabled ? "Isolated GPU Pods with automatic release." : "Local runners remain available."}</small></span></div></article>
    </section>
    <section className="panel jobs-table-panel"><div className="panel-header"><div><h2>Training history</h2><p>Durable runs and published artifacts</p></div><button className="quiet-button bordered" onClick={() => void load()}><RefreshCw size={14} /> Refresh</button></div>{data.jobs.length ? <div className="table-scroll"><table><thead><tr><th>Run</th><th>Runner</th><th>Status</th><th>Progress</th><th>Created</th><th>Loss</th><th>Artifact</th></tr></thead><tbody>{data.jobs.map((job) => <tr key={job.id}><td><span className="table-model-icon blue">{job.model_id.split("/").at(-1)?.[0]}</span><span><strong>{job.name}</strong><small>{job.model_id}</small></span></td><td>{job.runner_kind === "cloud" ? "Cloud" : "Local"}</td><td><Status value={job.status} /></td><td>{Math.round(job.progress * 100)}%</td><td>{date(job.created_at)}</td><td>{job.metrics.loss ?? "—"}</td><td>{job.artifact_ready ? <span className="artifact-actions"><button className="table-action" onClick={() => download(job)}><ArrowDownToLine size={14} /> Download</button><button className="row-action danger" onClick={() => removeArtifact(job)} aria-label={`Delete artifact for ${job.name}`}><Trash2 size={14} /></button></span> : "—"}</td></tr>)}</tbody></table></div> : <div className="table-empty">No training runs yet.</div>}</section>
  </div>;
}

export function ModelsWorkspace({ onSelect }: { onSelect: (model: string) => void }) {
  const [query, setQuery] = useState("qwen instruct");
  const [models, setModels] = useState<HubModel[]>([]);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState("");
  async function search(event?: FormEvent) { event?.preventDefault(); setBusy(true); setError(""); try { setModels(await searchHubModels(query)); } catch (reason) { setError(reason instanceof Error ? reason.message : "Hugging Face search failed"); } finally { setBusy(false); } }
  useEffect(() => {
    let active = true;
    searchHubModels("qwen instruct").then((result) => { if (active) setModels(result); }).catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : "Hugging Face search failed"); }).finally(() => { if (active) setBusy(false); });
    return () => { active = false; };
  }, []);
  return <div className="workspace-stack"><Notice>Weights are pulled on the chosen runner when training starts. Gated models use your encrypted Hugging Face token.</Notice><section className="panel workspace-toolbar"><form onSubmit={search} className="search-field"><Sparkles size={17} /><input value={query} onChange={(event) => setQuery(event.target.value)} aria-label="Search Hugging Face" placeholder="Model ID, publisher, or architecture" /><button disabled={busy}>{busy ? <LoaderCircle className="spin" size={16} /> : "Search Hugging Face"}</button></form><div className="toolbar-meta"><ShieldCheck size={15} /> Safetensors recommended</div></section>{error && <Notice type="error">{error}</Notice>}{busy && !models.length ? <Loading label="Searching the model hub" /> : models.length ? <section className="model-card-grid">{models.map((model) => <article className="model-library-card" key={model.id}><div className="model-card-top"><span className="library-model-mark">{model.id.split("/").at(-1)?.[0] ?? "M"}</span><div><span>{model.id.split("/")[0]}</span><h2>{model.id.split("/").at(-1)}</h2></div>{model.gated && <span className="gated-pill">Gated</span>}</div><p>Trainable Transformer weights for LoRA, QLoRA, freeze, or full fine-tuning.</p><div className="model-card-stats"><span><ArrowDownToLine size={13} /> {compact(model.downloads)}</span><span><Heart size={13} /> {compact(model.likes)}</span><span><Code2 size={13} /> {model.pipeline_tag ?? "model"}</span></div><div className="model-card-actions"><a className="quiet-button" href={`https://huggingface.co/${model.id}`} target="_blank" rel="noreferrer">Model card <ExternalLink size={13} /></a><button className="primary-button compact" onClick={() => onSelect(model.id)}>Fine-tune <ArrowRight size={14} /></button></div></article>)}</section> : !busy && <Empty icon={Sparkles} title="No matching models" copy="Try a publisher, architecture, or exact model ID." />}</div>;
}

export function DatasetsWorkspace({ profile }: { profile: Profile }) {
  const input = useRef<HTMLInputElement>(null);
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const projectId = profile.projects[0]?.id;

  async function load() {
    if (!projectId) return;
    try { setDatasets(await listDatasets(projectId)); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Datasets unavailable"); }
  }
  useEffect(() => {
    let active = true;
    if (projectId) listDatasets(projectId).then((result) => { if (active) setDatasets(result); }).catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : "Datasets unavailable"); });
    return () => { active = false; };
  }, [projectId]);

  async function upload() {
    if (!file || !projectId) return input.current?.click();
    setBusy(true); setError(""); setMessage("");
    try {
      const result = await uploadDataset(projectId, name, file);
      setMessage(`${result.name} validated: ${result.rows.toLocaleString()} rows, ${result.format} format.`);
      setFile(null); setName(""); await load();
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Dataset validation failed"); }
    finally { setBusy(false); }
  }

  async function remove(dataset: DatasetRecord) {
    if (!window.confirm(`Delete ${dataset.name}? Datasets referenced by training history cannot be removed.`)) return;
    try { await deleteDataset(dataset.id); await load(); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Dataset could not be deleted"); }
  }

  const schemaExample = JSON.stringify({ messages: [{ role: "user", content: "..." }, { role: "assistant", content: "..." }] }, null, 2);
  return <div className="workspace-stack">
    <section className="dataset-layout">
      <article className="panel upload-panel"><div className="panel-header"><div><h2>Import training data</h2><p>Stream-validated before object storage</p></div><FileJson size={20} /></div><button className="drop-zone" onClick={() => input.current?.click()}><UploadCloud size={27} /><strong>{file?.name ?? "Choose a JSON or JSONL dataset"}</strong><span>Alpaca, ShareGPT, OpenAI messages, or pre-training text</span></button><input ref={input} hidden type="file" accept=".json,.jsonl,application/json" onChange={(event) => { const next = event.target.files?.[0] ?? null; setFile(next); if (next) setName(next.name.replace(/\.jsonl?$/i, "").replace(/[^A-Za-z0-9._-]/g, "-").slice(0, 100)); }} /><label className="stacked-field">Dataset name<input value={name} onChange={(event) => setName(event.target.value)} placeholder="customer-support-v1" /></label><button className="primary-button full" onClick={upload} disabled={busy || (!!file && !name)}>{busy ? <LoaderCircle className="spin" size={16} /> : <ShieldCheck size={16} />}{file ? "Validate and upload" : "Choose dataset"}</button>{message && <Notice type="success">{message}</Notice>}{error && <Notice type="error">{error}</Notice>}</article>
      <article className="panel schema-panel"><div className="panel-header"><div><h2>Accepted schema</h2><p>OpenAI messages example</p></div><Code2 size={19} /></div><pre>{schemaExample}</pre><div className="schema-checks"><span><Check size={14} /> UTF-8 and JSON structure</span><span><Check size={14} /> Every role and content field</span><span><Check size={14} /> SHA-256 integrity digest</span></div></article>
    </section>
    {datasets.length ? <section className="panel dataset-table-card"><div className="panel-header"><div><h2>Validated datasets</h2><p>Private to {profile.organization.name}</p></div><span className="count-pill">{datasets.length} datasets</span></div><div className="dataset-rows">{datasets.map((dataset) => <div key={dataset.id}><span className="dataset-icon"><Database size={17} /></span><span><strong>{dataset.name}</strong><small>{dataset.file_name} · {bytes(dataset.size_bytes)}</small></span><span className="format-pill">{dataset.format}</span><span className="row-count">{dataset.rows.toLocaleString()} rows</span><button className="row-action danger" onClick={() => remove(dataset)} aria-label={`Delete ${dataset.name}`}><Trash2 size={15} /></button></div>)}</div></section> : <Empty icon={Database} title="No training data yet" copy="Import a JSON or JSONL file to create the first validated dataset." />}
  </div>;
}

export function TrainingWorkspace({ profile, selectedModel, onCreated }: { profile: Profile; selectedModel: string; onCreated: () => void }) {
  const [datasets, setDatasets] = useState<DatasetRecord[]>([]);
  const [agents, setAgents] = useState<AgentRecord[]>([]);
  const [cloudEnabled, setCloudEnabled] = useState(false);
  const [advanced, setAdvanced] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [created, setCreated] = useState<JobRecord | null>(null);
  const [form, setForm] = useState({
    name: `${selectedModel.split("/").at(-1)} adapter`, model: selectedModel, datasetId: "", runner: "local" as "local" | "cloud",
    agentId: "", template: templateForModel(selectedModel), method: "qlora", stage: "sft", epochs: 3, learningRate: 0.0002,
    cutoff: 2048, batch: 1, accumulation: 8, rank: 16, maxHours: 4, precision: "bf16" as "bf16" | "fp16",
  });
  const projectId = profile.projects[0]?.id;

  useEffect(() => {
    if (!projectId) return;
    Promise.all([listDatasets(projectId), listAgents(), getOverview()]).then(([nextDatasets, nextAgents, overview]) => {
      setDatasets(nextDatasets); setAgents(nextAgents); setCloudEnabled(overview.cloud_enabled);
      setForm((value) => ({ ...value, datasetId: value.datasetId || nextDatasets[0]?.id || "", agentId: value.agentId || nextAgents.find((agent) => agent.status === "online")?.id || nextAgents[0]?.id || "" }));
    }).catch((reason) => setError(reason instanceof Error ? reason.message : "Training prerequisites unavailable"));
  }, [projectId]);

  const effectiveBatch = form.batch * form.accumulation;
  const memory = useMemo(() => form.method === "qlora" ? "~18 GB for a 7–8B model" : form.method === "lora" ? "~30 GB for a 7–8B model" : "70+ GB for a 7–8B model", [form.method]);

  async function launch() {
    if (!projectId || !form.datasetId) return setError("Choose a validated dataset first.");
    if (form.runner === "local" && !form.agentId) return setError("Enroll and select a local runner first.");
    setBusy(true); setError(""); setCreated(null);
    const payload: TrainingPayload = {
      name: form.name, project_id: projectId, dataset_id: form.datasetId, model_name_or_path: form.model, runner_kind: form.runner,
      agent_id: form.runner === "local" ? form.agentId : undefined, template: form.template, stage: form.stage as TrainingPayload["stage"],
      finetuning_type: form.method === "qlora" ? "lora" : form.method as TrainingPayload["finetuning_type"], quantization_bit: form.method === "qlora" ? 4 : null,
      learning_rate: form.learningRate, num_train_epochs: form.epochs, per_device_train_batch_size: form.batch,
      gradient_accumulation_steps: form.accumulation, cutoff_len: form.cutoff, lora_rank: form.rank, lora_alpha: form.rank * 2,
      val_size: 0.1, logging_steps: 5, save_steps: 250, bf16: form.precision === "bf16", trust_remote_code: false, max_runtime_seconds: form.maxHours * 3600,
    };
    try { setCreated(await createTraining(payload)); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Training could not be queued"); }
    finally { setBusy(false); }
  }

  return <div className="training-builder">
    <section className="panel builder-form">
      <div className="builder-step"><span>01</span><div><h2>Model and data</h2><p>Exact Hub repository and validated organization data.</p></div></div>
      <div className="builder-fields two"><label>Run name<input value={form.name} onChange={(event) => setForm({ ...form, name: event.target.value })} /></label><label>Dataset<select value={form.datasetId} onChange={(event) => setForm({ ...form, datasetId: event.target.value })}><option value="">Select a dataset</option>{datasets.map((item) => <option key={item.id} value={item.id}>{item.name} · {item.rows.toLocaleString()} rows</option>)}</select></label></div>
      <label className="wide-builder-field">Hugging Face model ID<input value={form.model} onChange={(event) => setForm({ ...form, model: event.target.value, template: templateForModel(event.target.value) })} /></label>
      <div className="builder-step"><span>02</span><div><h2>Execution target</h2><p>Use your own GPU or an isolated managed cloud runner.</p></div></div>
      <div className="runner-choice"><button className={form.runner === "local" ? "active" : ""} onClick={() => setForm({ ...form, runner: "local" })}><Cpu size={19} /><span><strong>Local runner</strong><small>Models and data stay on your hardware</small></span>{form.runner === "local" && <Check size={15} />}</button><button className={form.runner === "cloud" ? "active" : ""} onClick={() => cloudEnabled && setForm({ ...form, runner: "cloud" })} disabled={!cloudEnabled}><Cloud size={19} /><span><strong>Managed cloud GPU</strong><small>{cloudEnabled ? "Secure Pod · usage metered" : "Not configured by operator"}</small></span>{form.runner === "cloud" && <Check size={15} />}</button></div>
      {form.runner === "local" && <label className="wide-builder-field">Local runner<select value={form.agentId} onChange={(event) => setForm({ ...form, agentId: event.target.value })}><option value="">Select an enrolled runner</option>{agents.map((agent) => <option key={agent.id} value={agent.id}>{agent.name} · {agent.status}{agent.capabilities.gpus?.[0] ? ` · ${agent.capabilities.gpus[0].name}` : ""}</option>)}</select></label>}
      <div className="builder-step"><span>03</span><div><h2>Fine-tuning method</h2><p>QLoRA is the practical default for a professional single GPU.</p></div></div>
      <div className="method-cards">{[{ id: "qlora", title: "QLoRA", copy: "4-bit · lowest VRAM", icon: Gauge }, { id: "lora", title: "LoRA", copy: "16-bit · higher fidelity", icon: Sparkles }, { id: "full", title: "Full", copy: "All parameters · maximum VRAM", icon: Server }].map(({ id, title, copy, icon: Icon }) => <button key={id} className={form.method === id ? "active" : ""} onClick={() => setForm({ ...form, method: id })}><Icon size={18} /><span><strong>{title}</strong><small>{copy}</small></span>{form.method === id && <Check size={15} />}</button>)}</div>
      <div className="builder-step"><span>04</span><div><h2>Core parameters</h2><p>Validated before a job can enter the queue.</p></div></div>
      <div className="builder-fields four"><label>Epochs<input type="number" min="0.1" max="100" step="0.1" value={form.epochs} onChange={(event) => setForm({ ...form, epochs: Number(event.target.value) })} /></label><label>Learning rate<input type="number" min="0.0000001" max="0.01" step="0.00001" value={form.learningRate} onChange={(event) => setForm({ ...form, learningRate: Number(event.target.value) })} /></label><label>Context<select value={form.cutoff} onChange={(event) => setForm({ ...form, cutoff: Number(event.target.value) })}>{[1024, 2048, 4096, 8192, 16384].map((value) => <option key={value} value={value}>{value.toLocaleString()}</option>)}</select></label><label>Max runtime<select value={form.maxHours} onChange={(event) => setForm({ ...form, maxHours: Number(event.target.value) })}>{[1, 2, 4, 8, 12, 24].map((value) => <option key={value} value={value}>{value} hours</option>)}</select></label></div>
      <button className="advanced-toggle" onClick={() => setAdvanced(!advanced)}>{advanced ? "Hide" : "Show"} advanced parameters <ArrowRight size={14} /></button>
      {advanced && <div className="builder-fields four advanced-fields"><label>Objective<select value={form.stage} onChange={(event) => setForm({ ...form, stage: event.target.value })}><option value="sft">SFT · supervised</option><option value="pt">Pre-training</option><option value="dpo">DPO · preferences</option><option value="orpo">ORPO · preferences</option><option value="kto">KTO · binary feedback</option></select></label><label>Template<input value={form.template} onChange={(event) => setForm({ ...form, template: event.target.value })} /></label><label>Precision<select value={form.precision} onChange={(event) => setForm({ ...form, precision: event.target.value as "bf16" | "fp16" })}><option value="bf16">BF16 · Ampere or newer</option><option value="fp16">FP16 · older GPUs</option></select></label><label>LoRA rank<select value={form.rank} onChange={(event) => setForm({ ...form, rank: Number(event.target.value) })}>{[8, 16, 32, 64, 128].map((value) => <option key={value}>{value}</option>)}</select></label><label>Per-device batch<input type="number" min="1" max="128" value={form.batch} onChange={(event) => setForm({ ...form, batch: Number(event.target.value) })} /></label><label>Gradient accumulation<input type="number" min="1" max="1024" value={form.accumulation} onChange={(event) => setForm({ ...form, accumulation: Number(event.target.value) })} /></label></div>}
    </section>
    <aside className="builder-summary"><section className="panel"><div className="panel-header"><div><h2>Run review</h2><p>Before capacity is reserved</p></div></div><dl><div><dt>Execution</dt><dd>{form.runner === "local" ? "Local GPU" : "Managed cloud"}</dd></div><div><dt>Estimated VRAM</dt><dd>{memory}</dd></div><div><dt>Effective batch</dt><dd>{effectiveBatch}</dd></div><div><dt>Precision</dt><dd>{form.method === "qlora" ? `NF4 + ${form.precision.toUpperCase()}` : form.precision.toUpperCase()}</dd></div><div><dt>Remote code</dt><dd>Disabled</dd></div></dl><div className="fit-card"><ShieldCheck size={18} /><span><strong>Reviewed execution bundle</strong><small>No shell interpolation; every identifier and range is validated twice.</small></span></div><button className="primary-button full launch-button" onClick={launch} disabled={busy || !datasets.length}>{busy ? <LoaderCircle className="spin" size={16} /> : <Play size={16} />}{busy ? "Reserving run…" : "Queue training run"}</button>{created && <Notice type="success">Run {created.id.slice(0, 12)} queued. <button className="inline-link" onClick={onCreated}>Open overview</button></Notice>}{error && <Notice type="error">{error}</Notice>}{!datasets.length && <Notice>Import a validated dataset before training.</Notice>}</section></aside>
  </div>;
}

export function RunnersWorkspace() {
  const [agents, setAgents] = useState<AgentRecord[]>([]);
  const [name, setName] = useState("");
  const [enrollment, setEnrollment] = useState<{ token: string; control_plane_url: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [copied, setCopied] = useState("");

  async function load(silent = false) {
    try { setAgents(await listAgents()); }
    catch (reason) { if (!silent) setError(reason instanceof Error ? reason.message : "Runners unavailable"); }
  }
  useEffect(() => {
    let active = true;
    listAgents().then((result) => { if (active) setAgents(result); }).catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : "Runners unavailable"); });
    const timer = window.setInterval(() => void load(true), 5000);
    return () => { active = false; window.clearInterval(timer); };
  }, []);

  async function enroll() {
    if (!name.trim()) return;
    setBusy(true); setError("");
    try { const result = await enrollAgent(name); setEnrollment(result); setName(""); await load(true); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Runner could not be enrolled"); }
    finally { setBusy(false); }
  }

  function command(shell: "bash" | "powershell") {
    if (!enrollment) return "";
    const lines = shell === "bash"
      ? [`export ABIOTIC_CONTROL_PLANE_URL='${enrollment.control_plane_url}'`, `export ABIOTIC_AGENT_TOKEN='${enrollment.token}'`, "./scripts/setup-engine.sh", "./scripts/start-agent.sh"]
      : [`$env:ABIOTIC_CONTROL_PLANE_URL='${enrollment.control_plane_url}'`, `$env:ABIOTIC_AGENT_TOKEN='${enrollment.token}'`, ".\\scripts\\setup-engine.ps1", ".\\scripts\\start-agent.ps1"];
    return lines.join(String.fromCharCode(10));
  }

  async function copy(value: string, label: string) { await navigator.clipboard.writeText(value); setCopied(label); window.setTimeout(() => setCopied(""), 1800); }
  async function revoke(agent: AgentRecord) {
    if (!window.confirm(`Revoke ${agent.name}? It will lose access after its current lease expires.`)) return;
    try { await revokeAgent(agent.id); await load(true); }
    catch (reason) { setError(reason instanceof Error ? reason.message : "Runner could not be revoked"); }
  }

  return <div className="workspace-stack">
    <section className="panel enroll-panel"><div className="panel-header"><div><h2>Enroll a local GPU runner</h2><p>Outbound HTTPS only · no inbound ports or database credentials</p></div><Server size={20} /></div><div className="enroll-row"><label>Machine name<input value={name} onChange={(event) => setName(event.target.value)} placeholder="Research workstation 01" /></label><button className="primary-button" onClick={enroll} disabled={busy || !name.trim()}>{busy ? <LoaderCircle className="spin" size={16} /> : <KeyRound size={16} />} Create one-time token</button></div>{error && <Notice type="error">{error}</Notice>}</section>
    {enrollment && <section className="panel enrollment-secret"><div className="panel-header"><div><h2>Runner credential created</h2><p>Copy it now. The control plane stores only a digest.</p></div><span className="one-time-pill">Shown once</span></div><div className="secret-token"><code>{enrollment.token}</code><button onClick={() => copy(enrollment.token, "token")}>{copied === "token" ? <Check size={15} /> : <Copy size={15} />}</button></div><div className="command-tabs"><div><span>macOS / Linux</span><pre>{command("bash")}</pre><button onClick={() => copy(command("bash"), "bash")}>{copied === "bash" ? <Check size={14} /> : <Copy size={14} />} Copy</button></div><div><span>Windows PowerShell</span><pre>{command("powershell")}</pre><button onClick={() => copy(command("powershell"), "powershell")}>{copied === "powershell" ? <Check size={14} /> : <Copy size={14} />} Copy</button></div></div><button className="quiet-button bordered" onClick={() => setEnrollment(null)}>I stored the token securely</button></section>}
    {agents.length ? <section className="runner-grid">{agents.map((agent) => { const gpu = agent.capabilities.gpus?.[0]; return <article className="panel runner-card" key={agent.id}><div className="runner-card-head"><span className={`runner-icon ${agent.status}`}><Cpu size={20} /></span><div><h2>{agent.name}</h2><Status value={agent.status} /></div><button className="row-action danger" onClick={() => revoke(agent)} aria-label={`Revoke ${agent.name}`}><Trash2 size={15} /></button></div><dl><div><dt>GPU</dt><dd>{gpu?.name ?? "Waiting for heartbeat"}</dd></div><div><dt>VRAM</dt><dd>{gpu?.memory_total_mb ? `${Math.round(gpu.memory_total_mb / 1024)} GB` : "—"}</dd></div><div><dt>LLaMA-Factory</dt><dd>{agent.capabilities.llamafactory ?? "—"}</dd></div><div><dt>Disk free</dt><dd>{bytes(agent.capabilities.disk_free_bytes)}</dd></div></dl><small>Last heartbeat {date(agent.last_heartbeat_at)}</small></article>; })}</section> : <Empty icon={Server} title="No local runners enrolled" copy="Create a one-time token above, then start the open-source agent on a GPU machine." />}
  </div>;
}

export function EvaluateWorkspace() {
  const [baseUrl, setBaseUrl] = useState("http://127.0.0.1:1234");
  const [models, setModels] = useState<LocalModel[]>([]);
  const [model, setModel] = useState("");
  const [prompt, setPrompt] = useState("Explain why QLoRA needs less VRAM than a full fine-tune.");
  const [answer, setAnswer] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  async function connect() { setBusy(true); setError(""); try { const next = await listLmStudioModels(baseUrl); setModels(next); setModel(next[0]?.id ?? next[0]?.key ?? ""); } catch (reason) { setError(reason instanceof Error ? reason.message : "Local bridge or LM Studio is unavailable"); } finally { setBusy(false); } }
  async function evaluate() { if (!model) return setError("Connect LM Studio and select a loaded model first."); setBusy(true); setError(""); setAnswer(""); try { const result = await evaluateWithLmStudio({ model, prompt, system: "You are a precise AI research assistant.", temperature: 0.7, max_tokens: 512, base_url: baseUrl }); setAnswer(result.content); } catch (reason) { setError(reason instanceof Error ? reason.message : "Evaluation failed"); } finally { setBusy(false); } }
  return <div className="workspace-stack"><Notice>LM Studio evaluation stays on your computer. Start <code>scripts/start-engine.sh</code> on port 7332, then start LM Studio’s local server.</Notice><div className="evaluation-layout"><section className="panel evaluation-console"><div className="panel-header"><div><h2>LM Studio evaluation</h2><p>Local OpenAI-compatible inference</p></div><span className={`connection-pill ${models.length ? "connected" : ""}`}><i />{models.length ? "Connected" : "Not connected"}</span></div><div className="connection-row"><label>LM Studio URL<input value={baseUrl} onChange={(event) => setBaseUrl(event.target.value)} /></label><button className="quiet-button bordered" onClick={connect} disabled={busy}><RefreshCw className={busy ? "spin" : ""} size={15} /> Discover</button></div><label className="stacked-field">Loaded model<select value={model} onChange={(event) => setModel(event.target.value)}><option value="">Select a model</option>{models.map((item) => { const value = item.id ?? item.key ?? ""; return <option key={value} value={value}>{item.display_name ?? value}</option>; })}</select></label><label className="stacked-field prompt-field">Test prompt<textarea value={prompt} onChange={(event) => setPrompt(event.target.value)} /></label><div className="evaluation-actions"><span>Temperature 0.7 · 512 tokens</span><button className="primary-button" onClick={evaluate} disabled={busy}>{busy ? <LoaderCircle className="spin" size={16} /> : <Play size={16} />} Run evaluation</button></div>{error && <Notice type="error">{error}</Notice>}</section><section className="panel response-panel"><div className="panel-header"><div><h2>Model response</h2><p>Raw local completion</p></div><MessageSquareText size={19} /></div>{answer ? <div className="response-copy">{answer}</div> : <div className="empty-response"><Sparkles size={28} /><strong>Ready for a local response</strong><p>Connect a loaded LM Studio model and run the prompt.</p></div>}</section></div></div>;
}

export function SettingsWorkspace({ profile }: { profile: Profile }) {
  const [token, setToken] = useState("");
  const [credentials, setCredentials] = useState<Array<{ provider: string; connected: boolean; last_four: string; updated_at: string }>>([]);
  const [overview, setOverview] = useState<Overview | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  async function load() { try { const [nextCredentials, nextOverview] = await Promise.all([listCredentials(), getOverview()]); setCredentials(nextCredentials); setOverview(nextOverview); } catch (reason) { setError(reason instanceof Error ? reason.message : "Settings unavailable"); } }
  useEffect(() => {
    let active = true;
    Promise.all([listCredentials(), getOverview()]).then(([nextCredentials, nextOverview]) => { if (active) { setCredentials(nextCredentials); setOverview(nextOverview); } }).catch((reason) => { if (active) setError(reason instanceof Error ? reason.message : "Settings unavailable"); });
    return () => { active = false; };
  }, []);
  async function connect() { setBusy(true); setError(""); setMessage(""); try { const result = await connectHuggingFace(token); setMessage(`Connected${result.username ? ` as ${result.username}` : ""}. Token ending ${result.last_four}.`); setToken(""); await load(); } catch (reason) { setError(reason instanceof Error ? reason.message : "Token could not be verified"); } finally { setBusy(false); } }
  async function remove(provider: string) { try { await removeCredential(provider); await load(); } catch (reason) { setError(reason instanceof Error ? reason.message : "Credential could not be removed"); } }
  const hf = credentials.find((item) => item.provider === "huggingface");
  return <div className="settings-grid"><section className="panel settings-card"><div className="panel-header"><div><h2>Hugging Face access</h2><p>Required only for private or gated repositories</p></div><KeyRound size={20} /></div>{hf ? <div className="connected-credential"><span><Check size={17} /></span><div><strong>Connected</strong><small>Token ending ····{hf.last_four} · updated {date(hf.updated_at)}</small></div><button className="quiet-button" onClick={() => remove("huggingface")}>Disconnect</button></div> : <><label className="stacked-field">Fine-grained read token<input type="password" value={token} onChange={(event) => setToken(event.target.value)} placeholder="hf_…" autoComplete="off" /></label><button className="primary-button" onClick={connect} disabled={busy || token.length < 8}>{busy ? <LoaderCircle className="spin" size={15} /> : <ShieldCheck size={15} />} Verify and encrypt</button></>}<p className="security-copy">Tokens are verified with Hugging Face, encrypted at rest, and released only to the authenticated runner leasing your job.</p>{message && <Notice type="success">{message}</Notice>}{error && <Notice type="error">{error}</Notice>}</section><section className="panel settings-card"><div className="panel-header"><div><h2>Workspace</h2><p>Tenant and usage controls</p></div><HardDrive size={20} /></div><dl className="settings-details"><div><dt>Organization</dt><dd>{profile.organization.name}</dd></div><div><dt>Plan</dt><dd>{profile.organization.plan}</dd></div><div><dt>Your role</dt><dd>{profile.organization.role}</dd></div><div><dt>Cloud GPU used</dt><dd>{duration(overview?.usage.gpu_seconds_used)}</dd></div><div><dt>Cloud allowance</dt><dd>{duration(overview?.usage.gpu_seconds_limit)}</dd></div><div><dt>Storage used</dt><dd>{bytes(overview?.usage.storage_bytes_used)}</dd></div><div><dt>Storage allowance</dt><dd>{bytes(overview?.usage.storage_bytes_limit)}</dd></div><div><dt>Cloud dispatch</dt><dd>{overview?.cloud_enabled ? "Enabled" : "Disabled"}</dd></div></dl></section></div>;
}
