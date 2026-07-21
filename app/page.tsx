"use client";

import {
  Activity, Atom, Box, ChevronDown, ClipboardCheck, CloudCog, Database, KeyRound, LayoutGrid,
  LogOut, Menu, Plus, Search, Server, Settings, ShieldCheck, X,
} from "lucide-react";
import { FormEvent, useEffect, useState } from "react";
import {
  AuthProviders, continueWithGoogle, getAuthProviders, loginAccount, logoutAccount, Profile,
  registerAccount, requestPasswordReset, resetPassword, restoreSession, verifyEmail,
} from "./engine-client";
import { GoogleSignInButton } from "./google-sign-in";
import {
  DatasetsWorkspace, EvaluateWorkspace, ModelsWorkspace, OverviewWorkspace, RunnersWorkspace,
  SettingsWorkspace, TrainingWorkspace,
} from "./workspaces";

const navItems = [
  { label: "Overview", icon: LayoutGrid },
  { label: "Models", icon: Box },
  { label: "Datasets", icon: Database },
  { label: "Training", icon: Activity },
  { label: "Runners", icon: Server },
  { label: "Evaluate", icon: ClipboardCheck },
  { label: "Settings", icon: Settings },
];

const descriptions: Record<string, string> = {
  Overview: "Live jobs, capacity, usage, and verified artifacts.",
  Models: "Discover trainable Transformer weights from Hugging Face.",
  Datasets: "Validate and version private organization training data.",
  Training: "Configure reproducible local or managed cloud fine-tuning.",
  Runners: "Enroll, monitor, and revoke professional GPU workers.",
  Evaluate: "Compare behavior through your local LM Studio server.",
  Settings: "Manage model credentials and workspace controls.",
};

function AuthScreen({ onAuthenticated }: { onAuthenticated: (profile: Profile) => void }) {
  const [verificationToken, setVerificationToken] = useState<string | null>(null);
  const [resetToken, setResetToken] = useState<string | null>(null);
  const [mode, setMode] = useState<"signin" | "register" | "forgot">("signin");
  const [resetComplete, setResetComplete] = useState(false);
  const effectiveMode = resetToken && !resetComplete ? "reset" : mode;
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [providers, setProviders] = useState<AuthProviders | null>(null);
  const [form, setForm] = useState({ email: "", password: "", name: "", organization: "" });

  useEffect(() => {
    let active = true;
    getAuthProviders().then((value) => { if (active) setProviders(value); }).catch(() => { if (active) setProviders(null); });
    return () => { active = false; };
  }, []);

  useEffect(() => {
    const fragment = new URLSearchParams(window.location.hash.replace(/^#/, ""));
    const query = new URLSearchParams(window.location.search);
    const verify = fragment.get("verify") ?? query.get("verify");
    const reset = fragment.get("reset") ?? query.get("reset");
    const timer = window.setTimeout(() => {
      if (verify) { setVerificationToken(verify); setBusy(true); }
      if (reset) setResetToken(reset);
      if (verify || reset) window.history.replaceState({}, "", window.location.pathname);
    }, 0);
    return () => window.clearTimeout(timer);
  }, []);

  useEffect(() => {
    if (!verificationToken) return;
    let active = true;
    verifyEmail(verificationToken).then(() => { if (active) { setNotice("Email verified. You can sign in now."); setBusy(false); } }).catch((reason) => { if (active) { setError(reason instanceof Error ? reason.message : "Verification failed"); setBusy(false); } });
    return () => { active = false; };
  }, [verificationToken]);

  async function submit(event: FormEvent) {
    event.preventDefault(); setBusy(true); setError(""); setNotice("");
    try {
      if (effectiveMode === "forgot") {
        await requestPasswordReset(form.email);
        setNotice("If that account exists, a password-reset link is on its way.");
      } else if (effectiveMode === "reset" && resetToken) {
        await resetPassword(resetToken, form.password);
        setResetComplete(true); setMode("signin"); setNotice("Password reset. Sign in with your new password.");
        window.history.replaceState({}, "", window.location.pathname);
      } else {
        const profile = effectiveMode === "signin"
          ? await loginAccount(form.email, form.password)
          : await registerAccount({ email: form.email, password: form.password, display_name: form.name, organization_name: form.organization });
        onAuthenticated(profile);
      }
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Authentication failed"); }
    finally { setBusy(false); }
  }

  async function googleCredential(credential: string) {
    setBusy(true); setError(""); setNotice("");
    try {
      const profile = await continueWithGoogle(
        credential,
        effectiveMode === "register" ? form.organization.trim() || undefined : undefined,
      );
      onAuthenticated(profile);
    } catch (reason) { setError(reason instanceof Error ? reason.message : "Google sign-in failed"); }
    finally { setBusy(false); }
  }

  const heading = effectiveMode === "signin" ? "Sign in to Abiotic Mind" : effectiveMode === "register" ? "Start a secure training lab" : effectiveMode === "forgot" ? "Recover your account" : "Choose a new password";

  return <main className="auth-shell">
    <section className="auth-story">
      <div className="auth-brand"><span><Atom size={27} /></span><strong>ABIOTIC MIND</strong></div>
      <div className="auth-promise"><p>OPEN MODEL OPERATIONS</p><h1>Professional fine-tuning, on your GPUs or ours.</h1><p>One secure workspace for Hugging Face models, validated training data, local machines, and isolated cloud runners.</p></div>
      <div className="auth-points"><span><ShieldCheck size={17} /> Tenant-isolated control plane</span><span><Server size={17} /> Signed local GPU agents</span><span><CloudCog size={17} /> Managed cloud capacity</span></div>
      <small>Open-source execution layer · LLaMA-Factory · Your model licenses remain yours</small>
    </section>
    <section className="auth-form-side"><form className="auth-card" onSubmit={submit}><div className="auth-card-heading"><span className="auth-lock"><KeyRound size={18} /></span><div><p>{effectiveMode === "signin" ? "WELCOME BACK" : effectiveMode === "register" ? "CREATE WORKSPACE" : "ACCOUNT SECURITY"}</p><h2>{heading}</h2></div></div>
      {(effectiveMode === "signin" || effectiveMode === "register") && <><GoogleSignInButton clientId={providers?.google.enabled ? providers.google.client_id : null} context={effectiveMode} disabled={busy} onCredential={(credential) => void googleCredential(credential)} onError={setError} /><div className="auth-divider"><span>or continue with email</span></div></>}
      {effectiveMode === "register" && <div className="auth-field-row"><label>Your name<input required minLength={1} maxLength={100} value={form.name} onChange={(event) => setForm({ ...form, name: event.target.value })} autoComplete="name" /></label><label>Organization<input required minLength={1} maxLength={100} value={form.organization} onChange={(event) => setForm({ ...form, organization: event.target.value })} autoComplete="organization" /></label></div>}
      {effectiveMode !== "reset" && <label>Email address<input required type="email" value={form.email} onChange={(event) => setForm({ ...form, email: event.target.value })} autoComplete="email" /></label>}
      {effectiveMode !== "forgot" && <label>Password<input required type="password" minLength={effectiveMode === "signin" ? 1 : 12} value={form.password} onChange={(event) => setForm({ ...form, password: event.target.value })} autoComplete={effectiveMode === "signin" ? "current-password" : "new-password"} /><small>{effectiveMode === "signin" ? "Use your workspace password." : "12+ characters; combine letters and numbers."}</small></label>}
      {effectiveMode === "signin" && <button className="forgot-link" type="button" onClick={() => setMode("forgot")}>Forgot password?</button>}
      {notice && <div className="auth-success">{notice}</div>}
      {error && <div className="auth-error">{error}</div>}
      <button className="primary-button auth-submit" disabled={busy}>{busy ? "Working securely…" : effectiveMode === "signin" ? "Sign in" : effectiveMode === "register" ? "Create workspace" : effectiveMode === "forgot" ? "Send reset link" : "Reset password"}</button>
      <div className="auth-switch"><span>{effectiveMode === "signin" ? "New to Abiotic Mind?" : "Return to your workspace?"}</span><button type="button" onClick={() => { setMode(effectiveMode === "signin" ? "register" : "signin"); setError(""); setNotice(""); }}>{effectiveMode === "signin" ? "Create an account" : "Sign in"}</button></div>
    </form></section>
  </main>;
}

export default function Home() {
  const [profile, setProfile] = useState<Profile | null>(null);
  const [booting, setBooting] = useState(true);
  const [active, setActive] = useState("Overview");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [accountOpen, setAccountOpen] = useState(false);
  const [selectedModel, setSelectedModel] = useState("Qwen/Qwen2.5-7B-Instruct");

  useEffect(() => { restoreSession().then(setProfile).finally(() => setBooting(false)); }, []);

  function navigate(destination: string) {
    setActive(destination); setSidebarOpen(false); setAccountOpen(false); window.scrollTo({ top: 0 });
  }

  async function signOut() {
    await logoutAccount(); setProfile(null); setAccountOpen(false);
  }

  if (booting) return <main className="boot-screen"><span><Atom size={29} /></span><strong>ABIOTIC MIND</strong><p>Establishing a secure session…</p></main>;
  if (!profile) return <AuthScreen onAuthenticated={setProfile} />;

  return <main className="app-shell">
    <button className="mobile-menu" onClick={() => setSidebarOpen(true)} aria-label="Open navigation"><Menu size={21} /></button>
    {sidebarOpen && <button className="sidebar-scrim" onClick={() => setSidebarOpen(false)} aria-label="Close navigation" />}
    <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
      <div className="brand-row"><div className="brand-mark"><Atom size={25} /></div><span>Abiotic Mind</span><button className="sidebar-close" onClick={() => setSidebarOpen(false)} aria-label="Close navigation"><X size={18} /></button></div>
      <nav className="primary-nav" aria-label="Main navigation">{navItems.map(({ label, icon: Icon }) => <button key={label} className={active === label ? "active" : ""} onClick={() => navigate(label)}><Icon size={19} strokeWidth={1.7} /><span>{label}</span></button>)}</nav>
      <div className="security-card"><ShieldCheck size={18} /><div><strong>Secure control plane</strong><span><i /> Authenticated</span></div></div>
    </aside>
    <section className="workspace">
      <header className="topbar"><div className="topbar-context"><span>Organization</span><strong>{profile.organization.name}</strong></div><div className="topbar-actions"><button className="icon-button" aria-label="Search"><Search size={18} /></button><button className="primary-button" onClick={() => navigate("Training")}><Plus size={18} /> New training run</button><div className="account-wrap"><button className="account-button" onClick={() => setAccountOpen(!accountOpen)}><span>{profile.user.display_name.slice(0, 1).toUpperCase()}</span><span><strong>{profile.user.display_name}</strong><small>{profile.organization.role}</small></span><ChevronDown size={15} /></button>{accountOpen && <div className="account-menu"><div><strong>{profile.user.display_name}</strong><small>{profile.user.email}</small></div><button onClick={signOut}><LogOut size={15} /> Sign out</button></div>}</div></div></header>
      <div className="content"><div className="page-heading"><div><p className="eyebrow">{active === "Overview" ? "OPERATIONS" : "WORKSPACE"}</p><h1>{active === "Overview" ? "Training overview" : active}</h1><p>{descriptions[active]}</p></div>{["Models", "Training"].includes(active) && <div className="selected-model-chip"><span>{selectedModel.split("/").at(-1)?.[0]}</span><div><small>Selected model</small><strong>{selectedModel.split("/").at(-1)}</strong></div></div>}</div>
        {active === "Overview" && <OverviewWorkspace onNavigate={navigate} />}
        {active === "Models" && <ModelsWorkspace onSelect={(model) => { setSelectedModel(model); navigate("Training"); }} />}
        {active === "Datasets" && <DatasetsWorkspace profile={profile} />}
        {active === "Training" && <TrainingWorkspace key={selectedModel} profile={profile} selectedModel={selectedModel} onCreated={() => navigate("Overview")} />}
        {active === "Runners" && <RunnersWorkspace />}
        {active === "Evaluate" && <EvaluateWorkspace />}
        {active === "Settings" && <SettingsWorkspace profile={profile} />}
      </div>
    </section>
  </main>;
}
