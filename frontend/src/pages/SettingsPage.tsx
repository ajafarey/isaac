import React, { useEffect, useState } from "react";
import { KeyRound, Plug, Plus, Shield, ShieldOff } from "lucide-react";
import { api } from "../services/api";

interface SettingsPageProps {
  projectId: string;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({ projectId }) => {
  const [llm, setLlm] = useState<any>({ provider: "gemini", model: "gemini-3.8-flash", ollama_base_url: "http://127.0.0.1:11434" });
  const [llmModels, setLlmModels] = useState<string[]>([
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-4-helium",
    "gemini-4-carbon",
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-argon",
  ]);
  const [llmSaved, setLlmSaved] = useState(false);
  const [grants, setGrants] = useState<any[]>([]);
  const [audit, setAudit] = useState<any[]>([]);
  const [adapters, setAdapters] = useState<any[]>([]);
  const [suDenoms, setSuDenoms] = useState<any>(null);
  const [suUrl, setSuUrl] = useState<string>("");
  const [suMsg, setSuMsg] = useState<string | null>(null);
  const [suErr, setSuErr] = useState<string | null>(null);
  const [kpis, setKpis] = useState<any[]>([]);
  // Priority 5: Enterprise Identity / RBAC & Permissioned Scheduled Monitors
  const [identity, setIdentity] = useState<any>(null);
  const [healthInfo, setHealthInfo] = useState<any>(null);
  const [schedJobs, setSchedJobs] = useState<any[]>([]);
  const [schedRuns, setSchedRuns] = useState<any[]>([]);
  const [datasets, setDatasets] = useState<any[]>([]);
  const [schedDsId, setSchedDsId] = useState<string>("");
  const [schedType, setSchedType] = useState<string>("kpi_anomaly_monitor");
  const [schedCron, setSchedCron] = useState<string>("0 8 * * 1");
  const [schedName, setSchedName] = useState<string>("");
  const [schedMsg, setSchedMsg] = useState<string | null>(null);
  const [schedErr, setSchedErr] = useState<string | null>(null);

  // New permission grant form (L2-L5)
  const [grantLevel, setGrantLevel] = useState("L2");
  const [grantAuth, setGrantAuth] = useState("");
  const [grantScope, setGrantScope] = useState("");
  const [grantCap, setGrantCap] = useState("discovery_engine");
  const [permError, setPermError] = useState<string | null>(null);

  // Custom KPI form
  const [kpiId, setKpiId] = useState("");
  const [kpiName, setKpiName] = useState("");
  const [kpiFormula, setKpiFormula] = useState("(SUM(revenue) - SUM(spend)) / SUM(spend)");

  const loadAll = async () => {
    const [l, mRes, g, au, ad, kp, suD, me, hlth, sJobs, sRuns, dss] = await Promise.all([
      api.getLlmSettings(),
      api.getLlmModels().catch(() => ({ models: [] })),
      api.listPermissions(projectId),
      api.permissionAudit(),
      api.listAdapters(),
      api.getKpis(projectId),
      api.syntheticUsaDenominators(projectId).catch(() => ({ denominators: null })),
      api.authMe().catch(() => null),
      api.health().catch(() => null),
      api.listScheduledJobs(projectId).catch(() => []),
      api.listScheduledRuns(projectId).catch(() => []),
      api.listDatasets(projectId).catch(() => []),
    ]);
    setLlm({ ...l });
    if (mRes?.models?.length) setLlmModels(mRes.models);
    setGrants(g);
    setAudit(au);
    setAdapters(ad);
    setKpis(kp.custom_kpis || []);
    setSuDenoms(suD?.denominators || null);
    setIdentity(me);
    setHealthInfo(hlth);
    setSchedJobs(sJobs);
    setSchedRuns(sRuns);
    setDatasets(dss);
    if (!schedDsId && dss.length) setSchedDsId(dss[0].id);
  };

  useEffect(() => {
    loadAll();
  }, [projectId]);

  const handleSaveLlm = async () => {
    await api.updateLlmSettings(llm);
    setLlmSaved(true);
    setTimeout(() => setLlmSaved(false), 2500);
    await loadAll();
  };

  const handleEnableLevel = async () => {
    setPermError(null);
    try {
      await api.upsertPermission({
        project_id: projectId,
        agency_level: grantLevel,
        capability: grantCap,
        enabled: true,
        authorizing_party: grantAuth,
        scope_description: grantScope,
      });
      setGrantAuth("");
      setGrantScope("");
      await loadAll();
    } catch (err: any) {
      setPermError(err.message);
    }
  };

  const handleAddKpi = async () => {
    if (!kpiId.trim() || !kpiName.trim() || !kpiFormula.trim()) return;
    await api.createCustomKpi({
      project_id: projectId,
      metric_id: kpiId,
      name: kpiName,
      formula: kpiFormula,
      unit: "ratio",
    });
    setKpiId("");
    setKpiName("");
    await loadAll();
  };

  return (
    <div className="space-y-5">
      <div className="border-b border-slate-200 pb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-semibold text-[#0F2942]">Settings, Permissions (L0–L5) & Integrations</h2>
          <p className="text-xs text-slate-600">
            Configure provider-independent LLM orchestration, enterprise SSO/RBAC, scheduled monitoring, custom KPIs, and ecosystem adapters.
          </p>
        </div>
        {identity && (
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="px-2 py-1 rounded bg-slate-100 border border-slate-200 text-slate-700">
              Identity: <strong className="text-[#0F2942]">{identity.email}</strong> ({identity.auth_source})
            </span>
            <span className="px-2 py-1 rounded bg-blue-50 border border-blue-200 text-blue-900 font-semibold uppercase">
              RBAC: {identity.role}
            </span>
            {healthInfo?.storage && (
              <span className="px-2 py-1 rounded bg-emerald-50 border border-emerald-200 text-emerald-900">
                Metadata DB: <strong>{healthInfo.storage.metadata_backend}</strong>
              </span>
            )}
          </div>
        )}
      </div>

      {/* Section 1: Permissioned Agency Matrix (§8) */}
      <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3 text-xs">
        <div className="flex items-center gap-2">
          <Shield className="w-4 h-4 text-[#0F2942]" />
          <h3 className="text-sm font-semibold text-[#0F2942]">Permissioned Agency Matrix (L0–L5 · Backend Enforced)</h3>
        </div>
        <p className="text-slate-600">
          L0 and L1 are enabled by default. Elevated autonomous capabilities (L2–L5) remain strictly disabled until explicitly authorized with an authorizing party and scope, and are revocable immediately.
        </p>

        <div className="overflow-x-auto border border-slate-200 rounded">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 border-b border-slate-200">
              <tr>
                <th className="px-3 py-2">Level</th>
                <th className="px-3 py-2">Capability</th>
                <th className="px-3 py-2">Scope Description</th>
                <th className="px-3 py-2">Authorizing Party</th>
                <th className="px-3 py-2">Status</th>
                <th className="px-3 py-2">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {grants.map((g) => (
                <tr key={g.id}>
                  <td className="px-3 py-2 font-bold text-[#0F2942]">{g.agency_level}</td>
                  <td className="px-3 py-2 font-mono text-[11px]">{g.capability}</td>
                  <td className="px-3 py-2 text-slate-700">{g.scope_description}</td>
                  <td className="px-3 py-2 text-slate-600">{g.authorizing_party || "—"}</td>
                  <td className="px-3 py-2">
                    <span
                      className={`px-2 py-0.5 rounded text-[10px] font-semibold ${
                        g.enabled && !g.revoked_at
                          ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                          : "bg-slate-100 text-slate-600 border border-slate-200"
                      }`}
                    >
                      {g.revoked_at ? "Revoked" : g.enabled ? "Enabled" : "Disabled"}
                    </span>
                  </td>
                  <td className="px-3 py-2">
                    {g.enabled && !g.revoked_at && !["L0", "L1"].includes(g.agency_level) && (
                      <button
                        type="button"
                        onClick={async () => {
                          await api.revokePermission(g.id);
                          await loadAll();
                        }}
                        className="inline-flex items-center gap-1 text-rose-700 hover:underline font-medium"
                      >
                        <ShieldOff className="w-3.5 h-3.5" /> Revoke
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Authorize Elevated Agency Form */}
        <div className="grid grid-cols-1 md:grid-cols-5 gap-2 bg-slate-50 p-3 rounded border border-slate-200 items-end">
          <div>
            <label className="block text-[10px] font-semibold text-slate-600 mb-1">Agency Level</label>
            <select value={grantLevel} onChange={(e) => setGrantLevel(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
              <option value="L2">L2 — Autonomous Discovery</option>
              <option value="L3">L3 — Continuous Monitoring</option>
              <option value="L4">L4 — Intervention Recs</option>
              <option value="L5">L5 — External Execution</option>
            </select>
          </div>
          <div>
            <label className="block text-[10px] font-semibold text-slate-600 mb-1">Capability</label>
            <input value={grantCap} onChange={(e) => setGrantCap(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white" />
          </div>
          <div>
            <label className="block text-[10px] font-semibold text-slate-600 mb-1">Authorizing Party</label>
            <input value={grantAuth} onChange={(e) => setGrantAuth(e.target.value)} placeholder="e.g. Client Director" className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white" />
          </div>
          <div>
            <label className="block text-[10px] font-semibold text-slate-600 mb-1">Scope</label>
            <input value={grantScope} onChange={(e) => setGrantScope(e.target.value)} placeholder="Approved synthetic test" className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white" />
          </div>
          <button
            type="button"
            onClick={handleEnableLevel}
            className="px-3 py-1.5 bg-[#0F2942] text-white font-medium rounded hover:bg-slate-800"
          >
            Authorize Grant
          </button>
        </div>
        {permError && <div className="text-rose-700 bg-rose-50 border border-rose-200 p-2 rounded">{permError}</div>}
      </div>

      {/* Section 2: LLM Provider & Custom KPIs */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
          <div className="flex items-center gap-2">
            <KeyRound className="w-4 h-4 text-[#1D4ED8]" />
            <h3 className="text-sm font-semibold text-[#0F2942]">LLM Provider Configuration (Metadata-Only Privacy)</h3>
          </div>
          <p className="text-[11px] text-slate-500">
            Default: Gemini. Switch providers anytime. API keys are managed exclusively via backend environment variables / Secret Manager (never stored in browser or SQLite), and every outbound payload passes through PII & raw-row redaction.
          </p>
          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="block text-[11px] text-slate-600 mb-1">Provider</label>
              <select value={llm.provider} onChange={(e) => setLlm({ ...llm, provider: e.target.value })} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                <option value="gemini">Google Gemini (Default)</option>
                <option value="openai">OpenAI</option>
                <option value="anthropic">Anthropic Claude</option>
                <option value="ollama">Local Ollama (Open-Source)</option>
                <option value="deterministic">Deterministic Registry Only (Offline)</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] text-slate-600 mb-1">Model Name (Gemini 3.5+ / 4.x)</label>
              {llm.provider === "gemini" ? (
                <select
                  value={llm.model || "gemini-3.8-flash"}
                  onChange={(e) => setLlm({ ...llm, model: e.target.value })}
                  className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white"
                >
                  {Array.from(new Set([llm.model || "gemini-3.8-flash", ...llmModels])).map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              ) : (
                <input value={llm.model || ""} onChange={(e) => setLlm({ ...llm, model: e.target.value })} className="w-full px-2 py-1.5 border border-slate-300 rounded" />
              )}
            </div>
          </div>
          <div className="p-2.5 rounded border border-slate-200 bg-slate-50 text-[11px] text-slate-700">
            <div className="font-semibold text-[#0F2942]">Backend Credential Status</div>
            <div className="mt-0.5">
              {llm.has_api_key
                ? `Active (${llm.credential_source || "backend_env"}) — Gemini/LLM-assisted reasoning enabled.`
                : "Not configured in backend environment (set GEMINI_API_KEY in Cloud Run Variables/Secret Manager or local .env). Running in transparent Deterministic Fallback mode."}
            </div>
          </div>
          <button
            type="button"
            onClick={handleSaveLlm}
            className="px-3.5 py-1.5 bg-[#1D4ED8] text-white font-medium rounded hover:bg-blue-800"
          >
            {llmSaved ? "Saved Provider Config" : "Save LLM Provider"}
          </button>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
          <h3 className="text-sm font-semibold text-[#0F2942]">Custom KPI Definitions (Safe Ratio DSL)</h3>
          <div className="grid grid-cols-2 gap-2">
            <input value={kpiId} onChange={(e) => setKpiId(e.target.value)} placeholder="metric_id (e.g. net_roi)" className="px-2 py-1.5 border border-slate-300 rounded" />
            <input value={kpiName} onChange={(e) => setKpiName(e.target.value)} placeholder="Display Name" className="px-2 py-1.5 border border-slate-300 rounded" />
          </div>
          <div className="flex gap-2">
            <input value={kpiFormula} onChange={(e) => setKpiFormula(e.target.value)} className="flex-1 px-2 py-1.5 border border-slate-300 rounded font-mono text-[11px]" />
            <button type="button" onClick={handleAddKpi} className="inline-flex items-center gap-1 px-3 py-1.5 bg-[#0F2942] text-white rounded">
              <Plus className="w-3.5 h-3.5" /> Add
            </button>
          </div>
          <div className="space-y-1 max-h-32 overflow-y-auto">
            {kpis.map((k) => (
              <div key={k.id} className="flex items-center justify-between px-2.5 py-1.5 bg-slate-50 border border-slate-200 rounded">
                <span className="font-medium text-slate-800">{k.name}</span>
                <span className="font-mono text-[10px] text-slate-500">{k.formula}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Section 3: Ecosystem Adapters (§15) & Recent Permission Audit */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 text-xs">
        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-2.5">
          <div className="flex items-center gap-2">
            <Plug className="w-4 h-4 text-[#0F2942]" />
            <h3 className="text-sm font-semibold text-[#0F2942]">Ecosystem Interoperability Adapters (Optional)</h3>
          </div>
          <div className="space-y-1.5">
            {adapters.map((a) => (
              <div key={a.adapter_id} className="flex items-start justify-between gap-2 p-2 rounded border border-slate-200 bg-slate-50/50">
                <div>
                  <div className="font-semibold text-slate-800">{a.name}</div>
                  <div className="text-[11px] text-slate-600">{a.exchange}</div>
                </div>
                <span className="text-[10px] px-2 py-0.5 rounded bg-blue-50 text-blue-800 border border-blue-200 shrink-0">
                  {a.status}
                </span>
              </div>
            ))}
          </div>

          {/* Priority 2: Live + File Handoff SyntheticUSA Bidirectional Bridge */}
          <div className="mt-3 pt-3 border-t border-slate-200 space-y-2">
            <div className="font-semibold text-[#0F2942]">SyntheticUSA Bidirectional Bridge (Census PUMS Denominators)</div>
            <p className="text-[11px] text-slate-600">
              Sync Census population denominators &amp; Growth Matrix segments live from SyntheticUSA API or upload a SyntheticUSA export (.parquet / .csv / .json). Synced TAM denominators feed directly into Reach &amp; Frequency.
            </p>
            {suDenoms && (
              <div className="p-2 bg-emerald-50 border border-emerald-200 rounded text-[11px] text-emerald-900">
                <strong>Active SyntheticUSA Census TAM:</strong> {Number(suDenoms.total_tam_pop).toLocaleString()} population ({suDenoms.states_count} states, {suDenoms.macro_persona_count} macro-personas · via {suDenoms.transport})
              </div>
            )}
            <div className="flex flex-wrap items-center gap-2">
              <input
                value={suUrl}
                onChange={(e) => setSuUrl(e.target.value)}
                placeholder="Optional SyntheticUSA URL (e.g. http://127.0.0.1:8000)"
                className="flex-1 min-w-[200px] px-2 py-1 border border-slate-300 rounded bg-white text-[11px]"
              />
              <button
                type="button"
                onClick={async () => {
                  setSuErr(null);
                  setSuMsg(null);
                  try {
                    const r = await api.syntheticUsaIngest(projectId, { source_url: suUrl || undefined, materialize_dataset: true });
                    setSuDenoms(r.denominators);
                    setSuMsg(`Synced SyntheticUSA TAM (${Number(r.denominators.total_tam_pop).toLocaleString()} pop) and materialized segments dataset.`);
                  } catch (e: any) {
                    setSuErr(e.message);
                  }
                }}
                className="px-2.5 py-1 bg-[#1D4ED8] text-white rounded text-[11px] font-medium hover:bg-blue-800"
              >
                Sync Live API
              </button>
              <label className="cursor-pointer px-2.5 py-1 border border-slate-300 rounded bg-white text-slate-700 text-[11px] hover:bg-slate-50">
                Upload SyntheticUSA Export
                <input
                  type="file"
                  accept=".parquet,.csv,.json"
                  className="hidden"
                  onChange={async (ev) => {
                    const f = ev.target.files?.[0];
                    if (!f) return;
                    setSuErr(null);
                    setSuMsg(null);
                    try {
                      const r = await api.syntheticUsaUpload(projectId, f);
                      setSuDenoms(r.denominators);
                      setSuMsg(`Imported SyntheticUSA file (${Number(r.denominators.total_tam_pop).toLocaleString()} pop) into project.`);
                    } catch (e: any) {
                      setSuErr(e.message);
                    } finally {
                      ev.target.value = "";
                    }
                  }}
                />
              </label>
            </div>
            {suMsg && <div className="text-[11px] text-emerald-800 bg-emerald-50 border border-emerald-200 px-2.5 py-1 rounded">{suMsg}</div>}
            {suErr && <div className="text-[11px] text-rose-800 bg-rose-50 border border-rose-200 px-2.5 py-1 rounded">{suErr}</div>}
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-2.5">
          <h3 className="text-sm font-semibold text-[#0F2942]">Permission Enforcement Audit Log</h3>
          <div className="max-h-60 overflow-y-auto border border-slate-200 rounded">
            <table className="w-full text-[11px] text-left">
              <thead className="bg-slate-50 border-b border-slate-200 sticky top-0">
                <tr>
                  <th className="px-2.5 py-1.5">Level</th>
                  <th className="px-2.5 py-1.5">Action / Capability</th>
                  <th className="px-2.5 py-1.5">Result</th>
                  <th className="px-2.5 py-1.5">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {audit.slice(0, 20).map((r) => (
                  <tr key={r.id}>
                    <td className="px-2.5 py-1 font-bold">{r.agency_level}</td>
                    <td className="px-2.5 py-1">{r.action} ({r.capability})</td>
                    <td className="px-2.5 py-1">
                      <span className={r.allowed ? "text-emerald-700 font-medium" : "text-rose-700 font-medium"}>
                        {r.allowed ? "Allowed" : "Blocked"}
                      </span>
                    </td>
                    <td className="px-2.5 py-1 text-slate-400 tabular-nums">{String(r.created_at).slice(11, 19)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Priority 5: Permissioned L2-L5 Scheduled Monitoring & Autonomous Discovery */}
      <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#0F2942]">Permissioned Scheduled Monitoring & Autonomous Discovery (L2–L5)</h3>
            <p className="text-slate-600">
              Requires Director/Admin RBAC role AND an active, non-revoked L2–L5 permission grant above. Revoking a grant immediately halts scheduled execution.
            </p>
          </div>
          <span className="text-[11px] text-slate-500">{schedJobs.length} scheduled job(s) · {schedRuns.length} run(s)</span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-2 bg-slate-50 p-3 rounded border border-slate-200">
          <select value={schedDsId} onChange={(e) => setSchedDsId(e.target.value)} className="px-2 py-1.5 border border-slate-300 rounded bg-white">
            <option value="">Select dataset...</option>
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>{d.name}</option>
            ))}
          </select>
          <select value={schedType} onChange={(e) => setSchedType(e.target.value)} className="px-2 py-1.5 border border-slate-300 rounded bg-white">
            <option value="autonomous_discovery">L2: Autonomous Discovery</option>
            <option value="kpi_anomaly_monitor">L3: Continuous KPI Anomaly Monitor</option>
            <option value="intervention_advisor">L4: Autonomous Intervention Advisor</option>
          </select>
          <input value={schedCron} onChange={(e) => setSchedCron(e.target.value)} placeholder="0 8 * * 1" className="px-2 py-1.5 border border-slate-300 rounded bg-white font-mono" />
          <input value={schedName} onChange={(e) => setSchedName(e.target.value)} placeholder="Monitor name..." className="px-2 py-1.5 border border-slate-300 rounded bg-white" />
          <button
            type="button"
            disabled={!schedDsId}
            onClick={async () => {
              setSchedErr(null);
              setSchedMsg(null);
              try {
                await api.createScheduledJob({
                  project_id: projectId,
                  dataset_id: schedDsId,
                  name: schedName || `${schedType} Schedule`,
                  job_type: schedType,
                  schedule_cron: schedCron,
                });
                setSchedName("");
                setSchedMsg("Created permissioned scheduled job.");
                await loadAll();
              } catch (e: any) {
                setSchedErr(e.message);
              }
            }}
            className="px-3 py-1.5 bg-[#0F2942] text-white font-medium rounded hover:bg-slate-800 disabled:opacity-50"
          >
            Create Schedule
          </button>
        </div>

        {schedMsg && <div className="text-emerald-800 bg-emerald-50 border border-emerald-200 px-3 py-1.5 rounded">{schedMsg}</div>}
        {schedErr && <div className="text-rose-800 bg-rose-50 border border-rose-200 px-3 py-1.5 rounded">{schedErr}</div>}

        {schedJobs.length > 0 && (
          <div className="divide-y divide-slate-100 border border-slate-200 rounded">
            {schedJobs.map((j) => (
              <div key={j.id} className="px-3 py-2 flex flex-wrap items-center justify-between gap-2">
                <div>
                  <span className="font-semibold text-[#0F2942]">{j.name}</span>{" "}
                  <span className="px-1.5 py-0.5 rounded bg-blue-50 text-blue-800 text-[10px] font-bold">{j.agency_level}</span>{" "}
                  <span className="font-mono text-[11px] text-slate-500">{j.schedule_cron}</span>
                  <div className="text-[11px] text-slate-500">
                    Type: {j.job_type} · {j.last_run_at ? `Last run: ${j.last_run_at.slice(0, 19).replace("T", " ")}` : "Never triggered"}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={async () => {
                      setSchedErr(null);
                      setSchedMsg(null);
                      try {
                        const r = await api.triggerScheduledJob(j.id);
                        setSchedMsg(r.summary);
                        await loadAll();
                      } catch (e: any) {
                        setSchedErr(e.message);
                      }
                    }}
                    className="px-2.5 py-1 bg-[#1D4ED8] text-white rounded text-[11px] font-medium hover:bg-blue-800"
                  >
                    Trigger Run
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      await api.toggleScheduledJob(j.id, !j.enabled);
                      await loadAll();
                    }}
                    className="px-2 py-1 border border-slate-300 rounded text-[11px] text-slate-700"
                  >
                    {j.enabled ? "Pause" : "Resume"}
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      await api.deleteScheduledJob(j.id);
                      await loadAll();
                    }}
                    className="px-2 py-1 border border-rose-200 text-rose-700 rounded text-[11px]"
                  >
                    Delete
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};
