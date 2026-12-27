import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cloud,
  Database,
  Play,
  Plus,
  RefreshCw,
  ShieldCheck,
  Trash2,
} from "lucide-react";
import { api } from "../services/api";

interface ConnectorsPanelProps {
  projectId: string;
  onSyncedDataset: (datasetId: string) => Promise<void>;
  onOpenEngineer: () => void;
}

const CAT_LABELS: Record<string, string> = {
  all: "All Platforms",
  warehouse: "Cloud Warehouses",
  paid_media: "Paid Media",
  owned_commerce: "Owned & Commerce",
};

export const ConnectorsPanel: React.FC<ConnectorsPanelProps> = ({
  projectId,
  onSyncedDataset,
  onOpenEngineer,
}) => {
  const [catalog, setCatalog] = useState<any[]>([]);
  const [connections, setConnections] = useState<any[]>([]);
  const [runs, setRuns] = useState<any[]>([]);
  const [catFilter, setCatFilter] = useState<string>("all");
  const [expandedMetrics, setExpandedMetrics] = useState<Record<string, boolean>>({});
  const [selectedSpec, setSelectedSpec] = useState<any | null>(null);
  const [connName, setConnName] = useState("");
  const [connMode, setConnMode] = useState<"sandbox_demo" | "live_api">("sandbox_demo");
  const [connConfig, setConnConfig] = useState<Record<string, string>>({});
  const [busyId, setBusyId] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      const [cat, conns, r] = await Promise.all([
        api.listConnectorCatalog(),
        api.listConnections(projectId),
        api.listConnectorRuns(projectId),
      ]);
      setCatalog(cat);
      setConnections(conns);
      setRuns(r);
    } catch (e: any) {
      setErrMsg(e.message);
    }
  };

  useEffect(() => {
    loadAll();
  }, [projectId]);

  const filteredCatalog =
    catFilter === "all" ? catalog : catalog.filter((c) => c.category === catFilter);

  const handleQuickSandboxSync = async (spec: any) => {
    setBusyId(spec.connector_id);
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const conn = await api.createConnection({
        project_id: projectId,
        connector_id: spec.connector_id,
        name: `${spec.name} Demo`,
        mode: "sandbox_demo",
        config: {},
      });
      const res = await api.syncConnection(conn.id);
      setStatusMsg(
        `Synced ${res.rows_ingested.toLocaleString()} rows from ${spec.name} (Sandbox Demo) with ${res.columns_mapped} auto-mapped semantic fields.`
      );
      await loadAll();
      if (res.dataset?.id) await onSyncedDataset(res.dataset.id);
    } catch (e: any) {
      setErrMsg(e.message);
    } finally {
      setBusyId(null);
    }
  };

  const handleCreateConfigured = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedSpec) return;
    setBusyId("create");
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const conn = await api.createConnection({
        project_id: projectId,
        connector_id: selectedSpec.connector_id,
        name: connName.trim() || `${selectedSpec.name} (${connMode === "live_api" ? "Live" : "Sandbox"})`,
        mode: connMode,
        config: connConfig,
      });
      const test = await api.testConnection(conn.id);
      setStatusMsg(test.message);
      setSelectedSpec(null);
      setConnConfig({});
      await loadAll();
    } catch (err: any) {
      setErrMsg(err.message);
    } finally {
      setBusyId(null);
    }
  };

  const handleSyncExisting = async (conn: any) => {
    setBusyId(conn.id);
    setErrMsg(null);
    setStatusMsg(null);
    try {
      const res = await api.syncConnection(conn.id);
      setStatusMsg(
        `Synced ${res.rows_ingested.toLocaleString()} rows from ${conn.name} (${res.mode}) — dataset "${res.dataset?.name}" ready.`
      );
      await loadAll();
      if (res.dataset?.id) await onSyncedDataset(res.dataset.id);
    } catch (e: any) {
      setErrMsg(e.message);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="p-4 space-y-5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-[#0F2942] flex items-center gap-1.5">
            <Cloud className="w-4 h-4 text-[#1D4ED8]" /> Live Ad-Platform, Owned-Channel & Warehouse Connectors ({catalog.length})
          </h3>
          <p className="text-xs text-slate-600 mt-0.5">
            Connect Cloud Warehouses (read-only SQL pushdown), Paid Media APIs, and Owned/Commerce platforms. Credentials live strictly in backend env / GCP Secret Manager — never in SQLite or browser state.
          </p>
        </div>
        {connections.length >= 2 && (
          <button
            type="button"
            onClick={onOpenEngineer}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800"
          >
            Unify Synced Sources in Engineer →
          </button>
        )}
      </div>

      {statusMsg && (
        <div className="flex items-start gap-2 text-xs text-emerald-900 bg-emerald-50 border border-emerald-200 px-3 py-2 rounded">
          <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-emerald-700" />
          <span>{statusMsg}</span>
        </div>
      )}
      {errMsg && (
        <div className="flex items-start gap-2 text-xs text-rose-900 bg-rose-50 border border-rose-200 px-3 py-2 rounded">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" />
          <span>{errMsg}</span>
        </div>
      )}

      {/* Active Project Connections */}
      {connections.length > 0 && (
        <div className="border border-slate-200 rounded-md overflow-hidden">
          <div className="bg-slate-50 px-3 py-2 border-b border-slate-200 flex items-center justify-between">
            <span className="text-xs font-semibold text-[#0F2942]">
              Active Project Connections ({connections.length})
            </span>
            <span className="text-[11px] text-slate-500">Project-isolated · Auto-mapped to Isaac Semantic Registry</span>
          </div>
          <div className="divide-y divide-slate-100">
            {connections.map((c) => (
              <div key={c.id} className="px-3 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
                <div>
                  <div className="font-semibold text-[#0F2942] flex items-center gap-2">
                    <span>{c.name}</span>
                    <span
                      className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${
                        c.mode === "live_api"
                          ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
                          : "bg-amber-50 text-amber-800 border border-amber-200"
                      }`}
                    >
                      {c.mode === "live_api" ? "LIVE API" : "SANDBOX DEMO"}
                    </span>
                    <span className="text-[10px] text-slate-500">{c.connector_name}</span>
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    Status: <span className="font-medium text-slate-700">{c.status}</span>
                    {c.last_sync_at ? ` · Last synced ${c.last_sync_at.slice(0, 19).replace("T", " ")}` : " · Never synced"}
                  </div>
                </div>
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    disabled={busyId === c.id}
                    onClick={() => handleSyncExisting(c)}
                    className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium bg-[#1D4ED8] text-white rounded hover:bg-blue-800 disabled:opacity-50"
                  >
                    <RefreshCw className={`w-3 h-3 ${busyId === c.id ? "animate-spin" : ""}`} />
                    {busyId === c.id ? "Syncing..." : "Sync Now"}
                  </button>
                  <button
                    type="button"
                    onClick={async () => {
                      await api.deleteConnection(c.id);
                      await loadAll();
                    }}
                    className="p-1 text-slate-400 hover:text-rose-600 rounded border border-slate-200"
                    title="Delete connection"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Live / Custom Configuration Drawer */}
      {selectedSpec && (
        <form onSubmit={handleCreateConfigured} className="border border-blue-300 bg-blue-50/40 rounded-md p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <div className="text-xs font-semibold text-[#0F2942]">
                Configure {selectedSpec.name} ({selectedSpec.api_version})
              </div>
              <div className="text-[11px] text-slate-600">
                Required backend env var(s):{" "}
                <code className="bg-white px-1 py-0.5 rounded border border-slate-200 text-[10px]">
                  {(selectedSpec.required_env_vars || []).join(", ")}
                </code>
              </div>
            </div>
            <button
              type="button"
              onClick={() => setSelectedSpec(null)}
              className="text-xs text-slate-500 hover:text-slate-800"
            >
              Cancel
            </button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
            <div>
              <label className="block text-[11px] font-medium text-slate-700 mb-1">Connection Name</label>
              <input
                value={connName}
                onChange={(e) => setConnName(e.target.value)}
                placeholder={`${selectedSpec.name} Production`}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded bg-white"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-700 mb-1">Execution Mode</label>
              <select
                value={connMode}
                onChange={(e) => setConnMode(e.target.value as any)}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded bg-white"
              >
                <option value="sandbox_demo">Sandbox Demo (Simulated platform-accurate telemetry)</option>
                <option value="live_api">Live API (Requires backend env credentials)</option>
              </select>
            </div>
            {(selectedSpec.config_fields || []).map((f: any) => (
              <div key={f.key} className={f.key === "sql_query" ? "sm:col-span-2" : ""}>
                <label className="block text-[11px] font-medium text-slate-700 mb-1">
                  {f.label} {f.required && connMode === "live_api" ? "*" : ""}
                </label>
                <input
                  value={connConfig[f.key] || ""}
                  onChange={(e) => setConnConfig({ ...connConfig, [f.key]: e.target.value })}
                  placeholder={f.placeholder}
                  className="w-full px-2.5 py-1.5 border border-slate-300 rounded bg-white font-mono text-[11px]"
                />
              </div>
            ))}
          </div>
          <div className="flex items-center justify-between pt-1">
            <span className="text-[11px] text-slate-600 inline-flex items-center gap-1">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-700" />
              {selectedSpec.category === "warehouse"
                ? "Read-only SQL enforced (DDL/DML blocked automatically)."
                : "Credentials read strictly from server env / GCP Secret Manager."}
            </span>
            <button
              type="submit"
              disabled={busyId === "create"}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800"
            >
              <Plus className="w-3.5 h-3.5" /> Save Connection
            </button>
          </div>
        </form>
      )}

      {/* Category Filter Pills */}
      <div className="flex flex-wrap items-center gap-1.5">
        {Object.entries(CAT_LABELS).map(([key, label]) => {
          const count = key === "all" ? catalog.length : catalog.filter((c) => c.category === key).length;
          return (
            <button
              key={key}
              type="button"
              onClick={() => setCatFilter(key)}
              className={`px-3 py-1 text-xs font-medium rounded border ${
                catFilter === key
                  ? "bg-[#0F2942] text-white border-[#0F2942]"
                  : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
              }`}
            >
              {label} ({count})
            </button>
          );
        })}
      </div>

      {/* Connector Catalog Grid with Public API Metrics Inspector */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {filteredCatalog.map((spec) => {
          const isExp = !!expandedMetrics[spec.connector_id];
          return (
            <div key={spec.connector_id} className="border border-slate-200 rounded-md p-3 bg-white space-y-2">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-xs font-semibold text-[#0F2942] flex items-center gap-1.5">
                    <Database className="w-3.5 h-3.5 text-[#1D4ED8]" />
                    {spec.name}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5">
                    {spec.api_version} · Auth: {spec.auth_type}
                  </div>
                </div>
                <span
                  className={`text-[10px] px-2 py-0.5 rounded font-medium border ${
                    spec.live_credentials_ready
                      ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                      : "bg-slate-50 text-slate-600 border-slate-200"
                  }`}
                >
                  {spec.live_credentials_ready ? "Live Env Ready" : "Sandbox Ready"}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-1.5 pt-1">
                <button
                  type="button"
                  disabled={busyId === spec.connector_id}
                  onClick={() => handleQuickSandboxSync(spec)}
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium bg-[#1D4ED8] text-white rounded hover:bg-blue-800 disabled:opacity-50"
                >
                  <Play className="w-3 h-3" />
                  {busyId === spec.connector_id ? "Syncing..." : "1-Click Sandbox Sync"}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSelectedSpec(spec);
                    setConnName(`${spec.name} Production`);
                    setConnMode(spec.live_credentials_ready ? "live_api" : "sandbox_demo");
                    setConnConfig({});
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium bg-white text-slate-700 border border-slate-300 rounded hover:bg-slate-50"
                >
                  Configure Live API
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setExpandedMetrics((prev) => ({ ...prev, [spec.connector_id]: !prev[spec.connector_id] }))
                  }
                  className="inline-flex items-center gap-0.5 text-[11px] text-[#1D4ED8] hover:underline ml-auto"
                >
                  {isExp ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                  API Metrics ({(spec.public_api_metrics || []).length})
                </button>
              </div>

              {isExp && (
                <div className="mt-2 pt-2 border-t border-slate-100 space-y-2 text-[11px]">
                  <div>
                    <div className="font-semibold text-slate-700">Public API Metrics:</div>
                    <ul className="list-disc pl-4 text-slate-600 space-y-0.5 mt-0.5">
                      {(spec.public_api_metrics || []).map((m: string, idx: number) => (
                        <li key={idx}>{m}</li>
                      ))}
                    </ul>
                  </div>
                  <div>
                    <div className="font-semibold text-slate-700">Dimensions:</div>
                    <div className="text-slate-600">{(spec.public_api_dimensions || []).join(" · ")}</div>
                  </div>
                  {spec.restricted_or_unavailable?.length > 0 && (
                    <div className="bg-amber-50/70 border border-amber-200 rounded p-2 text-amber-900">
                      <div className="font-semibold">API Restrictions / Not Exposed Publicly:</div>
                      <ul className="list-disc pl-4 mt-0.5 space-y-0.5">
                        {spec.restricted_or_unavailable.map((r: string, idx: number) => (
                          <li key={idx}>{r}</li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Sync Run Audit Trail */}
      {runs.length > 0 && (
        <div className="border border-slate-200 rounded-md overflow-hidden">
          <div className="bg-slate-50 px-3 py-2 border-b border-slate-200 text-xs font-semibold text-[#0F2942]">
            Recent Sync Audit Log ({runs.length})
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-50/70 text-slate-600 border-b border-slate-200">
                <tr>
                  <th className="px-3 py-1.5">Connector</th>
                  <th className="px-3 py-1.5">Mode</th>
                  <th className="px-3 py-1.5">Status</th>
                  <th className="px-3 py-1.5 text-right">Rows</th>
                  <th className="px-3 py-1.5">Completed</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {runs.slice(0, 10).map((r) => (
                  <tr key={r.id}>
                    <td className="px-3 py-1.5 font-medium text-[#0F2942]">{r.connector_id}</td>
                    <td className="px-3 py-1.5 text-slate-600">{r.mode}</td>
                    <td className="px-3 py-1.5">
                      <span
                        className={`text-[10px] px-1.5 py-0.5 rounded font-medium ${
                          r.status === "completed" ? "bg-emerald-50 text-emerald-800" : "bg-rose-50 text-rose-800"
                        }`}
                      >
                        {r.status}
                      </span>
                    </td>
                    <td className="px-3 py-1.5 text-right">{r.rows_ingested.toLocaleString()}</td>
                    <td className="px-3 py-1.5 text-slate-500">{r.completed_at?.slice(0, 19).replace("T", " ")}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};
