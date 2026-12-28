import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Play,
  RotateCcw,
  Send,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import { api } from "../services/api";

interface ActivationHubPanelProps {
  projectId: string;
  refreshTrigger?: number;
}

const CAT_LABELS: Record<string, string> = {
  all: "All Targets",
  paid_media: "Paid Media",
  programmatic_dsp: "Programmatic DSP",
  owned_lifecycle: "Owned & Lifecycle",
  investment_planning: "Planning & Agency IO",
};

const STATUS_BADGE: Record<string, string> = {
  proposed: "bg-amber-50 text-amber-800 border-amber-200",
  approved: "bg-blue-50 text-blue-800 border-blue-200",
  executed: "bg-emerald-50 text-emerald-800 border-emerald-200",
  rolled_back: "bg-slate-100 text-slate-700 border-slate-300",
  rejected: "bg-rose-50 text-rose-800 border-rose-200",
  failed: "bg-rose-100 text-rose-900 border-rose-300",
};

export const ActivationHubPanel: React.FC<ActivationHubPanelProps> = ({
  projectId,
  refreshTrigger = 0,
}) => {
  const [catalog, setCatalog] = useState<any[]>([]);
  const [proposals, setProposals] = useState<any[]>([]);
  const [catFilter, setCatFilter] = useState<string>("all");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [overrideReason, setOverrideReason] = useState<Record<string, string>>({});
  // Quick manual proposal form
  const [selTarget, setSelTarget] = useState<string>("meta_ads_activate");
  const [selAction, setSelAction] = useState<string>("budget_update");
  const [execMode, setExecMode] = useState<"dry_run_sandbox" | "live_api">("dry_run_sandbox");
  const [entityId, setEntityId] = useState<string>("cmp_q4_prospecting");
  const [curBudget, setCurBudget] = useState<string>("50000");
  const [propBudget, setPropBudget] = useState<string>("58000");
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const loadAll = async () => {
    try {
      const [cat, props] = await Promise.all([
        api.listActivationCatalog(),
        api.listActivationProposals(projectId),
      ]);
      setCatalog(cat);
      setProposals(props);
    } catch (e: any) {
      setErr(e.message);
    }
  };

  useEffect(() => {
    loadAll();
  }, [projectId, refreshTrigger]);

  const activeSpec = catalog.find((c) => c.target_id === selTarget);
  const filteredCatalog = catFilter === "all" ? catalog : catalog.filter((c) => c.category === catFilter);

  const handlePropose = async (e: React.FormEvent) => {
    e.preventDefault();
    setErr(null);
    setMsg(null);
    try {
      const p = await api.proposeActivation({
        project_id: projectId,
        target_id: selTarget,
        action_type: selAction,
        title: `${activeSpec?.name || selTarget}: ${selAction}`,
        execution_mode: execMode,
        payload: {
          entity_id: entityId,
          current_budget: Number(curBudget) || undefined,
          proposed_budget: Number(propBudget) || undefined,
        },
      });
      setMsg(`Created proposal "${p.title}" (${p.guardrail_passed ? "Guardrail PASS" : "Exceeds +/-25% Guardrail — Director Override Required"}).`);
      await loadAll();
    } catch (ex: any) {
      setErr(ex.message);
    }
  };

  return (
    <div className="bg-white border border-slate-200 rounded-md p-4 space-y-4 text-xs">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-[#0F2942] flex items-center gap-1.5">
            <Send className="w-4 h-4 text-[#1D4ED8]" /> L5 Digital Activation & Investment Execution Hub ({catalog.length} Platforms)
          </h3>
          <p className="text-slate-600 mt-0.5">
            Human-in-the-loop approval queue with +/-25% spend guardrails, exact API payload & rollback previews, and backend-enforced L5 permission gating.
          </p>
        </div>
        <span className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-100 border border-slate-200 text-[11px] text-slate-700">
          <ShieldCheck className="w-3.5 h-3.5 text-emerald-700" /> Director Approval + L5 Grant Required
        </span>
      </div>

      {msg && (
        <div className="flex items-start gap-2 bg-emerald-50 border border-emerald-200 text-emerald-900 px-3 py-2 rounded">
          <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5 text-emerald-700" />
          <span>{msg}</span>
        </div>
      )}
      {err && (
        <div className="flex items-start gap-2 bg-rose-50 border border-rose-200 text-rose-900 px-3 py-2 rounded">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" />
          <span>{err}</span>
        </div>
      )}

      {/* Quick Propose Form */}
      <form onSubmit={handlePropose} className="grid grid-cols-1 md:grid-cols-6 gap-2 bg-slate-50 border border-slate-200 rounded p-3">
        <div className="md:col-span-2">
          <label className="block text-[10px] font-medium text-slate-600 mb-0.5">Target Platform</label>
          <select
            value={selTarget}
            onChange={(e) => {
              const tid = e.target.value;
              setSelTarget(tid);
              const sp = catalog.find((c) => c.target_id === tid);
              if (sp?.supported_actions?.length) setSelAction(sp.supported_actions[0].action_type);
            }}
            className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white"
          >
            {catalog.map((c) => (
              <option key={c.target_id} value={c.target_id}>
                {c.name} ({c.live_credentials_ready ? "Live Ready" : "Dry-Run"})
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-[10px] font-medium text-slate-600 mb-0.5">Action</label>
          <select value={selAction} onChange={(e) => setSelAction(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
            {(activeSpec?.supported_actions || []).map((a: any) => (
              <option key={a.action_type} value={a.action_type}>
                {a.label}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-[10px] font-medium text-slate-600 mb-0.5">Current / Proposed ($)</label>
          <div className="flex gap-1">
            <input value={curBudget} onChange={(e) => setCurBudget(e.target.value)} className="w-1/2 px-1.5 py-1.5 border border-slate-300 rounded bg-white" placeholder="Curr" />
            <input value={propBudget} onChange={(e) => setPropBudget(e.target.value)} className="w-1/2 px-1.5 py-1.5 border border-slate-300 rounded bg-white" placeholder="Prop" />
          </div>
        </div>
        <div>
          <label className="block text-[10px] font-medium text-slate-600 mb-0.5">Mode / Entity ID</label>
          <div className="flex gap-1">
            <select value={execMode} onChange={(e) => setExecMode(e.target.value as any)} className="w-1/2 px-1 py-1.5 border border-slate-300 rounded bg-white text-[11px]">
              <option value="dry_run_sandbox">Dry-Run</option>
              <option value="live_api">Live API</option>
            </select>
            <input value={entityId} onChange={(e) => setEntityId(e.target.value)} className="w-1/2 px-1.5 py-1.5 border border-slate-300 rounded bg-white font-mono text-[10px]" />
          </div>
        </div>
        <div className="flex items-end">
          <button type="submit" className="w-full px-3 py-1.5 bg-[#0F2942] text-white font-medium rounded hover:bg-slate-800">
            Propose Action
          </button>
        </div>
      </form>

      {/* Approval Queue & Execution Ledger */}
      <div className="space-y-2">
        <div className="font-semibold text-[#0F2942]">Activation Approval Queue & Audit Ledger ({proposals.length})</div>
        {proposals.length === 0 ? (
          <div className="text-slate-500 bg-slate-50 border border-slate-200 rounded p-4 text-center">
            No activation proposals yet. Optimize a budget in Scenario Lab and click "Propose L5 Activations", or create a proposal above.
          </div>
        ) : (
          <div className="divide-y divide-slate-200 border border-slate-200 rounded">
            {proposals.map((p) => {
              const isOpen = expandedId === p.id;
              return (
                <div key={p.id} className="p-3 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="space-y-0.5">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span className="font-semibold text-[#0F2942]">{p.title}</span>
                        <span className={`text-[10px] px-1.5 py-0.5 rounded border font-semibold uppercase ${STATUS_BADGE[p.status] || "bg-slate-100"}`}>
                          {p.status}
                        </span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-600">{p.execution_mode}</span>
                        {p.budget_delta_pct !== null && p.budget_delta_pct !== undefined && (
                          <span
                            className={`text-[10px] px-1.5 py-0.5 rounded border font-medium ${
                              p.guardrail_passed ? "bg-emerald-50 text-emerald-800 border-emerald-200" : "bg-rose-50 text-rose-800 border-rose-200"
                            }`}
                          >
                            Delta {p.budget_delta_pct > 0 ? "+" : ""}{p.budget_delta_pct}% ({p.guardrail_passed ? "Guardrail OK" : `> +/-${p.guardrail_max_pct}%`})
                          </span>
                        )}
                      </div>
                      <div className="text-[11px] text-slate-500">
                        {p.target_name} · <span className="font-mono">{p.compiled_request?.method} {p.compiled_request?.url}</span>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      {p.status === "proposed" && (
                        <>
                          {!p.guardrail_passed && (
                            <input
                              value={overrideReason[p.id] || ""}
                              onChange={(e) => setOverrideReason({ ...overrideReason, [p.id]: e.target.value })}
                              placeholder="Guardrail override reason..."
                              className="px-2 py-1 border border-rose-300 rounded text-[11px] w-44"
                            />
                          )}
                          <button
                            type="button"
                            onClick={async () => {
                              setErr(null);
                              try {
                                await api.approveActivation(p.id, overrideReason[p.id] || "");
                                setMsg(`Approved "${p.title}".`);
                                await loadAll();
                              } catch (ex: any) {
                                setErr(ex.message);
                              }
                            }}
                            className="inline-flex items-center gap-1 px-2.5 py-1 bg-emerald-700 text-white rounded text-[11px] font-medium hover:bg-emerald-800"
                          >
                            <CheckCircle2 className="w-3 h-3" /> Approve
                          </button>
                          <button
                            type="button"
                            onClick={async () => {
                              setErr(null);
                              await api.rejectActivation(p.id, "Rejected in review queue");
                              await loadAll();
                            }}
                            className="inline-flex items-center gap-1 px-2 py-1 border border-rose-200 text-rose-700 rounded text-[11px]"
                          >
                            <XCircle className="w-3 h-3" /> Reject
                          </button>
                        </>
                      )}
                      {p.status === "approved" && (
                        <button
                          type="button"
                          onClick={async () => {
                            setErr(null);
                            setMsg(null);
                            try {
                              const r = await api.executeActivation(p.id);
                              setMsg(r.execution_result?.message || `Executed "${p.title}" (${r.execution_mode}).`);
                              await loadAll();
                            } catch (ex: any) {
                              setErr(ex.message);
                            }
                          }}
                          className="inline-flex items-center gap-1 px-2.5 py-1 bg-[#1D4ED8] text-white rounded text-[11px] font-medium hover:bg-blue-800"
                        >
                          <Play className="w-3 h-3" /> Execute (L5)
                        </button>
                      )}
                      {p.status === "executed" && p.rollback_snapshot && Object.keys(p.rollback_snapshot).length > 0 && (
                        <button
                          type="button"
                          onClick={async () => {
                            setErr(null);
                            try {
                              await api.rollbackActivation(p.id);
                              setMsg(`Rolled back "${p.title}" to prior snapshot.`);
                              await loadAll();
                            } catch (ex: any) {
                              setErr(ex.message);
                            }
                          }}
                          className="inline-flex items-center gap-1 px-2.5 py-1 bg-slate-700 text-white rounded text-[11px] font-medium hover:bg-slate-800"
                        >
                          <RotateCcw className="w-3 h-3" /> Rollback
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() => setExpandedId(isOpen ? null : p.id)}
                        className="inline-flex items-center gap-0.5 text-[11px] text-[#1D4ED8] hover:underline"
                      >
                        {isOpen ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                        Inspect API Payload
                      </button>
                    </div>
                  </div>

                  {isOpen && (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-2 pt-1">
                      <div className="bg-slate-900 text-slate-100 rounded p-2.5 font-mono text-[10px] overflow-x-auto">
                        <div className="text-blue-300 font-semibold mb-1">Compiled Official API Request</div>
                        <pre>{JSON.stringify(p.compiled_request, null, 2)}</pre>
                      </div>
                      <div className="bg-slate-50 border border-slate-200 rounded p-2.5 font-mono text-[10px] overflow-x-auto text-slate-800">
                        <div className="text-[#0F2942] font-semibold mb-1">Rollback Snapshot / Execution Result</div>
                        <pre>{JSON.stringify({ rollback_snapshot: p.rollback_snapshot, execution_result: p.execution_result }, null, 2)}</pre>
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* 16-Platform Outbound API Directory */}
      <div className="pt-2 border-t border-slate-200 space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-semibold text-[#0F2942]">Connected Outbound Activation & Investment Targets ({catalog.length})</span>
          <div className="flex flex-wrap gap-1">
            {Object.entries(CAT_LABELS).map(([k, lbl]) => (
              <button
                key={k}
                type="button"
                onClick={() => setCatFilter(k)}
                className={`px-2 py-0.5 rounded border text-[11px] ${
                  catFilter === k ? "bg-[#0F2942] text-white border-[#0F2942]" : "bg-white text-slate-600 border-slate-200"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
          {filteredCatalog.map((t) => (
            <div key={t.target_id} className="border border-slate-200 rounded p-2.5 bg-slate-50/40 space-y-1">
              <div className="flex items-start justify-between gap-1">
                <div className="font-semibold text-[#0F2942] leading-tight">{t.name}</div>
                <span className={`text-[9px] px-1.5 py-0.5 rounded font-medium ${t.live_credentials_ready ? "bg-emerald-50 text-emerald-800" : "bg-slate-200 text-slate-600"}`}>
                  {t.live_credentials_ready ? "LIVE ENV" : "DRY-RUN"}
                </span>
              </div>
              <div className="text-[10px] text-slate-500">{t.api_version}</div>
              <div className="flex flex-wrap gap-1 pt-0.5">
                {(t.supported_actions || []).map((a: any) => (
                  <span key={a.action_type} className="text-[9px] px-1.5 py-0.5 rounded bg-white border border-slate-200 text-slate-700">
                    {a.action_type}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
