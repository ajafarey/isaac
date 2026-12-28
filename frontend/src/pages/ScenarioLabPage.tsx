import React, { useEffect, useState } from "react";
import { Lock, Play, Save, Send, Sparkles, Target, Unlock } from "lucide-react";
import { EChartBox } from "../charts/EChartBox";
import { ActivationHubPanel } from "../components/ActivationHubPanel";
import { api } from "../services/api";

interface ScenarioLabPageProps {
  projectId: string;
  activeDatasetId: string | null;
  transferAnalysisId?: string | null;
  onClearTransfer?: () => void;
}

export const ScenarioLabPage: React.FC<ScenarioLabPageProps> = ({
  projectId,
  activeDatasetId,
  transferAnalysisId,
  onClearTransfer,
}) => {
  const [spec, setSpec] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [savedList, setSavedList] = useState<any[]>([]);
  const [scenarioName, setScenarioName] = useState("Q4 Reallocation Scenario");
  const [targetGrowthPct, setTargetGrowthPct] = useState<number>(10);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState<string | null>(null);
  const [actRefresh, setActRefresh] = useState<number>(0);

  const loadTemplate = async (opts: { dataset_id?: string | null; analysis_id?: string | null }) => {
    setBusy(true);
    setError(null);
    try {
      const tmpl = await api.getScenarioTemplate(opts);
      setSpec(tmpl);
      const evalRes = await api.evaluateScenario({ ...tmpl, mode: "simulate" });
      setResult(evalRes);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    api.listScenarios(projectId).then(setSavedList);
  }, [projectId]);

  useEffect(() => {
    if (transferAnalysisId) {
      loadTemplate({ analysis_id: transferAnalysisId });
      onClearTransfer?.();
    } else if (!spec) {
      loadTemplate({ dataset_id: activeDatasetId });
    }
  }, [transferAnalysisId, activeDatasetId]);

  const runMode = async (mode: "simulate" | "optimize" | "goal_seek", customSpec?: any) => {
    const active = customSpec || spec;
    if (!active) return;
    setBusy(true);
    setError(null);
    try {
      const res = await api.evaluateScenario({ ...active, mode, target_growth_pct: targetGrowthPct });
      setResult(res);
      // Sync optimized/goal-seeked proposed spends back into sliders!
      if (mode !== "simulate" && res.channels) {
        const updatedChannels = active.channels.map((ch: any) => {
          const matched = res.channels.find((r: any) => r.name === ch.name);
          return matched ? { ...ch, proposed_spend: matched.proposed_spend } : ch;
        });
        setSpec({ ...active, total_budget: res.summary.proposed_total_spend, channels: updatedChannels });
      }
    } catch (err: any) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleSave = async () => {
    if (!spec || !result) return;
    await api.saveScenario({ project_id: projectId, dataset_id: activeDatasetId, name: scenarioName, spec, result });
    setSavedNotice(`Saved scenario "${scenarioName}".`);
    setTimeout(() => setSavedNotice(null), 2500);
    setSavedList(await api.listScenarios(projectId));
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
        <div>
          <h2 className="text-lg font-semibold text-[#0F2942]">Scenario Lab — Simulation & Optimization</h2>
          <p className="text-xs text-slate-600">
            Manipulate budgets, lock contractual floors, run constrained nonlinear optimization, goal-seek targets, and inspect Monte Carlo risk.
          </p>
        </div>
        <div className="flex items-center gap-1.5 text-xs">
          <button
            type="button"
            onClick={() => loadTemplate({})}
            className="px-2.5 py-1.5 rounded border border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
          >
            $10M Assumption Baseline
          </button>
          {activeDatasetId && (
            <button
              type="button"
              onClick={() => loadTemplate({ dataset_id: activeDatasetId })}
              className="px-2.5 py-1.5 rounded border border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
            >
              Load Historical Efficiency
            </button>
          )}
        </div>
      </div>

      {spec && (
        <>
          {/* Scenario Controls Bar */}
          <div className="bg-white border border-slate-200 rounded-md p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-[11px] font-semibold px-2 py-0.5 rounded bg-amber-50 text-amber-900 border border-amber-200">
                  Foundation: {spec.foundation}
                </span>
                <span className="text-xs text-slate-600">{spec.source_label}</span>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <div className="flex items-center gap-1.5">
                  <span className="text-slate-600 font-medium">Total Budget ($):</span>
                  <input
                    type="number"
                    value={Math.round(spec.total_budget)}
                    onChange={(e) => setSpec({ ...spec, total_budget: Number(e.target.value) })}
                    className="w-32 px-2 py-1 border border-slate-300 rounded tabular-nums font-semibold"
                  />
                </div>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => runMode("simulate")}
                  className="inline-flex items-center gap-1 px-3 py-1.5 bg-white border border-slate-300 text-slate-800 font-medium rounded hover:bg-slate-50"
                >
                  <Play className="w-3.5 h-3.5" /> Simulate What-If
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => runMode("optimize")}
                  className="inline-flex items-center gap-1 px-3 py-1.5 bg-[#1D4ED8] text-white font-medium rounded hover:bg-blue-800"
                >
                  <Sparkles className="w-3.5 h-3.5" /> Optimize Allocation
                </button>
                <div className="flex items-center gap-1 border-l border-slate-200 pl-2">
                  <input
                    type="number"
                    value={targetGrowthPct}
                    onChange={(e) => setTargetGrowthPct(Number(e.target.value))}
                    className="w-14 px-1.5 py-1 border border-slate-300 rounded tabular-nums"
                  />
                  <span className="text-slate-500">%</span>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => runMode("goal_seek")}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 bg-[#0F2942] text-white font-medium rounded hover:bg-slate-800"
                  >
                    <Target className="w-3.5 h-3.5" /> Goal Seek
                  </button>
                </div>
              </div>
            </div>

            {error && <div className="text-xs text-rose-800 bg-rose-50 border border-rose-200 p-2 rounded">{error}</div>}

            {/* Interactive Channel Sliders & Constraint Controls */}
            <div className="overflow-x-auto border border-slate-200 rounded">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-50 border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-2">Variable / Channel</th>
                    <th className="px-3 py-2">Current ($)</th>
                    <th className="px-3 py-2 w-56">Proposed Allocation ($)</th>
                    <th className="px-3 py-2">Min Floor ($)</th>
                    <th className="px-3 py-2">Max Cap ($)</th>
                    <th className="px-3 py-2 text-center">Lock</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {spec.channels.map((ch: any, idx: number) => (
                    <tr key={ch.name}>
                      <td className="px-3 py-2 font-semibold text-[#0F2942]">{ch.name}</td>
                      <td className="px-3 py-2 text-slate-600">${Math.round(ch.current_spend).toLocaleString()}</td>
                      <td className="px-3 py-2">
                        <div className="flex items-center gap-2">
                          <input
                            type="range"
                            min={Math.round(ch.min_spend)}
                            max={Math.round(ch.max_spend)}
                            step={Math.max(100, Math.round((ch.max_spend - ch.min_spend) / 100))}
                            disabled={ch.locked}
                            value={Math.round(ch.proposed_spend)}
                            onChange={(e) => {
                              const next = [...spec.channels];
                              next[idx] = { ...ch, proposed_spend: Number(e.target.value) };
                              const newTot = next.reduce((acc, c) => acc + Number(c.proposed_spend), 0);
                              setSpec({ ...spec, total_budget: newTot, channels: next });
                            }}
                            className="flex-1"
                          />
                          <input
                            type="number"
                            disabled={ch.locked}
                            value={Math.round(ch.proposed_spend)}
                            onChange={(e) => {
                              const next = [...spec.channels];
                              next[idx] = { ...ch, proposed_spend: Number(e.target.value) };
                              const newTot = next.reduce((acc, c) => acc + Number(c.proposed_spend), 0);
                              setSpec({ ...spec, total_budget: newTot, channels: next });
                            }}
                            className="w-24 px-1.5 py-1 border border-slate-300 rounded text-right"
                          />
                        </div>
                      </td>
                      <td className="px-3 py-2">
                        <input
                          type="number"
                          value={Math.round(ch.min_spend)}
                          onChange={(e) => {
                            const next = [...spec.channels];
                            next[idx] = { ...ch, min_spend: Number(e.target.value) };
                            setSpec({ ...spec, channels: next });
                          }}
                          className="w-24 px-1.5 py-1 border border-slate-300 rounded text-right"
                        />
                      </td>
                      <td className="px-3 py-2">
                        <input
                          type="number"
                          value={Math.round(ch.max_spend)}
                          onChange={(e) => {
                            const next = [...spec.channels];
                            next[idx] = { ...ch, max_spend: Number(e.target.value) };
                            setSpec({ ...spec, channels: next });
                          }}
                          className="w-24 px-1.5 py-1 border border-slate-300 rounded text-right"
                        />
                      </td>
                      <td className="px-3 py-2 text-center">
                        <button
                          type="button"
                          onClick={() => {
                            const next = [...spec.channels];
                            next[idx] = { ...ch, locked: !ch.locked };
                            setSpec({ ...spec, channels: next });
                          }}
                          className={`p-1 rounded border ${
                            ch.locked ? "bg-amber-50 border-amber-300 text-amber-800" : "bg-white border-slate-200 text-slate-400"
                          }`}
                        >
                          {ch.locked ? <Lock className="w-3.5 h-3.5" /> : <Unlock className="w-3.5 h-3.5" />}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Results Summary & Charts */}
          {result && (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
                <div className="bg-white border border-slate-200 rounded-md p-3">
                  <div className="text-[11px] text-slate-500">Proposed Spend</div>
                  <div className="text-base font-semibold text-[#0F2942] tabular-nums">
                    ${Math.round(result.summary.proposed_total_spend).toLocaleString()}
                  </div>
                  <div className="text-[11px] text-slate-500 tabular-nums">
                    vs ${Math.round(result.summary.current_total_spend).toLocaleString()}
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded-md p-3">
                  <div className="text-[11px] text-slate-500">Projected Outcome</div>
                  <div className="text-base font-semibold text-[#1D4ED8] tabular-nums">
                    ${Math.round(result.summary.proposed_total_outcome).toLocaleString()}
                  </div>
                  <div className={`text-[11px] font-medium tabular-nums ${result.summary.outcome_delta_pct >= 0 ? "text-emerald-700" : "text-rose-700"}`}>
                    {result.summary.outcome_delta_pct >= 0 ? "+" : ""}
                    {result.summary.outcome_delta_pct}% ({result.summary.outcome_delta >= 0 ? "+" : ""}${Math.round(result.summary.outcome_delta).toLocaleString()})
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded-md p-3">
                  <div className="text-[11px] text-slate-500">Blended ROAS</div>
                  <div className="text-base font-semibold text-[#0F2942] tabular-nums">
                    {result.summary.proposed_blended_roas}x
                  </div>
                  <div className="text-[11px] text-slate-500 tabular-nums">
                    Baseline: {result.summary.current_blended_roas}x
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded-md p-3">
                  <div className="text-[11px] text-slate-500">Monte Carlo Range (P10–P90)</div>
                  <div className="text-xs font-semibold text-[#0F2942] tabular-nums mt-1">
                    ${Math.round(result.summary.mc_p10).toLocaleString()} – ${Math.round(result.summary.mc_p90).toLocaleString()}
                  </div>
                  <div className="text-[11px] text-emerald-700 tabular-nums">
                    P(Beat Current): {result.summary.prob_beat_baseline_pct}%
                  </div>
                </div>
                <div className="bg-white border border-slate-200 rounded-md p-3 flex flex-col justify-between">
                  <input
                    value={scenarioName}
                    onChange={(e) => setScenarioName(e.target.value)}
                    className="w-full px-2 py-1 text-xs border border-slate-300 rounded mb-1.5"
                  />
                  <div className="flex flex-col gap-1">
                    <button
                      type="button"
                      onClick={handleSave}
                      className="inline-flex items-center justify-center gap-1 px-2.5 py-1 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800"
                    >
                      <Save className="w-3 h-3" /> Save Scenario
                    </button>
                    <button
                      type="button"
                      onClick={async () => {
                        setError(null);
                        try {
                          const created = await api.proposeActivationsFromScenario({
                            project_id: projectId,
                            scenario_name: scenarioName,
                            scenario_result: result,
                            execution_mode: "dry_run_sandbox",
                            include_bigquery_mart: true,
                            include_approval_webhook: true,
                          });
                          setSavedNotice(`Queued ${created.length} L5 activation proposal(s) for Director review below.`);
                          setActRefresh((n) => n + 1);
                        } catch (ex: any) {
                          setError(ex.message);
                        }
                      }}
                      className="inline-flex items-center justify-center gap-1 px-2.5 py-1 text-xs font-medium bg-[#1D4ED8] text-white rounded hover:bg-blue-800"
                    >
                      <Send className="w-3 h-3" /> Propose L5 Activations
                    </button>
                  </div>
                </div>
              </div>

              {savedNotice && <div className="text-xs text-emerald-800 bg-emerald-50 border border-emerald-200 px-3 py-1.5 rounded">{savedNotice}</div>}

              {result.goal_feasible === false && (
                <div className="bg-rose-50 border border-rose-200 rounded px-3 py-2 text-xs text-rose-900 font-medium">
                  Goal Seek Target Infeasible within current variable bounds/locks — displaying closest maximum achievable outcome.
                </div>
              )}

              {result.warnings?.length > 0 && (
                <div className="space-y-1">
                  {result.warnings.map((w: string, i: number) => (
                    <div key={i} className="bg-amber-50 border border-amber-200 rounded px-3 py-1.5 text-xs text-amber-900">
                      {w}
                    </div>
                  ))}
                </div>
              )}

              {result.fixed_variables && Object.keys(result.fixed_variables).length > 0 && (
                <div className="bg-slate-50 border border-slate-200 rounded px-3 py-2 text-xs text-slate-700">
                  <strong>Fixed Explanatory Variables (Held Constant):</strong>{" "}
                  {Object.entries(result.fixed_variables)
                    .map(([k, v]) => `${k}=${v}`)
                    .join(" · ")}
                </div>
              )}

              {result.assumptions?.length > 0 && (
                <div className="bg-amber-50/60 border border-amber-200 rounded px-3 py-2 text-xs text-amber-950 space-y-1">
                  <div className="font-semibold">Disclosed Scenario Assumptions ({result.classification || "Simulated"})</div>
                  {result.assumptions.map((a: any, i: number) => (
                    <div key={i}>
                      <strong>{a.name}:</strong> {a.rationale} ({a.source})
                    </div>
                  ))}
                </div>
              )}

              {result.binding_constraints?.length > 0 && (
                <div className="bg-slate-100 border border-slate-200 rounded px-3 py-2 text-xs text-slate-700">
                  <strong>Binding Constraints:</strong> {result.binding_constraints.join(" · ")}
                </div>
              )}

              <div className="grid grid-cols-1 xl:grid-cols-3 gap-4">
                {result.charts.map((c: any) => (
                  <EChartBox key={c.chart_id} title={c.title} subtitle={c.subtitle} option={c.echarts_option} height={270} />
                ))}
              </div>
            </>
          )}

          {/* Saved Scenario Comparison Table */}
          {savedList.length > 0 && (
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <h3 className="text-sm font-semibold text-[#0F2942] mb-2">Saved Scenario Comparison ({savedList.length})</h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left tabular-nums">
                  <thead className="bg-slate-50 border-b border-slate-200">
                    <tr>
                      <th className="px-3 py-2">Scenario</th>
                      <th className="px-3 py-2">Foundation</th>
                      <th className="px-3 py-2">Proposed Spend</th>
                      <th className="px-3 py-2">Projected Outcome</th>
                      <th className="px-3 py-2">Delta %</th>
                      <th className="px-3 py-2">Blended ROAS</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {savedList.map((s) => (
                      <tr key={s.id}>
                        <td className="px-3 py-1.5 font-medium text-slate-800">{s.name}</td>
                        <td className="px-3 py-1.5">{s.foundation}</td>
                        <td className="px-3 py-1.5">${Math.round(s.result?.summary?.proposed_total_spend || 0).toLocaleString()}</td>
                        <td className="px-3 py-1.5">${Math.round(s.result?.summary?.proposed_total_outcome || 0).toLocaleString()}</td>
                        <td className="px-3 py-1.5">{s.result?.summary?.outcome_delta_pct}%</td>
                        <td className="px-3 py-1.5">{s.result?.summary?.proposed_blended_roas}x</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
          {/* Priority 6: L5 Digital Activation & Investment Execution Hub */}
          <ActivationHubPanel projectId={projectId} refreshTrigger={actRefresh} />
        </>
      )}
    </div>
  );
};
