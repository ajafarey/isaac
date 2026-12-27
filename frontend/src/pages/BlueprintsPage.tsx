import React, { useEffect, useState } from "react";
import { Layers, Play } from "lucide-react";
import { AnalysisResultView } from "../components/AnalysisResultView";
import { CanvasEdge, CanvasNode, VisualNodeCanvas } from "../components/VisualNodeCanvas";
import { api } from "../services/api";

interface BlueprintsPageProps {
  projectId: string;
  datasets: any[];
  activeDatasetId: string | null;
  onSelectDataset: (id: string) => void;
  onTransferToScenario: (analysisId: string) => void;
  onRefresh: () => Promise<void>;
}

export const BlueprintsPage: React.FC<BlueprintsPageProps> = ({
  projectId,
  datasets,
  activeDatasetId,
  onSelectDataset,
  onTransferToScenario,
  onRefresh,
}) => {
  const [blueprints, setBlueprints] = useState<any[]>([]);
  const [runningId, setRunningId] = useState<string | null>(null);
  const [editingBp, setEditingBp] = useState<any>(null);
  const [editCompPeriod, setEditCompPeriod] = useState<string>("");
  const [editRemapJson, setEditRemapJson] = useState<string>("{}");
  const [runsBpId, setRunsBpId] = useState<string | null>(null);
  const [bpRuns, setBpRuns] = useState<any[]>([]);
  const [runComparison, setRunComparison] = useState<any>(null);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listBlueprints(projectId).then(setBlueprints);
  }, [projectId]);

  const handleRun = async (bpId: string) => {
    if (!activeDatasetId) return;
    setRunningId(bpId);
    setError(null);
    try {
      const res = await api.runBlueprint(bpId, activeDatasetId);
      setResult(res);
      await onRefresh();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setRunningId(null);
    }
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
        <div>
          <h2 className="text-lg font-semibold text-[#0F2942]">Blueprints Library</h2>
          <p className="text-xs text-slate-600">
            Repeatable analytical workflows—execute pre-built playbooks or save any completed investigation as a reusable blueprint.
          </p>
        </div>
        <select
          value={activeDatasetId || ""}
          onChange={(e) => onSelectDataset(e.target.value)}
          className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
        >
          {datasets.map((d) => (
            <option key={d.id} value={d.id}>
              Target: {d.name}
            </option>
          ))}
        </select>
      </div>

      {error && <div className="text-xs text-rose-800 bg-rose-50 border border-rose-200 p-2.5 rounded">{error}</div>}

      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
        {blueprints.map((bp) => (
          <div key={bp.id} className="bg-white border border-slate-200 rounded-md p-3.5 flex flex-col justify-between gap-2.5">
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded bg-blue-50 text-blue-800">
                  {bp.category}
                </span>
                <span className="text-[10px] text-slate-400">
                  {bp.is_system ? "System" : `Custom v${bp.version}`}
                </span>
              </div>
              <div className="text-xs font-semibold text-[#0F2942] mt-1.5 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-[#1D4ED8] shrink-0" /> {bp.name}
              </div>
              <p className="text-[11px] text-slate-600 mt-1 leading-relaxed">{bp.description}</p>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={!activeDatasetId || runningId !== null}
                onClick={() => handleRun(bp.id)}
                className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800 disabled:opacity-50"
              >
                <Play className="w-3 h-3" /> {runningId === bp.id ? "Running..." : `Run (${bp.spec?.steps?.length || 1} step)`}
              </button>
              <button
                type="button"
                onClick={() => {
                  setEditingBp(bp);
                  setEditCompPeriod(bp.spec?.default_params?.comparison_period || "");
                  setEditRemapJson(JSON.stringify(bp.spec?.field_remapping || {}, null, 2));
                }}
                className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white text-slate-700 hover:bg-slate-50"
              >
                Edit
              </button>
              <button
                type="button"
                onClick={async () => {
                  setRunsBpId(bp.id);
                  setRunComparison(null);
                  setBpRuns(await api.listBlueprintRuns(bp.id));
                }}
                className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white text-slate-700 hover:bg-slate-50"
              >
                Runs
              </button>
            </div>
          </div>
        ))}
      </div>

      {/* Edit / Remap Blueprint Panel (P1 #17 + P5 Visual Node Canvas) */}
      {editingBp && (
        <div className="bg-white border border-blue-200 rounded-md p-4 space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#0F2942]">Edit Blueprint: {editingBp.name} (v{editingBp.version})</h3>
            <button type="button" onClick={() => setEditingBp(null)} className="text-slate-500 hover:underline">Close</button>
          </div>
          {(() => {
            const rawSteps: any[] = editingBp.spec?.steps?.length
              ? editingBp.spec.steps
              : [{ method_id: editingBp.spec?.method_id || "descriptive_summary", purpose: editingBp.description }];
            const nodes: CanvasNode[] = [
              {
                id: "bp_in",
                label: "Input Dataset",
                subtitle: "Active project dataset",
                kind: "source",
                x: 16,
                y: 64,
                meta: { blueprint: editingBp.name, version: `v${editingBp.version}` },
              },
            ];
            const edges: CanvasEdge[] = [];
            let prev = "bp_in";
            rawSteps.forEach((st: any, i: number) => {
              const nid = `bp_step_${i}`;
              nodes.push({
                id: nid,
                label: `Step ${i + 1}: ${st.method_id || st.method || "analysis"}`,
                subtitle: st.purpose || "Registered analytical step",
                kind: "analysis",
                x: 230 + i * 210,
                y: 64,
                meta: { method_id: st.method_id || st.method || "analysis" },
              });
              edges.push({ from: prev, to: nid, label: i === 0 ? "Input" : "Feeds" });
              prev = nid;
            });
            nodes.push({
              id: "bp_out",
              label: "Verified Deliverable",
              subtitle: "XLSX / PPTX / PDF / Newton JSON",
              kind: "output",
              x: 230 + rawSteps.length * 210,
              y: 64,
              meta: { outputs: "5-layer AnalysisResult" },
            });
            edges.push({ from: prev, to: "bp_out", label: "Report" });
            return <VisualNodeCanvas title="Blueprint Workflow DAG Canvas" nodes={nodes} edges={edges} height={210} />;
          })()}
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Comparison Period Override (e.g. 2024-11)</label>
              <input value={editCompPeriod} onChange={(e) => setEditCompPeriod(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded" />
            </div>
            <div className="md:col-span-2">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Field Remapping JSON (old_col -&gt; new_col)</label>
              <input value={editRemapJson} onChange={(e) => setEditRemapJson(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded font-mono" />
            </div>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={async () => {
                setError(null);
                try {
                  const remap = JSON.parse(editRemapJson || "{}");
                  const newParams = { ...(editingBp.spec?.default_params || {}) };
                  if (editCompPeriod.trim()) newParams.comparison_period = editCompPeriod.trim();
                  else delete newParams.comparison_period;
                  await api.updateBlueprint(editingBp.id, { default_params: newParams, field_remapping: remap });
                  setBlueprints(await api.listBlueprints(projectId));
                  setEditingBp(null);
                } catch (e: any) {
                  setError(e.message);
                }
              }}
              className="px-3 py-1.5 bg-[#1D4ED8] text-white font-medium rounded hover:bg-blue-800"
            >
              Save New Version
            </button>
          </div>
        </div>
      )}

      {/* Blueprint Run History & Side-by-Side Comparison (P1 #17) */}
      {runsBpId && (
        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#0F2942]">Execution History & Output Comparison ({bpRuns.length} runs)</h3>
            <div className="flex items-center gap-2">
              {bpRuns.length >= 2 && (
                <button
                  type="button"
                  onClick={async () => {
                    const comp = await api.compareBlueprintRuns(runsBpId, bpRuns[1].id, bpRuns[0].id);
                    setRunComparison(comp);
                  }}
                  className="px-2.5 py-1 bg-[#1D4ED8] text-white rounded font-medium"
                >
                  Compare Latest 2 Runs
                </button>
              )}
              <button type="button" onClick={() => setRunsBpId(null)} className="text-slate-500 hover:underline">Close</button>
            </div>
          </div>
          {runComparison && (
            <div className="overflow-x-auto border border-slate-200 rounded">
              <table className="w-full text-xs text-left tabular-nums">
                <thead className="bg-slate-50 border-b border-slate-200">
                  <tr>
                    <th className="px-3 py-1.5">Metric</th>
                    <th className="px-3 py-1.5">Prior Run</th>
                    <th className="px-3 py-1.5">Latest Run</th>
                    <th className="px-3 py-1.5">Delta %</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {runComparison.metric_comparisons.map((mc: any) => (
                    <tr key={mc.metric_id}>
                      <td className="px-3 py-1.5 font-medium">{mc.label}</td>
                      <td className="px-3 py-1.5">{mc.run_a_formatted}</td>
                      <td className="px-3 py-1.5">{mc.run_b_formatted}</td>
                      <td className="px-3 py-1.5">{mc.delta_pct !== null ? `${mc.delta_pct > 0 ? "+" : ""}${mc.delta_pct}%` : "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {result && (
        <div className="pt-2">
          <AnalysisResultView result={result} onTransferToScenario={onTransferToScenario} onSaved={onRefresh} />
        </div>
      )}
    </div>
  );
};
