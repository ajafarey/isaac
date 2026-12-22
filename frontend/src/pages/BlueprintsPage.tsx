import React, { useEffect, useState } from "react";
import { Layers, Play } from "lucide-react";
import { AnalysisResultView } from "../components/AnalysisResultView";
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
            <button
              type="button"
              disabled={!activeDatasetId || runningId !== null}
              onClick={() => handleRun(bp.id)}
              className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800 disabled:opacity-50"
            >
              <Play className="w-3 h-3" /> {runningId === bp.id ? "Running Blueprint..." : "Run Blueprint"}
            </button>
          </div>
        ))}
      </div>

      {result && (
        <div className="pt-2">
          <AnalysisResultView result={result} onTransferToScenario={onTransferToScenario} onSaved={onRefresh} />
        </div>
      )}
    </div>
  );
};
