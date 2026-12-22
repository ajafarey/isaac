import React, { useState } from "react";
import { Database, FolderPlus, Play, Save, Sparkles, ArrowRight } from "lucide-react";
import { api } from "../services/api";

interface HomePageProps {
  projects: any[];
  activeProject: any;
  datasets: any[];
  recentAnalyses: any[];
  onSelectProject: (p: any) => void;
  onRefresh: () => Promise<void>;
  onNavigate: (tab: string, payload?: any) => void;
  onSelectDataset: (id: string) => void;
}

export const HomePage: React.FC<HomePageProps> = ({
  projects,
  activeProject,
  datasets,
  recentAnalyses,
  onSelectProject,
  onRefresh,
  onNavigate,
  onSelectDataset,
}) => {
  const [newProjName, setNewProjName] = useState("");
  const [creating, setCreating] = useState(false);
  const [loadingSample, setLoadingSample] = useState<string | null>(null);
  const [ctx, setCtx] = useState<any>(activeProject?.business_context || {});
  const [ctxSaved, setCtxSaved] = useState(false);

  React.useEffect(() => {
    setCtx(activeProject?.business_context || {});
  }, [activeProject?.id]);

  const handleCreateProject = async () => {
    if (!newProjName.trim()) return;
    setCreating(true);
    try {
      const created = await api.createProject({ name: newProjName.trim(), description: "Isaac analytics workspace" });
      setNewProjName("");
      await onRefresh();
      onSelectProject(created);
    } finally {
      setCreating(false);
    }
  };

  const handleLoadSample = async (sampleId: string) => {
    if (!activeProject) return;
    setLoadingSample(sampleId);
    try {
      const ds = await api.loadSample(activeProject.id, sampleId);
      await onRefresh();
      onSelectDataset(ds.id);
      onNavigate("explore");
    } finally {
      setLoadingSample(null);
    }
  };

  const handleSaveContext = async () => {
    if (!activeProject) return;
    await api.updateBusinessContext(activeProject.id, ctx);
    setCtxSaved(true);
    setTimeout(() => setCtxSaved(false), 2500);
    await onRefresh();
  };

  return (
    <div className="space-y-5">
      {/* Header Row */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3">
        <div>
          <h2 className="text-lg font-semibold text-[#0F2942]">Workspace Overview</h2>
          <p className="text-xs text-slate-600 mt-0.5">
            Project: <span className="font-semibold text-slate-800">{activeProject?.name}</span> · {datasets.length} dataset(s) · {recentAnalyses.length} recorded investigation(s)
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            value={newProjName}
            onChange={(e) => setNewProjName(e.target.value)}
            placeholder="New project name..."
            className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white w-48"
          />
          <button
            type="button"
            onClick={handleCreateProject}
            disabled={creating || !newProjName.trim()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800 disabled:opacity-50"
          >
            <FolderPlus className="w-3.5 h-3.5" /> New Project
          </button>
        </div>
      </div>

      {/* Quick Start Benchmark Datasets */}
      <div className="bg-white border border-slate-200 rounded-md p-4">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h3 className="text-sm font-semibold text-[#0F2942]">Quick-Start Benchmark Datasets</h3>
            <p className="text-xs text-slate-500">
              Load synthetic marketing datasets with known ground-truth patterns or upload your own data in the Data tab.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("data")}
            className="inline-flex items-center gap-1 text-xs font-medium text-[#1D4ED8] hover:underline"
          >
            Upload Custom File <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {[
            {
              id: "daily_campaign_50k",
              title: "Daily Campaign Performance (52k Rows)",
              desc: "Multi-channel, 25 DMAs, creative assets, planted November ROAS decline, creative fatigue & data quality defects.",
            },
            {
              id: "weekly_media_sales_3yr",
              title: "3-Year Weekly Media & Sales (MMM Ready)",
              desc: "156 weeks across 5 media channels with known Adstock carryover, Paid Social diminishing returns & seasonality.",
            },
            {
              id: "dma_market_reference",
              title: "DMA Market Demographics Reference",
              desc: "25 DMA population & household income reference table for testing Audited Data Joins & market penetration.",
            },
          ].map((s) => (
            <div key={s.id} className="border border-slate-200 rounded p-3 bg-slate-50/70 flex flex-col justify-between gap-2.5">
              <div>
                <div className="text-xs font-semibold text-[#0F2942]">{s.title}</div>
                <p className="text-[11px] text-slate-600 mt-1 leading-relaxed">{s.desc}</p>
              </div>
              <button
                type="button"
                disabled={loadingSample !== null}
                onClick={() => handleLoadSample(s.id)}
                className="inline-flex items-center justify-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#1D4ED8] text-white rounded hover:bg-blue-800 disabled:opacity-50"
              >
                <Play className="w-3 h-3" /> {loadingSample === s.id ? "Ingesting & Profiling..." : "Load & Explore"}
              </button>
            </div>
          ))}
        </div>
      </div>

      {/* Two-Column: Business Context (§6) + Recent Investigations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#0F2942]">Business Context</h3>
            <button
              type="button"
              onClick={handleSaveContext}
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800"
            >
              <Save className="w-3 h-3" /> {ctxSaved ? "Saved" : "Save Context"}
            </button>
          </div>
          <div className="grid grid-cols-2 gap-2.5 text-xs">
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Client</label>
              <input
                value={ctx.client_name || ""}
                onChange={(e) => setCtx({ ...ctx, client_name: e.target.value })}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Industry</label>
              <input
                value={ctx.industry || ""}
                onChange={(e) => setCtx({ ...ctx, industry: e.target.value })}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Brand / Product</label>
              <input
                value={ctx.brand || ""}
                onChange={(e) => setCtx({ ...ctx, brand: e.target.value })}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Decision Horizon</label>
              <input
                value={ctx.decision_horizon || ""}
                onChange={(e) => setCtx({ ...ctx, decision_horizon: e.target.value })}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Total Budget ($)</label>
              <input
                type="number"
                value={ctx.total_budget || ""}
                onChange={(e) => setCtx({ ...ctx, total_budget: Number(e.target.value) || null })}
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded tabular-nums"
              />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Financial Constraints</label>
              <input
                value={ctx.financial_constraints || ""}
                onChange={(e) => setCtx({ ...ctx, financial_constraints: e.target.value })}
                placeholder="e.g., Min ROAS 3.0x, TV upfront floor"
                className="w-full px-2.5 py-1.5 border border-slate-300 rounded"
              />
            </div>
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-600 mb-1">Supporting Notes / Brief Context</label>
            <textarea
              rows={2}
              value={ctx.supporting_notes || ""}
              onChange={(e) => setCtx({ ...ctx, supporting_notes: e.target.value })}
              placeholder="Known product launches, promotions, competitive shocks..."
              className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded"
            />
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-4">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-sm font-semibold text-[#0F2942]">Active Datasets & Recent Investigations</h3>
            <button type="button" onClick={() => onNavigate("history")} className="text-xs text-[#1D4ED8] hover:underline">
              Full History
            </button>
          </div>
          {datasets.length === 0 ? (
            <div className="text-xs text-slate-500 py-6 text-center border border-dashed border-slate-300 rounded">
              No datasets loaded yet. Load a benchmark above or upload a CSV/XLSX/Parquet file.
            </div>
          ) : (
            <div className="space-y-2 mb-4">
              {datasets.slice(0, 4).map((d) => (
                <div
                  key={d.id}
                  onClick={() => {
                    onSelectDataset(d.id);
                    onNavigate("explore");
                  }}
                  className="cursor-pointer flex items-center justify-between p-2.5 rounded border border-slate-200 hover:border-blue-400 hover:bg-blue-50/30"
                >
                  <div className="flex items-center gap-2 min-w-0">
                    <Database className="w-4 h-4 text-[#1D4ED8] shrink-0" />
                    <div className="truncate">
                      <div className="text-xs font-semibold text-slate-800 truncate">{d.name}</div>
                      <div className="text-[11px] text-slate-500 tabular-nums">
                        {d.row_count.toLocaleString()} rows · {d.column_count} cols · {d.warning_count} warnings
                      </div>
                    </div>
                  </div>
                  <span className="text-[11px] font-medium text-blue-700 shrink-0">Explore →</span>
                </div>
              ))}
            </div>
          )}

          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1.5">Recent Runs</div>
          <div className="space-y-1.5 max-h-40 overflow-y-auto">
            {recentAnalyses.slice(0, 6).map((a) => (
              <div
                key={a.id}
                onClick={() => onNavigate("history", { analysisId: a.id })}
                className="cursor-pointer flex items-center justify-between text-xs py-1.5 px-2 rounded hover:bg-slate-50 border border-transparent hover:border-slate-200"
              >
                <span className="truncate text-slate-800 font-medium">{a.title}</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 shrink-0 ml-2">
                  {a.classification}
                </span>
              </div>
            ))}
            {recentAnalyses.length === 0 && (
              <div className="text-xs text-slate-400 flex items-center gap-1.5 py-2">
                <Sparkles className="w-3.5 h-3.5" /> Run Explore, Ask Isaac, or Analysis Studio to populate history.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Project Switcher Footer */}
      {projects.length > 1 && (
        <div className="bg-white border border-slate-200 rounded-md p-3 flex items-center gap-2 flex-wrap text-xs">
          <span className="font-semibold text-slate-600">Switch Project:</span>
          {projects.map((p) => (
            <button
              key={p.id}
              type="button"
              onClick={() => onSelectProject(p)}
              className={`px-2.5 py-1 rounded border ${
                p.id === activeProject?.id ? "bg-[#0F2942] text-white border-[#0F2942]" : "bg-white text-slate-700 border-slate-300 hover:bg-slate-50"
              }`}
            >
              {p.name}
            </button>
          ))}
        </div>
      )}
    </div>
  );
};
