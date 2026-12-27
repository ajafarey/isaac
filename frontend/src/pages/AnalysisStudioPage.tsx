import React, { useEffect, useState } from "react";
import { Play, Sliders } from "lucide-react";
import { AnalysisResultView } from "../components/AnalysisResultView";
import { api } from "../services/api";

interface AnalysisStudioPageProps {
  datasets: any[];
  activeDatasetId: string | null;
  registries: any;
  presetMethod?: { methodId: string; params?: any } | null;
  onClearPreset?: () => void;
  onSelectDataset: (id: string) => void;
  onTransferToScenario: (analysisId: string) => void;
  onRefresh: () => Promise<void>;
}

export const AnalysisStudioPage: React.FC<AnalysisStudioPageProps> = ({
  datasets,
  activeDatasetId,
  registries,
  presetMethod,
  onClearPreset,
  onSelectDataset,
  onTransferToScenario,
  onRefresh,
}) => {
  const [dsDetail, setDsDetail] = useState<any>(null);
  const [categoryFilter, setCategoryFilter] = useState<string>("All");
  const [methodId, setMethodId] = useState<string>("kpi_driver_decomposition");
  const [targetCol, setTargetCol] = useState<string>("");
  const [targetKpi, setTargetKpi] = useState<string>("roas");
  const [compPeriod, setCompPeriod] = useState<string>("auto_latest_or_worst");
  const [dimCol, setDimCol] = useState<string>("");
  const [maxComplexity, setMaxComplexity] = useState<number>(5);
  const [maxLag, setMaxLag] = useState<number>(1);
  const [allowInteractions, setAllowInteractions] = useState<boolean>(true);
  const [horizon, setHorizon] = useState<number>(12);
  const [nClusters, setNClusters] = useState<number>(4);
  const [clusterAlgo, setClusterAlgo] = useState<string>("kmeans");
  const [treatmentCol, setTreatmentCol] = useState<string>("");
  const [targetMdePct, setTargetMdePct] = useState<number>(10);
  const [powerTarget, setPowerTarget] = useState<number>(0.8);
  const [clvHorizonDays, setClvHorizonDays] = useState<number>(180);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const methodsMap = registries?.methodologies || {};
  const methodsList = Object.entries(methodsMap).map(([id, spec]: [string, any]) => ({ id, ...spec }));
  const filteredMethods = categoryFilter === "All" ? methodsList : methodsList.filter((m) => m.category === categoryFilter);
  const activeSpec = methodsMap[methodId];

  useEffect(() => {
    if (!activeDatasetId) return;
    api.getDataset(activeDatasetId).then((d) => {
      setDsDetail(d);
      const nums = d.profile?.numeric_columns || [];
      const cats = d.profile?.categorical_columns || [];
      if (nums.length) setTargetCol(nums.includes("revenue") ? "revenue" : nums[nums.length - 1]);
      if (cats.length) setDimCol(cats[0]);
    });
  }, [activeDatasetId]);

  const execute = async (mId: string, overrideParams?: any) => {
    if (!activeDatasetId) return;
    setRunning(true);
    setError(null);
    try {
      const baseParams: Record<string, any> = {};
      if (targetCol) baseParams.target_column = targetCol;
      if (dimCol) baseParams.dimension_column = dimCol;
      if (mId === "kpi_driver_decomposition") {
        baseParams.target_kpi = targetKpi;
        baseParams.comparison_period = compPeriod;
      }
      if (mId === "equation_discovery") {
        baseParams.max_complexity = maxComplexity;
        baseParams.max_lag = maxLag;
        baseParams.allow_interactions = allowInteractions;
      }
      if (mId === "time_series_forecast") {
        baseParams.horizon = horizon;
      }
      if (mId === "audience_clustering") {
        baseParams.n_clusters = nClusters;
        baseParams.algorithm = clusterAlgo;
      }
      if (mId === "causal_dml_hte" || mId === "ab_test_evaluation" || mId === "did_causal_evaluation") {
        if (treatmentCol) baseParams.treatment_column = treatmentCol;
      }
      if (mId === "experiment_power_planner") {
        baseParams.target_mde_pct = targetMdePct;
        baseParams.power = powerTarget;
      }
      if (mId === "survival_bgnbd_clv") {
        baseParams.horizon_days = clvHorizonDays;
      }
      const res = await api.runAnalysis(activeDatasetId, mId, { ...baseParams, ...(overrideParams || {}) });
      setResult(res);
      await onRefresh();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  useEffect(() => {
    if (presetMethod && activeDatasetId) {
      setMethodId(presetMethod.methodId);
      execute(presetMethod.methodId, presetMethod.params);
      onClearPreset?.();
    }
  }, [presetMethod, activeDatasetId]);

  if (!activeDatasetId) {
    return (
      <div className="bg-white border border-slate-200 rounded-md p-8 text-center text-xs text-slate-600">
        Load or upload a dataset to run analyses in Analysis Studio.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
        <div>
          <h2 className="text-lg font-semibold text-[#0F2942]">Analysis Studio (Mode 3 · Run)</h2>
          <p className="text-xs text-slate-600">
            Point-and-click access to all registered methodologies: KPI Diagnostics, Equation Discovery, Regression, Forecasting, ML, Segmentation, and Marketing Science.
          </p>
        </div>
        <select
          value={activeDatasetId}
          onChange={(e) => onSelectDataset(e.target.value)}
          className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
        >
          {datasets.map((d) => (
            <option key={d.id} value={d.id}>
              {d.name}
            </option>
          ))}
        </select>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
        {/* Left Control Rail */}
        <div className="lg:col-span-4 bg-white border border-slate-200 rounded-md p-4 space-y-3.5 text-xs">
          <div>
            <label className="block text-[11px] font-semibold uppercase text-slate-500 mb-1.5">Category</label>
            <div className="flex flex-wrap gap-1">
              {["All", "Descriptive", "Diagnostic", "Predictive", "Prescriptive", "Evaluative"].map((cat) => (
                <button
                  key={cat}
                  type="button"
                  onClick={() => setCategoryFilter(cat)}
                  className={`px-2 py-1 rounded text-[11px] border ${
                    categoryFilter === cat
                      ? "bg-[#0F2942] text-white border-[#0F2942]"
                      : "bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  {cat}
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="block text-[11px] font-semibold uppercase text-slate-500 mb-1">Registered Methodology</label>
            <select
              value={methodId}
              onChange={(e) => setMethodId(e.target.value)}
              className="w-full px-2.5 py-1.5 border border-slate-300 rounded bg-white text-xs"
            >
              {filteredMethods.map((m) => (
                <option key={m.id} value={m.id}>
                  [{m.category}] {m.name}
                </option>
              ))}
            </select>
            {activeSpec && <p className="text-[11px] text-slate-500 mt-1">{activeSpec.interpretation}</p>}
          </div>

          {/* Method-Specific Controls */}
          <div className="pt-2 border-t border-slate-100 space-y-2.5">
            <div className="text-[11px] font-semibold uppercase text-slate-500 inline-flex items-center gap-1">
              <Sliders className="w-3.5 h-3.5" /> Configuration
            </div>

            {methodId === "kpi_driver_decomposition" ? (
              <>
                <div>
                  <label className="block text-[11px] text-slate-600 mb-1">Target KPI</label>
                  <select value={targetKpi} onChange={(e) => setTargetKpi(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                    {["roas", "revenue", "cpa", "cpc", "cpm", "ctr", "cvr", "aov", "cac", "mer"].map((k) => (
                      <option key={k} value={k}>{k.toUpperCase()}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] text-slate-600 mb-1">Comparison Period (e.g. 2025-11 or auto)</label>
                  <input value={compPeriod} onChange={(e) => setCompPeriod(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded" />
                </div>
              </>
            ) : (
              <div>
                <label className="block text-[11px] text-slate-600 mb-1">Target Numeric Column</label>
                <select value={targetCol} onChange={(e) => setTargetCol(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                  {(dsDetail?.profile?.numeric_columns || []).map((c: string) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
            )}

            {(dsDetail?.profile?.categorical_columns || []).length > 0 && (
              <div>
                <label className="block text-[11px] text-slate-600 mb-1">Grouping / Dimension Column</label>
                <select value={dimCol} onChange={(e) => setDimCol(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                  {(dsDetail?.profile?.categorical_columns || []).map((c: string) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
            )}

            {methodId === "equation_discovery" && (
              <div className="space-y-2 bg-slate-50 p-2.5 rounded border border-slate-200">
                <div className="text-[11px] font-semibold text-[#0F2942]">Equation Discovery Controls</div>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="block text-[10px] text-slate-600">Max Complexity ({maxComplexity})</label>
                    <input type="range" min={1} max={8} value={maxComplexity} onChange={(e) => setMaxComplexity(Number(e.target.value))} className="w-full" />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-600">Max Lag ({maxLag})</label>
                    <input type="range" min={0} max={4} value={maxLag} onChange={(e) => setMaxLag(Number(e.target.value))} className="w-full" />
                  </div>
                </div>
                <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-700">
                  <input type="checkbox" checked={allowInteractions} onChange={(e) => setAllowInteractions(e.target.checked)} />
                  Include variable interaction terms (x₁ · x₂)
                </label>
              </div>
            )}

            {methodId === "time_series_forecast" && (
              <div>
                <label className="block text-[11px] text-slate-600 mb-1">Forecast Horizon (Periods)</label>
                <input type="number" min={1} max={52} value={horizon} onChange={(e) => setHorizon(Number(e.target.value))} className="w-full px-2 py-1.5 border border-slate-300 rounded" />
              </div>
            )}

            {methodId === "audience_clustering" && (
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] text-slate-600 mb-1">Algorithm</label>
                  <select value={clusterAlgo} onChange={(e) => setClusterAlgo(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                    <option value="kmeans">K-Means</option>
                    <option value="hierarchical">Hierarchical</option>
                    <option value="gmm">Gaussian Mixture</option>
                    <option value="dbscan">DBSCAN</option>
                  </select>
                </div>
                <div>
                  <label className="block text-[11px] text-slate-600 mb-1">Clusters (k)</label>
                  <input type="number" min={2} max={10} value={nClusters} onChange={(e) => setNClusters(Number(e.target.value))} className="w-full px-2 py-1.5 border border-slate-300 rounded" />
                </div>
              </div>
            )}

            {(methodId === "causal_dml_hte" || methodId === "ab_test_evaluation" || methodId === "did_causal_evaluation") && (
              <div>
                <label className="block text-[11px] text-slate-600 mb-1">Treatment Column (Required)</label>
                <select value={treatmentCol} onChange={(e) => setTreatmentCol(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                  <option value="">Select treatment column...</option>
                  {(dsDetail?.profile?.columns || []).map((c: any) => (
                    <option key={c.name} value={c.name}>{c.name}</option>
                  ))}
                </select>
              </div>
            )}

            {methodId === "experiment_power_planner" && (
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] text-slate-600 mb-1">Target MDE (%)</label>
                  <input type="number" min={1} max={50} step={1} value={targetMdePct} onChange={(e) => setTargetMdePct(Number(e.target.value))} className="w-full px-2 py-1.5 border border-slate-300 rounded" />
                </div>
                <div>
                  <label className="block text-[11px] text-slate-600 mb-1">Statistical Power</label>
                  <select value={powerTarget} onChange={(e) => setPowerTarget(Number(e.target.value))} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                    <option value={0.8}>80% (Standard)</option>
                    <option value={0.9}>90% (High Rigor)</option>
                  </select>
                </div>
              </div>
            )}

            {methodId === "survival_bgnbd_clv" && (
              <div>
                <label className="block text-[11px] text-slate-600 mb-1">Prediction Horizon (Days)</label>
                <input type="number" min={30} max={730} step={30} value={clvHorizonDays} onChange={(e) => setClvHorizonDays(Number(e.target.value))} className="w-full px-2 py-1.5 border border-slate-300 rounded" />
              </div>
            )}
          </div>

          <button
            type="button"
            disabled={running}
            onClick={() => execute(methodId)}
            className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2 text-xs font-semibold bg-[#1D4ED8] text-white rounded hover:bg-blue-800 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" /> {running ? "Executing Registered Engine..." : "Run Analysis"}
          </button>

          {error && <div className="text-xs text-rose-800 bg-rose-50 border border-rose-200 p-2 rounded">{error}</div>}
        </div>

        {/* Right Output Canvas */}
        <div className="lg:col-span-8">
          {result ? (
            <AnalysisResultView result={result} onTransferToScenario={onTransferToScenario} onSaved={onRefresh} />
          ) : (
            <div className="bg-white border border-slate-200 rounded-md p-12 text-center text-xs text-slate-500">
              Select a methodology on the left and click <strong>Run Analysis</strong> to execute verified calculations and render the 5-layer findings canvas.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
