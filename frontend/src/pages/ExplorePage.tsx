import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, Compass, Play, Sparkles, XCircle } from "lucide-react";
import { EChartBox } from "../charts/EChartBox";
import { api } from "../services/api";

interface ExplorePageProps {
  datasets: any[];
  activeDatasetId: string | null;
  onSelectDataset: (id: string) => void;
  onLaunchQuestion: (question: string) => void;
  onLaunchMethod: (methodId: string, params?: any) => void;
}

export const ExplorePage: React.FC<ExplorePageProps> = ({
  datasets,
  activeDatasetId,
  onSelectDataset,
  onLaunchQuestion,
  onLaunchMethod,
}) => {
  const [explore, setExplore] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [discovering, setDiscovering] = useState(false);
  const [discoveries, setDiscoveries] = useState<any>(null);
  const [selectedCats, setSelectedCats] = useState<string[]>([]);

  useEffect(() => {
    if (!activeDatasetId) {
      setExplore(null);
      return;
    }
    setLoading(true);
    setDiscoveries(null);
    api
      .exploreDataset(activeDatasetId)
      .then(setExplore)
      .finally(() => setLoading(false));
  }, [activeDatasetId]);

  const handleRunDiscovery = async () => {
    if (!activeDatasetId) return;
    setDiscovering(true);
    try {
      const res = await api.discoverDataset(activeDatasetId, selectedCats.length ? selectedCats : null, false);
      setDiscoveries(res);
    } finally {
      setDiscovering(false);
    }
  };

  if (!activeDatasetId) {
    return (
      <div className="bg-white border border-slate-200 rounded-md p-8 text-center text-xs text-slate-600">
        Select or upload a dataset first to trigger automated exploration.
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {/* Header + Dataset Selector + Run Discovery */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3">
        <div>
          <h2 className="text-lg font-semibold text-[#0F2942]">Explore & Discovery Engine</h2>
          <p className="text-xs text-slate-600">
            Automatic dataset assessment, KPI calculation, methodology eligibility, and ranked pattern discovery.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={activeDatasetId}
            onChange={(e) => onSelectDataset(e.target.value)}
            className="px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
          >
            {datasets.map((d) => (
              <option key={d.id} value={d.id}>
                {d.name} ({d.row_count.toLocaleString()} rows)
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={handleRunDiscovery}
            disabled={discovering}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium bg-[#1D4ED8] text-white rounded hover:bg-blue-800 disabled:opacity-50"
          >
            <Compass className="w-3.5 h-3.5" /> {discovering ? "Scanning Dataset..." : "Run Discovery"}
          </button>
        </div>
      </div>

      {loading && <div className="text-xs text-slate-500 py-6">Computing automated exploration profile...</div>}

      {explore && !loading && (
        <>
          {/* Headline KPI Strip */}
          {explore.headline_kpis?.length > 0 && (
            <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-2.5">
              {explore.headline_kpis.slice(0, 6).map((k: any) => (
                <div key={k.metric_id} className="bg-white border border-slate-200 rounded-md px-3 py-2.5">
                  <div className="text-[11px] text-slate-500 truncate">{k.label}</div>
                  <div className="text-base font-semibold text-[#0F2942] tabular-nums mt-0.5">{k.formatted}</div>
                  <div className="text-[10px] text-slate-400 truncate" title={k.source_formula}>
                    {k.classification}
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Automated Highlights & Suggested Questions */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2">
                Immediate Observations ({explore.dimensions.rows.toLocaleString()} rows × {explore.dimensions.columns} cols)
              </div>
              <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
                {(explore.highlights || []).map((h: string, i: number) => (
                  <li key={i}>{h}</li>
                ))}
                {explore.time_profile?.date_min && (
                  <li>
                    Date coverage: <strong>{explore.time_profile.date_min}</strong> to <strong>{explore.time_profile.date_max}</strong> ({explore.time_profile.inferred_frequency}).
                  </li>
                )}
              </ul>
              {explore.quality_warnings?.length > 0 && (
                <div className="mt-3 pt-2.5 border-t border-slate-100 space-y-1">
                  {explore.quality_warnings.slice(0, 3).map((w: any, i: number) => (
                    <div key={i} className="flex items-start gap-1.5 text-[11px] text-amber-800">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-600" />
                      <span>{w.message}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="bg-white border border-slate-200 rounded-md p-4">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2">
                Suggested Business Questions
              </div>
              <div className="space-y-1.5">
                {(explore.suggested_questions || []).map((sq: any, i: number) => (
                  <button
                    key={i}
                    type="button"
                    onClick={() => onLaunchQuestion(sq.question)}
                    className="w-full text-left flex items-center justify-between gap-2 px-3 py-2 text-xs rounded border border-slate-200 hover:border-blue-400 hover:bg-blue-50/40"
                  >
                    <span className="text-slate-800 font-medium">{sq.question}</span>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-100 text-slate-600 shrink-0">{sq.category}</span>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Discovery Engine Results (§7) */}
          <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#0F2942] inline-flex items-center gap-1.5">
                  <Sparkles className="w-4 h-4 text-[#1D4ED8]" /> Discovery Engine (User-Initiated · L0)
                </h3>
                <p className="text-xs text-slate-500">
                  Scans for performance deterioration, diminishing returns, lags, geographic gaps, creative fatigue, confounders, and aggregation-hidden patterns.
                </p>
              </div>
              <div className="flex flex-wrap gap-1">
                {(explore.discovery_categories || []).slice(0, 7).map((cat: string) => {
                  const active = selectedCats.includes(cat);
                  return (
                    <button
                      key={cat}
                      type="button"
                      onClick={() =>
                        setSelectedCats(active ? selectedCats.filter((c) => c !== cat) : [...selectedCats, cat])
                      }
                      className={`text-[10px] px-2 py-0.5 rounded border ${
                        active ? "bg-[#0F2942] text-white border-[#0F2942]" : "bg-slate-50 text-slate-600 border-slate-200"
                      }`}
                    >
                      {cat.replace(/_/g, " ")}
                    </button>
                  );
                })}
              </div>
            </div>

            {discoveries && (
              <div className="space-y-2.5 pt-2 border-t border-slate-100">
                <div className="text-xs text-slate-600">
                  Ranked <strong>{discoveries.discovery_count}</strong> discovery finding(s) by magnitude, stability, relevance, evidence quality, financial impact & actionability:
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {discoveries.discoveries.map((d: any) => (
                    <div key={d.discovery_id} className="border border-slate-200 rounded p-3 bg-slate-50/50 space-y-2">
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <span className="text-[10px] font-semibold uppercase text-blue-700">
                            {d.category.replace(/_/g, " ")} · {d.classification}
                          </span>
                          <div className="text-xs font-semibold text-[#0F2942] mt-0.5">{d.title}</div>
                        </div>
                        <span className="text-xs font-bold tabular-nums px-2 py-0.5 rounded bg-[#0F2942] text-white">
                          {d.composite_score}
                        </span>
                      </div>
                      <p className="text-xs text-slate-700 leading-relaxed">{d.summary}</p>
                      <div className="flex items-center gap-2 pt-1">
                        {d.recommended_method_id && (
                          <button
                            type="button"
                            onClick={() => onLaunchMethod(d.recommended_method_id, d.recommended_params)}
                            className="inline-flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium bg-[#1D4ED8] text-white rounded hover:bg-blue-800"
                          >
                            <Play className="w-3 h-3" /> Investigate in Studio
                          </button>
                        )}
                        {d.follow_up_question && (
                          <button
                            type="button"
                            onClick={() => onLaunchQuestion(d.follow_up_question)}
                            className="text-[11px] text-blue-700 hover:underline"
                          >
                            Ask Isaac →
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Explore Charts */}
          {explore.charts?.length > 0 && (
            <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
              {explore.charts.map((c: any) => (
                <EChartBox key={c.chart_id} title={c.title} subtitle={c.subtitle} option={c.echarts_option} />
              ))}
            </div>
          )}

          {/* Methodology Eligibility Matrix */}
          <div className="bg-white border border-slate-200 rounded-md p-4">
            <h3 className="text-sm font-semibold text-[#0F2942] mb-3">Analytical Methodology Eligibility</h3>
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs">
              <div>
                <div className="font-semibold text-emerald-800 flex items-center gap-1 mb-2">
                  <CheckCircle2 className="w-4 h-4" /> Ready Now ({explore.eligibility.available.length})
                </div>
                <div className="space-y-1.5 max-h-60 overflow-y-auto">
                  {explore.eligibility.available.map((m: any) => (
                    <button
                      key={m.method_id}
                      type="button"
                      onClick={() => onLaunchMethod(m.method_id)}
                      className="w-full text-left px-2.5 py-1.5 rounded border border-emerald-200 bg-emerald-50/50 hover:bg-emerald-100/60 flex items-center justify-between"
                    >
                      <span className="font-medium text-slate-800">{m.name}</span>
                      <span className="text-[10px] text-emerald-800">Run →</span>
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="font-semibold text-amber-800 flex items-center gap-1 mb-2">
                  <AlertTriangle className="w-4 h-4" /> Needs Additional Field ({explore.eligibility.needs_more_data.length})
                </div>
                <div className="space-y-1.5 max-h-60 overflow-y-auto">
                  {explore.eligibility.needs_more_data.map((m: any) => (
                    <div key={m.method_id} className="px-2.5 py-1.5 rounded border border-amber-200 bg-amber-50/40">
                      <div className="font-medium text-slate-800">{m.name}</div>
                      <div className="text-[11px] text-amber-800">{m.missing_requirements[0]}</div>
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <div className="font-semibold text-slate-600 flex items-center gap-1 mb-2">
                  <XCircle className="w-4 h-4" /> Not Supported by Dataset ({explore.eligibility.unavailable.length})
                </div>
                <div className="space-y-1.5 max-h-60 overflow-y-auto">
                  {explore.eligibility.unavailable.map((m: any) => (
                    <div key={m.method_id} className="px-2.5 py-1.5 rounded border border-slate-200 bg-slate-50">
                      <div className="font-medium text-slate-700">{m.name}</div>
                      <div className="text-[11px] text-slate-500">{m.missing_requirements.join(" ")}</div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
