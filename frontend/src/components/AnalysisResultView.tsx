import React, { useState } from "react";
import {
  Bookmark,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  FileSpreadsheet,
  FileText,
  Layers,
  ShieldCheck,
  SlidersHorizontal,
  AlertTriangle,
} from "lucide-react";
import { EChartBox } from "../charts/EChartBox";
import { api } from "../services/api";

interface AnalysisResultViewProps {
  result: any;
  onTransferToScenario?: (analysisId: string) => void;
  onFollowUp?: (question: string) => void;
  onSaved?: () => void;
}

const BADGE_STYLE: Record<string, string> = {
  Observed: "bg-emerald-50 text-emerald-800 border-emerald-200",
  Estimated: "bg-blue-50 text-blue-800 border-blue-200",
  Predicted: "bg-indigo-50 text-indigo-800 border-indigo-200",
  Simulated: "bg-amber-50 text-amber-800 border-amber-200",
  Hypothesis: "bg-slate-100 text-slate-700 border-slate-300",
  "Experimentally supported": "bg-teal-50 text-teal-800 border-teal-200",
  "Externally validated": "bg-navy-50 text-slate-900 border-slate-300",
};

export const AnalysisResultView: React.FC<AnalysisResultViewProps> = ({
  result,
  onTransferToScenario,
  onFollowUp,
  onSaved,
}) => {
  const [showMethod, setShowMethod] = useState(false);
  const [savedFlag, setSavedFlag] = useState(Boolean(result.saved));
  const [bpModal, setBpModal] = useState(false);
  const [bpName, setBpName] = useState(result.title || "Saved Blueprint");
  const [bpDesc, setBpDesc] = useState(result.question || "");
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  if (!result) return null;

  const handleSave = async () => {
    await api.saveAnalysis(result.analysis_id);
    setSavedFlag(true);
    setStatusMsg("Analysis saved to Reports & History.");
    onSaved?.();
  };

  const handleSaveBlueprint = async () => {
    await api.saveAsBlueprint({
      analysis_id: result.analysis_id,
      name: bpName,
      description: bpDesc,
    });
    setBpModal(false);
    setStatusMsg(`Saved reusable blueprint "${bpName}".`);
  };

  const meth = result.methodology || {};
  const badgeCls = BADGE_STYLE[result.classification] || "bg-slate-100 text-slate-700 border-slate-200";

  return (
    <div className="space-y-4">
      {/* Header & Action Bar */}
      <div className="bg-white border border-slate-200 rounded-md p-4">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 flex-wrap">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-blue-700 bg-blue-50 px-2 py-0.5 rounded">
                {result.category}
              </span>
              <span className={`text-[11px] font-medium px-2 py-0.5 rounded border ${badgeCls}`}>
                {result.classification}
              </span>
              {result.reasoning_mode && (
                <span
                  className={`text-[11px] font-medium px-2 py-0.5 rounded border ${
                    result.reasoning_mode === "gemini_assisted"
                      ? "bg-violet-50 text-violet-800 border-violet-200"
                      : "bg-slate-100 text-slate-700 border-slate-200"
                  }`}
                >
                  {result.reasoning_mode === "gemini_assisted"
                    ? "Gemini-Assisted"
                    : result.reasoning_mode === "deterministic_fallback"
                    ? "Deterministic Engine"
                    : result.reasoning_mode}
                </span>
              )}
              {result.numerical_verification && (
                <span
                  className={`text-[11px] font-medium px-2 py-0.5 rounded border ${
                    result.numerical_verification.passed
                      ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                      : "bg-amber-50 text-amber-800 border-amber-200"
                  }`}
                >
                  {result.numerical_verification.passed
                    ? "Numbers Verified"
                    : "Numeric Fallback Applied"}
                </span>
              )}
              {result.status === "partial" && (
                <span className="text-[11px] font-medium px-2 py-0.5 rounded bg-amber-50 text-amber-800 border border-amber-200">
                  Partial / Fallback
                </span>
              )}
            </div>
            <h3 className="text-base font-semibold text-[#0F2942] mt-1.5">{result.title}</h3>
          </div>

          <div className="no-print flex flex-wrap items-center gap-1.5">
            <button
              type="button"
              onClick={handleSave}
              className={`inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded border ${
                savedFlag
                  ? "bg-emerald-50 text-emerald-800 border-emerald-200"
                  : "bg-white text-slate-700 border-slate-300 hover:bg-slate-50"
              }`}
            >
              <Bookmark className="w-3.5 h-3.5" /> {savedFlag ? "Saved" : "Save Analysis"}
            </button>
            <button
              type="button"
              onClick={() => setBpModal(true)}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded border border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
            >
              <Layers className="w-3.5 h-3.5" /> Save as Blueprint
            </button>
            {result.transferable_model && onTransferToScenario && (
              <button
                type="button"
                onClick={() => onTransferToScenario(result.analysis_id)}
                className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium rounded bg-[#1D4ED8] text-white hover:bg-blue-800"
              >
                <SlidersHorizontal className="w-3.5 h-3.5" /> Transfer to Scenario Lab
              </button>
            )}
            <button
              type="button"
              onClick={() => api.exportExcel({ analysis_ids: [result.analysis_id], title: result.title, audience: "Executive" })}
              className="inline-flex items-center gap-1 px-2 py-1.5 text-xs text-slate-700 rounded border border-slate-200 hover:bg-slate-50"
              title="Export Excel (.xlsx)"
            >
              <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-700" /> XLSX
            </button>
            <button
              type="button"
              onClick={() => api.exportPptx({ analysis_ids: [result.analysis_id], title: result.title, audience: "Executive" })}
              className="inline-flex items-center gap-1 px-2 py-1.5 text-xs text-slate-700 rounded border border-slate-200 hover:bg-slate-50"
              title="Export PowerPoint (.pptx)"
            >
              <FileText className="w-3.5 h-3.5 text-blue-700" /> PPTX
            </button>
            <button
              type="button"
              onClick={() => api.exportPdf({ analysis_ids: [result.analysis_id], title: result.title, audience: "Executive" })}
              className="inline-flex items-center gap-1 px-2 py-1.5 text-xs text-slate-700 rounded border border-slate-200 hover:bg-slate-50"
              title="Export Native PDF (.pdf)"
            >
              <FileText className="w-3.5 h-3.5 text-rose-700" /> PDF
            </button>
            <button
              type="button"
              onClick={() => api.exportValidationPackage(result.analysis_id)}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs text-slate-700 rounded border border-slate-200 hover:bg-slate-50"
              title="Export Newton-compatible Validation Package"
            >
              <ShieldCheck className="w-3.5 h-3.5 text-[#0F2942]" /> Validate JSON
            </button>
            {result.dataset_id &&
              ["audience_clustering", "pca_factor_analysis", "lookalike_classification"].includes(meth.method_id) && (
                <>
                  <button
                    type="button"
                    onClick={() => api.syntheticUsaExportJson(result.dataset_id, result.analysis_id)}
                    className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium text-indigo-800 bg-indigo-50 rounded border border-indigo-200 hover:bg-indigo-100"
                    title="Export Audience Bridge JSON (Clustering / PCA / Lookalike profile + SyntheticUSA v1.0.0 spine)"
                  >
                    <Download className="w-3.5 h-3.5" /> SyntheticUSA JSON
                  </button>
                  <button
                    type="button"
                    onClick={() => api.syntheticUsaExportCsv(result.dataset_id)}
                    className="inline-flex items-center gap-1 px-2 py-1.5 text-xs text-indigo-700 bg-white rounded border border-indigo-200 hover:bg-indigo-50"
                    title="Export Harmonized 1PD CSV for SyntheticUSA POST /api/score"
                  >
                    <Download className="w-3.5 h-3.5" /> 1PD CSV
                  </button>
                </>
              )}
          </div>
        </div>

        {statusMsg && (
          <div className="mt-2 text-xs text-emerald-700 bg-emerald-50 border border-emerald-200 px-3 py-1.5 rounded">
            {statusMsg}
          </div>
        )}

        {bpModal && (
          <div className="mt-3 p-3 bg-slate-50 border border-slate-300 rounded flex flex-wrap items-end gap-2">
            <div className="flex-1 min-w-[180px]">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Blueprint Name</label>
              <input
                value={bpName}
                onChange={(e) => setBpName(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
              />
            </div>
            <div className="flex-1 min-w-[200px]">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Description</label>
              <input
                value={bpDesc}
                onChange={(e) => setBpDesc(e.target.value)}
                className="w-full px-2.5 py-1.5 text-xs border border-slate-300 rounded bg-white"
              />
            </div>
            <button
              type="button"
              onClick={handleSaveBlueprint}
              className="px-3 py-1.5 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800"
            >
              Confirm Blueprint
            </button>
            <button
              type="button"
              onClick={() => setBpModal(false)}
              className="px-2.5 py-1.5 text-xs text-slate-600 border border-slate-300 rounded bg-white"
            >
              Cancel
            </button>
          </div>
        )}

        {/* Applied Scope, Filters & Period Strip (P0 #2) */}
        {result.applied_context && Object.keys(result.applied_context).length > 0 && (
          <div className="mt-3 px-3 py-2 bg-slate-50 border border-slate-200 rounded text-[11px] text-slate-700 flex flex-wrap gap-x-4 gap-y-1">
            {result.applied_context.filter_summary && (
              <span>
                <strong className="text-[#0F2942]">Scope:</strong> {result.applied_context.filter_summary}
              </span>
            )}
            {result.applied_context.rows_included !== undefined && (
              <span className="tabular-nums">
                <strong className="text-[#0F2942]">Records:</strong>{" "}
                {Number(result.applied_context.rows_included).toLocaleString()}
                {result.applied_context.rows_total
                  ? ` / ${Number(result.applied_context.rows_total).toLocaleString()}`
                  : ""}
              </span>
            )}
            {result.applied_context.baseline_period && result.applied_context.comparison_period && (
              <span>
                <strong className="text-[#0F2942]">Periods:</strong> {result.applied_context.baseline_period} →{" "}
                {result.applied_context.comparison_period}
              </span>
            )}
            {Array.isArray(result.applied_context.selected_metrics) &&
              result.applied_context.selected_metrics.length > 0 && (
                <span>
                  <strong className="text-[#0F2942]">Metrics:</strong>{" "}
                  {result.applied_context.selected_metrics.join(", ")}
                </span>
              )}
          </div>
        )}

        {/* Disclosed Analytical Assumptions (P0 #4) */}
        {result.assumptions && result.assumptions.length > 0 && (
          <div className="mt-3 p-3 bg-amber-50/70 border border-amber-200 rounded space-y-1.5">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-amber-900">
              Disclosed Analytical Assumptions ({result.assumptions.length})
            </div>
            <div className="space-y-1">
              {result.assumptions.map((a: any, i: number) => (
                <div key={i} className="text-xs text-amber-950 flex flex-wrap items-baseline gap-1.5">
                  <span className="font-semibold">{a.name}:</span>
                  <span className="font-mono text-[11px] bg-white/80 px-1.5 py-0.5 rounded border border-amber-200">
                    {typeof a.value === "object" ? JSON.stringify(a.value) : String(a.value)}
                  </span>
                  <span className="text-amber-800">({a.source}) — {a.rationale}</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Layer 1 — Executive Summary */}
        <div className="mt-3 pt-3 border-t border-slate-100">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-1">
            Layer 1 · Executive Summary
          </div>
          <p className="text-sm text-slate-800 leading-relaxed">{result.executive_summary}</p>
        </div>

        {/* Warnings */}
        {result.warnings && result.warnings.length > 0 && (
          <div className="mt-3 space-y-1.5">
            {result.warnings.map((w: string, i: number) => (
              <div key={i} className="flex items-start gap-2 text-xs text-amber-900 bg-amber-50 border border-amber-200 px-3 py-2 rounded">
                <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-amber-600" />
                <span>{w}</span>
              </div>
            ))}
          </div>
        )}

        {/* Headline Verified Metrics */}
        {result.headline_metrics && result.headline_metrics.length > 0 && (
          <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            {result.headline_metrics.map((m: any) => (
              <div key={m.metric_id} className="bg-slate-50 border border-slate-200 rounded px-3 py-2.5">
                <div className="text-[11px] text-slate-500 truncate">{m.label}</div>
                <div className="text-base font-semibold text-[#0F2942] tabular-nums mt-0.5">{m.formatted}</div>
                {m.delta_pct !== null && m.delta_pct !== undefined && (
                  <div className={`text-[11px] font-medium tabular-nums ${m.delta_pct >= 0 ? "text-emerald-700" : "text-rose-700"}`}>
                    {m.delta_pct >= 0 ? "+" : ""}
                    {m.delta_pct}% vs baseline
                  </div>
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Layer 2 — Supporting Evidence (Charts & Tables) */}
      {result.charts && result.charts.length > 0 && (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {result.charts.map((c: any) => (
            <EChartBox
              key={c.chart_id}
              title={c.title}
              subtitle={c.subtitle}
              option={c.echarts_option}
            />
          ))}
        </div>
      )}

      {result.tables && result.tables.length > 0 && (
        <div className="space-y-4">
          {result.tables.map((t: any) => (
            <div key={t.table_id} className="bg-white border border-slate-200 rounded-md overflow-hidden">
              <div className="px-4 py-2.5 border-b border-slate-200 flex items-center justify-between bg-slate-50">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                  {t.title} {t.total_rows ? `(${t.total_rows})` : ""}
                </h4>
                <button
                  type="button"
                  onClick={() => api.exportCsv(result.analysis_id)}
                  className="no-print inline-flex items-center gap-1 text-xs text-blue-700 hover:underline"
                >
                  <Download className="w-3 h-3" /> CSV
                </button>
              </div>
              <div className="overflow-x-auto max-h-80">
                <table className="w-full text-xs text-left border-collapse">
                  <thead className="bg-slate-50 sticky top-0 border-b border-slate-200">
                    <tr>
                      {t.columns.map((col: string) => (
                        <th key={col} className="px-3 py-2 font-semibold text-slate-700 whitespace-nowrap">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 tabular-nums">
                    {t.rows.map((row: any, rIdx: number) => (
                      <tr key={rIdx} className="hover:bg-blue-50/40">
                        {t.columns.map((col: string) => (
                          <td key={col} className="px-3 py-1.5 text-slate-700 whitespace-nowrap max-w-[340px] truncate">
                            {row[col] === null || row[col] === undefined ? "—" : String(row[col])}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Layer 3 & Layer 4 — Business Implications & Recommended Actions */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="bg-white border border-slate-200 rounded-md p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2">
            Layer 3 · Business Implications
          </div>
          <ul className="space-y-1.5 text-xs text-slate-700 list-disc pl-4">
            {(result.business_implications || []).map((imp: string, i: number) => (
              <li key={i}>{imp}</li>
            ))}
          </ul>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-4">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 mb-2">
            Layer 4 · Recommended Actions & Follow-Ups
          </div>
          <ul className="space-y-1.5 text-xs text-slate-700">
            {(result.recommended_actions || []).map((a: any, i: number) => (
              <li key={i} className="flex items-start gap-2">
                <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-blue-50 text-blue-800 border border-blue-200 shrink-0">
                  {a.priority || "Action"}
                </span>
                <span>{a.action}</span>
              </li>
            ))}
          </ul>
          {onFollowUp && result.follow_up_questions && result.follow_up_questions.length > 0 && (
            <div className="mt-3 pt-2.5 border-t border-slate-100 flex flex-wrap gap-1.5">
              {result.follow_up_questions.map((fq: string, i: number) => (
                <button
                  key={i}
                  type="button"
                  onClick={() => onFollowUp(fq)}
                  className="text-[11px] px-2.5 py-1 rounded-full bg-slate-100 hover:bg-blue-50 text-slate-700 hover:text-blue-800 border border-slate-200"
                >
                  {fq}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Layer 5 — Expandable Methodology, Diagnostics & Provenance */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <button
          type="button"
          onClick={() => setShowMethod(!showMethod)}
          className="w-full px-4 py-2.5 flex items-center justify-between text-xs font-semibold text-[#0F2942] bg-slate-50 hover:bg-slate-100"
        >
          <span className="inline-flex items-center gap-1.5">
            {showMethod ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
            Layer 5 · Methodology, Quality Checks & Provenance ({meth.method_name})
          </span>
          <span className="font-mono text-[11px] text-slate-500">
            hash: {meth.provenance_hash} · n={meth.row_count_used?.toLocaleString?.() || meth.row_count_used}
          </span>
        </button>

        {showMethod && (
          <div className="p-4 border-t border-slate-200 space-y-3 text-xs text-slate-700">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
              <div>
                <div className="text-[11px] font-semibold text-slate-500 uppercase">Library & Implementation</div>
                <div className="mt-0.5 font-mono text-[11px]">{meth.library}</div>
                <div className="font-mono text-[11px] text-slate-500">{meth.code_reference}</div>
              </div>
              <div>
                <div className="text-[11px] font-semibold text-slate-500 uppercase">Parameters</div>
                <pre className="mt-0.5 text-[11px] bg-slate-50 p-2 rounded border border-slate-200 overflow-x-auto">
                  {JSON.stringify(meth.parameters || {}, null, 2)}
                </pre>
              </div>
              <div>
                <div className="text-[11px] font-semibold text-slate-500 uppercase">Limitations</div>
                <ul className="list-disc pl-4 mt-0.5 space-y-1">
                  {(meth.limitations || []).map((l: string, i: number) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              </div>
            </div>

            {meth.quality_checks && meth.quality_checks.length > 0 && (
              <div>
                <div className="text-[11px] font-semibold text-slate-500 uppercase mb-1.5">Automated Quality Control Checks</div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                  {meth.quality_checks.map((qc: any, i: number) => (
                    <div
                      key={i}
                      className={`flex items-start gap-2 p-2 rounded border ${
                        qc.passed ? "bg-emerald-50/60 border-emerald-200" : "bg-amber-50 border-amber-200"
                      }`}
                    >
                      <CheckCircle2 className={`w-4 h-4 shrink-0 mt-0.5 ${qc.passed ? "text-emerald-700" : "text-amber-700"}`} />
                      <div>
                        <div className="font-semibold text-slate-800">{qc.label}</div>
                        <div className="text-slate-600">{qc.message}</div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
