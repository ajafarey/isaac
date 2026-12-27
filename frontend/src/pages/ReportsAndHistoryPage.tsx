import React, { useEffect, useState } from "react";
import { FileSpreadsheet, FileText, Printer, ShieldCheck } from "lucide-react";
import { AnalysisResultView } from "../components/AnalysisResultView";
import { api } from "../services/api";

interface ReportsAndHistoryPageProps {
  mode: "reports" | "history";
  analyses: any[];
  initialAnalysisId?: string | null;
  onClearInitial?: () => void;
  onTransferToScenario: (analysisId: string) => void;
  onRefresh: () => Promise<void>;
}

export const ReportsAndHistoryPage: React.FC<ReportsAndHistoryPageProps> = ({
  mode,
  analyses,
  initialAnalysisId,
  onClearInitial,
  onTransferToScenario,
  onRefresh,
}) => {
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [audience, setAudience] = useState<"Executive" | "Practitioner" | "Technical">("Executive");
  const [reportTitle, setReportTitle] = useState("Isaac — Always On Analytics Brief");
  const [brandName, setBrandName] = useState("Isaac — Always On Analytics");
  const [primaryHex, setPrimaryHex] = useState("#0F2942");
  const [includeAppendix, setIncludeAppendix] = useState(true);
  const [commentary, setCommentary] = useState("");
  const [activeDetail, setActiveDetail] = useState<any>(null);

  const moveSelected = (id: string, dir: -1 | 1) => {
    setSelectedIds((prev) => {
      const idx = prev.indexOf(id);
      if (idx < 0 || idx + dir < 0 || idx + dir >= prev.length) return prev;
      const copy = [...prev];
      const [item] = copy.splice(idx, 1);
      copy.splice(idx + dir, 0, item);
      return copy;
    });
  };

  useEffect(() => {
    if (initialAnalysisId) {
      api.getAnalysis(initialAnalysisId).then(setActiveDetail);
      onClearInitial?.();
    }
  }, [initialAnalysisId]);

  const list = mode === "reports" ? analyses.filter((a) => a.saved || selectedIds.includes(a.id)) : analyses;
  const effectiveList = list.length > 0 ? list : analyses;

  const toggleId = (id: string) => {
    setSelectedIds((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));
  };

  return (
    <div className="space-y-4">
      <div className="border-b border-slate-200 pb-3">
        <h2 className="text-lg font-semibold text-[#0F2942]">
          {mode === "reports" ? "Reports & Executive Deliverables" : "Analysis History & Reproducibility"}
        </h2>
        <p className="text-xs text-slate-600">
          {mode === "reports"
            ? "Compile Executive, Practitioner, or Technical deliverables with editable PowerPoint slides, formula-backed Excel workbooks, PDF print, and Validation Handoff Packages."
            : "Every computation is recorded with dataset references, parameters, evidentiary classification, and cryptographic provenance hash."}
        </p>
      </div>

      {mode === "reports" && (
        <div className="bg-white border border-slate-200 rounded-md p-4 space-y-3 text-xs">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Deliverable Title</label>
              <input value={reportTitle} onChange={(e) => setReportTitle(e.target.value)} className="w-full px-2.5 py-1.5 border border-slate-300 rounded" />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Brand / Client Header</label>
              <input value={brandName} onChange={(e) => setBrandName(e.target.value)} className="w-full px-2.5 py-1.5 border border-slate-300 rounded" />
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Target Audience</label>
              <select value={audience} onChange={(e) => setAudience(e.target.value as any)} className="w-full px-2.5 py-1.5 border border-slate-300 rounded bg-white">
                <option value="Executive">Executive (Findings & Decisions)</option>
                <option value="Practitioner">Practitioner (Drivers & Actions)</option>
                <option value="Technical">Technical (Methodology & Diagnostics)</option>
              </select>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Analyst Commentary</label>
              <input value={commentary} onChange={(e) => setCommentary(e.target.value)} placeholder="Optional executive note..." className="w-full px-2.5 py-1.5 border border-slate-300 rounded" />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3 pt-1">
            <label className="inline-flex items-center gap-1.5 text-slate-700">
              <span>Brand Primary:</span>
              <input type="color" value={primaryHex} onChange={(e) => setPrimaryHex(e.target.value)} className="w-6 h-6 border border-slate-300 rounded" />
            </label>
            <label className="inline-flex items-center gap-1.5 text-slate-700">
              <input type="checkbox" checked={includeAppendix} onChange={(e) => setIncludeAppendix(e.target.checked)} />
              Include Methodology & Assumptions Appendix
            </label>
          </div>

          {selectedIds.length > 1 && (
            <div className="bg-slate-50 border border-slate-200 rounded p-2 space-y-1">
              <div className="text-[10px] font-semibold uppercase text-slate-500">Report Section Order</div>
              <div className="flex flex-wrap gap-1.5">
                {selectedIds.map((sid, idx) => {
                  const found = effectiveList.find((x) => x.id === sid);
                  return (
                    <span key={sid} className="inline-flex items-center gap-1 px-2 py-0.5 bg-white border border-slate-300 rounded text-[11px]">
                      <strong>{idx + 1}.</strong> {(found?.title || sid).slice(0, 26)}
                      <button type="button" onClick={() => moveSelected(sid, -1)} className="text-blue-700 px-0.5">↑</button>
                      <button type="button" onClick={() => moveSelected(sid, 1)} className="text-blue-700 px-0.5">↓</button>
                    </span>
                  );
                })}
              </div>
            </div>
          )}

          <div className="flex flex-wrap items-center gap-2 pt-1">
            <button
              type="button"
              disabled={selectedIds.length === 0}
              onClick={() =>
                api.exportPptx({
                  analysis_ids: selectedIds,
                  title: reportTitle,
                  audience,
                  commentary,
                  brand_name: brandName,
                  primary_hex: primaryHex.replace("#", ""),
                  include_methodology_appendix: includeAppendix,
                })
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#0F2942] text-white font-medium rounded hover:bg-slate-800 disabled:opacity-40"
            >
              <FileText className="w-3.5 h-3.5" /> Export PowerPoint with Native Charts (.pptx)
            </button>
            <button
              type="button"
              disabled={selectedIds.length === 0}
              onClick={() =>
                api.exportExcel({
                  analysis_ids: selectedIds,
                  title: reportTitle,
                  audience,
                  commentary,
                  primary_hex: primaryHex.replace("#", ""),
                })
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-emerald-700 text-white font-medium rounded hover:bg-emerald-800 disabled:opacity-40"
            >
              <FileSpreadsheet className="w-3.5 h-3.5" /> Export Excel with Formulas (.xlsx)
            </button>
            <button
              type="button"
              disabled={selectedIds.length === 0}
              onClick={() =>
                api.exportPdf({
                  analysis_ids: selectedIds,
                  title: reportTitle,
                  audience,
                  commentary,
                  primary_hex: primaryHex.replace("#", ""),
                })
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-rose-700 text-white font-medium rounded hover:bg-rose-800 disabled:opacity-40"
            >
              <FileText className="w-3.5 h-3.5" /> Export Native PDF (.pdf)
            </button>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-white border border-slate-300 text-slate-700 font-medium rounded hover:bg-slate-50"
            >
              <Printer className="w-3.5 h-3.5" /> Print View
            </button>
            <span className="text-slate-500 ml-auto">{selectedIds.length} investigation(s) selected</span>
          </div>
        </div>
      )}

      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="overflow-x-auto max-h-72">
          <table className="w-full text-xs text-left">
            <thead className="bg-slate-50 border-b border-slate-200 sticky top-0">
              <tr>
                {mode === "reports" && <th className="px-3 py-2 w-8">Select</th>}
                <th className="px-3 py-2">Title</th>
                <th className="px-3 py-2">Category</th>
                <th className="px-3 py-2">Classification</th>
                <th className="px-3 py-2">Provenance Hash</th>
                <th className="px-3 py-2">Executed</th>
                <th className="px-3 py-2">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {effectiveList.map((a) => (
                <tr key={a.id} className="hover:bg-blue-50/40">
                  {mode === "reports" && (
                    <td className="px-3 py-2">
                      <input type="checkbox" checked={selectedIds.includes(a.id)} onChange={() => toggleId(a.id)} />
                    </td>
                  )}
                  <td className="px-3 py-2 font-medium text-slate-800">{a.title}</td>
                  <td className="px-3 py-2">{a.category}</td>
                  <td className="px-3 py-2">{a.classification}</td>
                  <td className="px-3 py-2 font-mono text-[11px] text-slate-500">{a.provenance_hash}</td>
                  <td className="px-3 py-2 tabular-nums text-slate-500">{String(a.created_at).slice(0, 19).replace("T", " ")}</td>
                  <td className="px-3 py-2 space-x-2">
                    <button
                      type="button"
                      onClick={() => api.getAnalysis(a.id).then(setActiveDetail)}
                      className="text-blue-700 font-medium hover:underline"
                    >
                      Inspect
                    </button>
                    <button
                      type="button"
                      onClick={() => api.exportValidationPackage(a.id)}
                      className="text-slate-600 hover:text-[#0F2942] inline-flex items-center gap-0.5"
                    >
                      <ShieldCheck className="w-3 h-3" /> Validate
                    </button>
                  </td>
                </tr>
              ))}
              {effectiveList.length === 0 && (
                <tr>
                  <td colSpan={7} className="px-4 py-8 text-center text-slate-400">
                    No investigations recorded yet. Run an analysis in Explore, Ask Isaac, or Analysis Studio.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {activeDetail && (
        <AnalysisResultView result={activeDetail} onTransferToScenario={onTransferToScenario} onSaved={onRefresh} />
      )}
    </div>
  );
};
