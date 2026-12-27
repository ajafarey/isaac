import React, { useEffect, useState } from "react";
import { AlertTriangle, Check, Cloud, Database, GitMerge, Search, Trash2, Upload } from "lucide-react";
import { ConnectorsPanel } from "../components/ConnectorsPanel";
import { CanvasEdge, CanvasNode, VisualNodeCanvas } from "../components/VisualNodeCanvas";
import { api } from "../services/api";

interface DataPageProps {
  projectId: string;
  datasets: any[];
  activeDatasetId: string | null;
  registries: any;
  onSelectDataset: (id: string) => void;
  onRefresh: () => Promise<void>;
  onNavigate: (tab: string) => void;
}

export const DataPage: React.FC<DataPageProps> = ({
  projectId,
  datasets,
  activeDatasetId,
  registries,
  onSelectDataset,
  onRefresh,
  onNavigate,
}) => {
  const [subTab, setSubTab] = useState<"preview" | "profile" | "mappings" | "prepare" | "engineer" | "connectors" | "join">("preview");
  const [detail, setDetail] = useState<any>(null);
  // Engineer multi-dataset pipeline state (Priority 1)
  const [engSelectedIds, setEngSelectedIds] = useState<string[]>([]);
  const [engGoal, setEngGoal] = useState<string>("");
  const [engSpec, setEngSpec] = useState<any>(null);
  const [engAudit, setEngAudit] = useState<any>(null);
  const [engOutputName, setEngOutputName] = useState<string>("");
  const [engBusy, setEngBusy] = useState<boolean>(false);
  const [engErr, setEngErr] = useState<string | null>(null);
  const [engRecipes, setEngRecipes] = useState<any[]>([]);
  const [transformHist, setTransformHist] = useState<any[]>([]);
  const [trOp, setTrOp] = useState<string>("remove_duplicates");
  const [trCol, setTrCol] = useState<string>("");
  const [trParam1, setTrParam1] = useState<string>("");
  const [trParam2, setTrParam2] = useState<string>("");
  const [trMsg, setTrMsg] = useState<string | null>(null);
  const [trErr, setTrErr] = useState<string | null>(null);
  const [rowsPage, setRowsPage] = useState<any>(null);
  const [offset, setOffset] = useState(0);
  const [sortBy, setSortBy] = useState<string>("");
  const [sortDir, setSortDir] = useState<"asc" | "desc">("asc");
  const [search, setSearch] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [mappingEdits, setMappingEdits] = useState<any[]>([]);
  const [mappingSaved, setMappingSaved] = useState(false);

  // Join builder state
  const [rightDsId, setRightDsId] = useState<string>("");
  const [rightDetail, setRightDetail] = useState<any>(null);
  const [leftKey, setLeftKey] = useState<string>("");
  const [rightKey, setRightKey] = useState<string>("");
  const [joinType, setJoinType] = useState("left");
  const [aggRight, setAggRight] = useState(false);
  const [joinAudit, setJoinAudit] = useState<any>(null);
  const [joinError, setJoinError] = useState<string | null>(null);

  useEffect(() => {
    if (!activeDatasetId) {
      setDetail(null);
      return;
    }
    api.getDataset(activeDatasetId).then((d) => {
      setDetail(d);
      setMappingEdits(d.mappings || []);
      setOffset(0);
      if (d.profile?.columns?.length) {
        setLeftKey(d.profile.columns[0].name);
        setTrCol(d.profile.columns[0].name);
      }
      setTransformHist(d.lineage?.transform_history || []);
    });
    api.listJoinRecipes(projectId).then(setEngRecipes).catch(() => {});
  }, [activeDatasetId, projectId]);

  useEffect(() => {
    if (!activeDatasetId || subTab !== "preview") return;
    api
      .getDatasetRows(activeDatasetId, { offset, limit: 50, sort_by: sortBy || undefined, sort_dir: sortDir, search: search || undefined })
      .then(setRowsPage);
  }, [activeDatasetId, subTab, offset, sortBy, sortDir, search]);

  useEffect(() => {
    if (!rightDsId) {
      setRightDetail(null);
      return;
    }
    api.getDataset(rightDsId).then((d) => {
      setRightDetail(d);
      if (d.profile?.columns?.length) setRightKey(d.profile.columns[0].name);
    });
  }, [rightDsId]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadError(null);
    try {
      const ds = await api.uploadDataset(projectId, file);
      await onRefresh();
      onSelectDataset(ds.id);
      setSubTab("profile");
    } catch (err: any) {
      setUploadError(err.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleSaveMappings = async () => {
    if (!activeDatasetId) return;
    await api.updateMappings(activeDatasetId, mappingEdits, true);
    setMappingSaved(true);
    setTimeout(() => setMappingSaved(false), 2500);
    const refreshed = await api.getDataset(activeDatasetId);
    setDetail(refreshed);
  };

  const handleRunJoin = async (materialize: boolean) => {
    if (!activeDatasetId || !rightDsId || !leftKey || !rightKey) return;
    setJoinError(null);
    try {
      const res = await api.joinDatasets({
        left_dataset_id: activeDatasetId,
        right_dataset_id: rightDsId,
        left_keys: [leftKey],
        right_keys: [rightKey],
        join_type: joinType,
        aggregate_right_before_join: aggRight,
        materialize,
      });
      setJoinAudit(res);
      if (materialize && res.materialized_dataset) {
        await onRefresh();
        onSelectDataset(res.materialized_dataset.id);
        setSubTab("preview");
      }
    } catch (err: any) {
      setJoinError(err.message);
    }
  };

  const conceptOptions = ["unmapped", "channel_spend", ...Object.keys(registries?.semantic_concepts || {})];

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3">
        <div>
          <h2 className="text-lg font-semibold text-[#0F2942]">Data Management & Preparation</h2>
          <p className="text-xs text-slate-600">
            Upload CSV, XLSX, XLS, JSON, or Parquet (50k–1M+ rows via DuckDB/Parquet), verify semantic mappings, and audit joins.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setSubTab("connectors")}
            className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border ${
              subTab === "connectors"
                ? "bg-[#0F2942] text-white border-[#0F2942]"
                : "bg-white text-[#0F2942] border-slate-300 hover:bg-slate-50"
            }`}
          >
            <Cloud className="w-3.5 h-3.5" /> Connectors (17)
          </button>
          <label className="cursor-pointer inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium bg-[#1D4ED8] text-white rounded hover:bg-blue-800">
            <Upload className="w-3.5 h-3.5" /> {uploading ? "Ingesting..." : "Upload Dataset"}
            <input type="file" accept=".csv,.xlsx,.xls,.json,.parquet" onChange={handleUpload} className="hidden" />
          </label>
        </div>
      </div>

      {uploadError && (
        <div className="text-xs text-rose-800 bg-rose-50 border border-rose-200 p-2.5 rounded">{uploadError}</div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-4">
        {/* Dataset Selector Sidebar */}
        <div className="bg-white border border-slate-200 rounded-md p-3 space-y-2">
          <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">Project Datasets ({datasets.length})</div>
          {datasets.map((d) => (
            <div
              key={d.id}
              onClick={() => onSelectDataset(d.id)}
              className={`cursor-pointer p-2.5 rounded border text-xs transition ${
                d.id === activeDatasetId
                  ? "bg-blue-50/70 border-blue-500 text-[#0F2942]"
                  : "bg-white border-slate-200 hover:bg-slate-50 text-slate-700"
              }`}
            >
              <div className="flex items-start justify-between gap-1">
                <span className="font-semibold leading-tight break-words">{d.name}</span>
                <button
                  type="button"
                  title="Delete dataset"
                  onClick={async (ev) => {
                    ev.stopPropagation();
                    await api.deleteDataset(d.id);
                    await onRefresh();
                  }}
                  className="text-slate-400 hover:text-rose-600 p-0.5"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="text-[11px] text-slate-500 tabular-nums mt-1">
                {d.row_count.toLocaleString()} rows × {d.column_count} cols
              </div>
              {d.date_min && (
                <div className="text-[10px] text-slate-400 tabular-nums">
                  {d.date_min} → {d.date_max} ({d.inferred_frequency || "time"})
                </div>
              )}
            </div>
          ))}
          {datasets.length === 0 && (
            <div className="text-xs text-slate-400 py-6 text-center">Upload a file or load a benchmark from Home.</div>
          )}
        </div>

        {/* Main Dataset Inspector */}
        <div className="lg:col-span-3 bg-white border border-slate-200 rounded-md overflow-hidden">
          {subTab === "connectors" && !detail ? (
            <ConnectorsPanel
              projectId={projectId}
              onSyncedDataset={async (dsId) => {
                await onRefresh();
                onSelectDataset(dsId);
              }}
              onOpenEngineer={() => setSubTab("engineer")}
            />
          ) : !detail ? (
            <div className="p-10 text-center text-xs text-slate-500">Select or upload a dataset to inspect, or open Connectors (17) to sync live/sandbox data.</div>
          ) : (
            <>
              <div className="px-4 py-2.5 border-b border-slate-200 bg-slate-50 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-1 flex-wrap">
                  {[
                    { id: "preview", label: "Data Preview" },
                    { id: "profile", label: `Quality Profile (${detail.profile?.quality_warnings?.length || 0})` },
                    { id: "mappings", label: "Semantic Mapping" },
                    { id: "prepare", label: `Prepare (${transformHist.length})` },
                    { id: "engineer", label: "Engineer (Multi-Join)" },
                    { id: "connectors", label: "Connectors (17)" },
                    { id: "join", label: "Quick 2-Table Join" },
                  ].map((t) => (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setSubTab(t.id as any)}
                      className={`px-3 py-1.5 text-xs font-medium rounded ${
                        subTab === t.id ? "bg-[#0F2942] text-white" : "text-slate-600 hover:bg-slate-200/70"
                      }`}
                    >
                      {t.label}
                    </button>
                  ))}
                </div>
                <button
                  type="button"
                  onClick={() => onNavigate("explore")}
                  className="text-xs font-medium text-[#1D4ED8] hover:underline inline-flex items-center gap-1"
                >
                  <Database className="w-3.5 h-3.5" /> Open in Explore →
                </button>
              </div>

              {/* Subtab 1: Server-Paginated Preview */}
              {subTab === "preview" && rowsPage && (
                <div className="p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="relative">
                      <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2" />
                      <input
                        value={search}
                        onChange={(e) => {
                          setSearch(e.target.value);
                          setOffset(0);
                        }}
                        placeholder="Filter rows server-side..."
                        className="pl-8 pr-3 py-1 text-xs border border-slate-300 rounded w-64"
                      />
                    </div>
                    <div className="flex items-center gap-2 text-xs text-slate-600 tabular-nums">
                      <span>
                        Showing {offset + 1}–{Math.min(offset + 50, rowsPage.total_rows)} of {rowsPage.total_rows.toLocaleString()}
                      </span>
                      <button
                        type="button"
                        disabled={offset === 0}
                        onClick={() => setOffset(Math.max(0, offset - 50))}
                        className="px-2 py-1 border border-slate-300 rounded disabled:opacity-40"
                      >
                        Prev
                      </button>
                      <button
                        type="button"
                        disabled={offset + 50 >= rowsPage.total_rows}
                        onClick={() => setOffset(offset + 50)}
                        className="px-2 py-1 border border-slate-300 rounded disabled:opacity-40"
                      >
                        Next
                      </button>
                    </div>
                  </div>
                  <div className="overflow-x-auto max-h-[460px] border border-slate-200 rounded">
                    <table className="w-full text-xs text-left border-collapse">
                      <thead className="bg-slate-50 sticky top-0 border-b border-slate-200">
                        <tr>
                          {rowsPage.columns.map((c: string) => (
                            <th
                              key={c}
                              onClick={() => {
                                if (sortBy === c) setSortDir(sortDir === "asc" ? "desc" : "asc");
                                else {
                                  setSortBy(c);
                                  setSortDir("desc");
                                }
                              }}
                              className="cursor-pointer px-3 py-2 font-semibold text-slate-700 hover:text-blue-700 whitespace-nowrap"
                            >
                              {c} {sortBy === c ? (sortDir === "asc" ? "↑" : "↓") : ""}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 tabular-nums">
                        {rowsPage.rows.map((r: any, idx: number) => (
                          <tr key={idx} className="hover:bg-blue-50/30">
                            {rowsPage.columns.map((c: string) => (
                              <td key={c} className="px-3 py-1.5 whitespace-nowrap text-slate-700">
                                {r[c] === null || r[c] === undefined ? <span className="text-slate-300">null</span> : String(r[c])}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Subtab 2: §6.2 Data Quality Profile */}
              {subTab === "profile" && (
                <div className="p-4 space-y-4">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 text-xs">
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-slate-500">Rows</div>
                      <div className="text-base font-semibold text-[#0F2942] tabular-nums">{detail.profile.row_count.toLocaleString()}</div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-slate-500">Duplicate Rows</div>
                      <div className="text-base font-semibold text-[#0F2942] tabular-nums">{detail.profile.duplicate_rows.toLocaleString()}</div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-slate-500">Missing Date Periods</div>
                      <div className="text-base font-semibold text-[#0F2942] tabular-nums">{detail.profile.time_profile?.missing_periods_count || 0}</div>
                    </div>
                    <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
                      <div className="text-slate-500">Frequency</div>
                      <div className="text-base font-semibold text-[#0F2942]">{detail.profile.time_profile?.inferred_frequency || "Non-temporal"}</div>
                    </div>
                  </div>

                  {detail.profile.quality_warnings?.length > 0 && (
                    <div className="space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase text-slate-500">Data Quality Warnings</div>
                      {detail.profile.quality_warnings.map((w: any, i: number) => (
                        <div key={i} className="flex items-start gap-2 text-xs bg-amber-50 border border-amber-200 text-amber-900 px-3 py-1.5 rounded">
                          <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0 text-amber-600" />
                          <span>{w.message}</span>
                        </div>
                      ))}
                    </div>
                  )}

                  <div className="overflow-x-auto border border-slate-200 rounded">
                    <table className="w-full text-xs text-left">
                      <thead className="bg-slate-50 border-b border-slate-200">
                        <tr>
                          <th className="px-3 py-2">Column</th>
                          <th className="px-3 py-2">Role</th>
                          <th className="px-3 py-2">Missing %</th>
                          <th className="px-3 py-2">Distinct</th>
                          <th className="px-3 py-2">Mean / Min / Max</th>
                          <th className="px-3 py-2">Outliers (3×IQR)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 tabular-nums">
                        {detail.profile.columns.map((c: any) => (
                          <tr key={c.name}>
                            <td className="px-3 py-1.5 font-medium text-slate-800">{c.name}</td>
                            <td className="px-3 py-1.5">{c.inferred_role}</td>
                            <td className="px-3 py-1.5">{c.missing_pct}%</td>
                            <td className="px-3 py-1.5">{c.distinct_count.toLocaleString()}</td>
                            <td className="px-3 py-1.5">
                              {c.inferred_role === "numeric" && c.mean !== undefined
                                ? `${c.mean.toLocaleString()} (${c.min.toLocaleString()} – ${c.max.toLocaleString()})`
                                : c.min
                                ? `${c.min} → ${c.max}`
                                : "—"}
                            </td>
                            <td className="px-3 py-1.5">{c.outlier_count ?? "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Subtab 3: §6.3 Semantic Mapping */}
              {subTab === "mappings" && (
                <div className="p-4 space-y-3">
                  <div className="flex items-center justify-between">
                    <p className="text-xs text-slate-600">
                      Confirm or modify standardized marketing/business field mappings. Confirmed mappings persist for future uploads.
                    </p>
                    <button
                      type="button"
                      onClick={handleSaveMappings}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#0F2942] text-white rounded hover:bg-slate-800"
                    >
                      <Check className="w-3.5 h-3.5" /> {mappingSaved ? "Saved!" : "Confirm & Save Mappings"}
                    </button>
                  </div>
                  <div className="overflow-x-auto border border-slate-200 rounded">
                    <table className="w-full text-xs text-left">
                      <thead className="bg-slate-50 border-b border-slate-200">
                        <tr>
                          <th className="px-3 py-2">Source Column</th>
                          <th className="px-3 py-2">Standardized Concept</th>
                          <th className="px-3 py-2">Confidence</th>
                          <th className="px-3 py-2">Confirmed</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {mappingEdits.map((m, idx) => (
                          <tr key={m.source_column}>
                            <td className="px-3 py-1.5 font-mono text-[11px] text-slate-800">{m.source_column}</td>
                            <td className="px-3 py-1.5">
                              <select
                                value={m.standard_field}
                                onChange={(e) => {
                                  const next = [...mappingEdits];
                                  next[idx] = { ...m, standard_field: e.target.value, confirmed: true };
                                  setMappingEdits(next);
                                }}
                                className="px-2 py-1 border border-slate-300 rounded bg-white text-xs"
                              >
                                {conceptOptions.map((opt) => (
                                  <option key={opt} value={opt}>
                                    {opt}
                                  </option>
                                ))}
                              </select>
                            </td>
                            <td className="px-3 py-1.5 tabular-nums">{Math.round((m.confidence || 0) * 100)}%</td>
                            <td className="px-3 py-1.5">
                              <input
                                type="checkbox"
                                checked={Boolean(m.confirmed)}
                                onChange={(e) => {
                                  const next = [...mappingEdits];
                                  next[idx] = { ...m, confirmed: e.target.checked };
                                  setMappingEdits(next);
                                }}
                              />
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Subtab 4: P1 #18 Non-Destructive Data Preparation */}
              {subTab === "prepare" && (
                <div className="p-4 space-y-4 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-slate-600">
                      Apply reversible transformations without altering the original uploaded dataset.
                    </p>
                    {transformHist.length > 0 && (
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={async () => {
                            if (!activeDatasetId) return;
                            setTrErr(null);
                            try {
                              const r = await api.revertTransform(activeDatasetId);
                              setDetail(r.dataset);
                              setTransformHist(r.transform_history);
                              setTrMsg("Reverted last transformation step.");
                              await onRefresh();
                            } catch (e: any) {
                              setTrErr(e.message);
                            }
                          }}
                          className="px-2.5 py-1 border border-slate-300 rounded bg-white text-slate-700 hover:bg-slate-50"
                        >
                          Undo Last Step
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            if (!activeDatasetId) return;
                            setTrErr(null);
                            try {
                              const r = await api.revertTransform(activeDatasetId, 0);
                              setDetail(r.dataset);
                              setTransformHist(r.transform_history);
                              setTrMsg("Restored original uploaded dataset.");
                              await onRefresh();
                            } catch (e: any) {
                              setTrErr(e.message);
                            }
                          }}
                          className="px-2.5 py-1 border border-amber-300 rounded bg-amber-50 text-amber-900 hover:bg-amber-100"
                        >
                          Restore Original Upload
                        </button>
                      </div>
                    )}
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-4 gap-3 bg-slate-50 p-3 rounded border border-slate-200 items-end">
                    <div>
                      <label className="block text-[11px] font-medium text-slate-600 mb-1">Operation</label>
                      <select
                        value={trOp}
                        onChange={(e) => {
                          setTrOp(e.target.value);
                          setTrParam1("");
                          setTrParam2("");
                        }}
                        className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white"
                      >
                        <option value="remove_duplicates">Remove Duplicates</option>
                        <option value="handle_missing">Handle Missing Values</option>
                        <option value="cast_type">Correct Data Type</option>
                        <option value="rename_column">Rename Field</option>
                        <option value="calculated_column">Create Calculated Column</option>
                        <option value="filter_rows">Filter Records</option>
                        <option value="cap_outliers">Cap Outliers (IQR / Pct)</option>
                        <option value="aggregate">Aggregate by Column</option>
                      </select>
                    </div>

                    {trOp !== "remove_duplicates" && trOp !== "calculated_column" && (
                      <div>
                        <label className="block text-[11px] font-medium text-slate-600 mb-1">Target Column</label>
                        <select value={trCol} onChange={(e) => setTrCol(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                          {detail.profile.columns.map((c: any) => (
                            <option key={c.name} value={c.name}>{c.name}</option>
                          ))}
                        </select>
                      </div>
                    )}

                    {trOp === "handle_missing" && (
                      <div>
                        <label className="block text-[11px] font-medium text-slate-600 mb-1">Strategy</label>
                        <select value={trParam1 || "median"} onChange={(e) => setTrParam1(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                          <option value="median">Fill Median</option>
                          <option value="mean">Fill Mean</option>
                          <option value="zero">Fill Zero</option>
                          <option value="mode">Fill Mode</option>
                          <option value="drop">Drop Missing Rows</option>
                        </select>
                      </div>
                    )}

                    {trOp === "cast_type" && (
                      <div>
                        <label className="block text-[11px] font-medium text-slate-600 mb-1">Target Type</label>
                        <select value={trParam1 || "numeric"} onChange={(e) => setTrParam1(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                          <option value="numeric">Numeric (Float)</option>
                          <option value="integer">Integer</option>
                          <option value="date">Date (YYYY-MM-DD)</option>
                          <option value="string">String / Text</option>
                        </select>
                      </div>
                    )}

                    {trOp === "rename_column" && (
                      <div>
                        <label className="block text-[11px] font-medium text-slate-600 mb-1">New Column Name</label>
                        <input value={trParam1} onChange={(e) => setTrParam1(e.target.value)} placeholder="e.g. media_spend" className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white" />
                      </div>
                    )}

                    {trOp === "calculated_column" && (
                      <>
                        <div>
                          <label className="block text-[11px] font-medium text-slate-600 mb-1">New Column Name</label>
                          <input value={trParam1} onChange={(e) => setTrParam1(e.target.value)} placeholder="e.g. gross_profit" className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white" />
                        </div>
                        <div>
                          <label className="block text-[11px] font-medium text-slate-600 mb-1">Formula (AST-safe)</label>
                          <input value={trParam2} onChange={(e) => setTrParam2(e.target.value)} placeholder="e.g. revenue - spend" className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white font-mono" />
                        </div>
                      </>
                    )}

                    {trOp === "filter_rows" && (
                      <>
                        <div>
                          <label className="block text-[11px] font-medium text-slate-600 mb-1">Operator</label>
                          <select value={trParam1 || "eq"} onChange={(e) => setTrParam1(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                            <option value="eq">Equals</option>
                            <option value="neq">Not Equals</option>
                            <option value="contains">Contains</option>
                            <option value="gt">Greater Than (&gt;)</option>
                            <option value="lt">Less Than (&lt;)</option>
                          </select>
                        </div>
                        <div>
                          <label className="block text-[11px] font-medium text-slate-600 mb-1">Value</label>
                          <input value={trParam2} onChange={(e) => setTrParam2(e.target.value)} placeholder="Filter value..." className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white" />
                        </div>
                      </>
                    )}

                    {trOp === "cap_outliers" && (
                      <div>
                        <label className="block text-[11px] font-medium text-slate-600 mb-1">Method</label>
                        <select value={trParam1 || "iqr"} onChange={(e) => setTrParam1(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                          <option value="iqr">3× IQR Fence</option>
                          <option value="percentile">1st–99th Percentile</option>
                        </select>
                      </div>
                    )}

                    <button
                      type="button"
                      onClick={async () => {
                        if (!activeDatasetId) return;
                        setTrErr(null);
                        setTrMsg(null);
                        const params: Record<string, any> = {};
                        if (trOp === "handle_missing") {
                          params.column = trCol;
                          params.strategy = trParam1 || "median";
                        } else if (trOp === "cast_type") {
                          params.column = trCol;
                          params.target_type = trParam1 || "numeric";
                        } else if (trOp === "rename_column") {
                          params.old_name = trCol;
                          params.new_name = trParam1;
                        } else if (trOp === "calculated_column") {
                          params.new_column = trParam1;
                          params.expression = trParam2;
                        } else if (trOp === "filter_rows") {
                          params.column = trCol;
                          params.op = trParam1 || "eq";
                          params.value = trParam2;
                        } else if (trOp === "cap_outliers") {
                          params.column = trCol;
                          params.method = trParam1 || "iqr";
                        } else if (trOp === "aggregate") {
                          params.group_by = [trCol];
                        }
                        try {
                          const r = await api.applyTransform(activeDatasetId, trOp, params);
                          setDetail(r.dataset);
                          setMappingEdits(r.dataset.mappings || []);
                          setTransformHist(r.transform_history);
                          setTrMsg(r.step_applied.summary);
                          await onRefresh();
                        } catch (e: any) {
                          setTrErr(e.message);
                        }
                      }}
                      className="px-3 py-1.5 bg-[#1D4ED8] text-white font-medium rounded hover:bg-blue-800"
                    >
                      Apply Transform
                    </button>
                  </div>

                  {trMsg && <div className="text-emerald-800 bg-emerald-50 border border-emerald-200 px-3 py-1.5 rounded">{trMsg}</div>}
                  {trErr && <div className="text-rose-800 bg-rose-50 border border-rose-200 px-3 py-1.5 rounded">{trErr}</div>}

                  <div className="border border-slate-200 rounded overflow-hidden">
                    <div className="px-3 py-2 bg-slate-50 border-b border-slate-200 font-semibold text-slate-700">
                      Transformation History ({transformHist.length} step{transformHist.length === 1 ? "" : "s"})
                    </div>
                    {transformHist.length === 0 ? (
                      <div className="p-4 text-slate-400 text-center">No transformations applied yet. Original uploaded dataset is intact.</div>
                    ) : (
                      <div className="divide-y divide-slate-100">
                        {transformHist.map((st: any) => (
                          <div key={st.step_index} className="px-3 py-2 flex items-center justify-between gap-2">
                            <div>
                              <span className="font-semibold text-[#0F2942]">#{st.step_index} {st.operation}:</span>{" "}
                              <span className="text-slate-700">{st.summary}</span>
                            </div>
                            <span className="text-[10px] text-slate-400 tabular-nums">
                              {st.rows_before} → {st.rows_after} rows
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              )}

              {/* Subtab 5: Priority 1 — Engineer Multi-Dataset Unification & Joining */}
              {subTab === "engineer" && (
                <div className="p-4 space-y-4 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <div className="font-semibold text-[#0F2942] text-sm">Engineer — Multi-Dataset Unification Pipeline</div>
                      <p className="text-slate-600">
                        Select 2–6 disparate datasets (paid media, owned Email/SMS, CRM/POS, demographics). Isaac auto-detects composite keys, date/geo grain mismatches, normalization, and pre-aggregation to prevent metric inflation.
                      </p>
                    </div>
                  </div>

                  {/* Step A: Pick datasets to unify */}
                  <div className="bg-slate-50 border border-slate-200 rounded p-3 space-y-3">
                    <div className="text-[11px] font-semibold uppercase text-slate-500">1. Select Datasets to Unify (Base: {detail.name})</div>
                    <div className="flex flex-wrap gap-2">
                      {datasets.map((d) => {
                        const isBase = d.id === activeDatasetId;
                        const checked = isBase || engSelectedIds.includes(d.id);
                        return (
                          <label
                            key={d.id}
                            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded border cursor-pointer ${
                              checked ? "bg-blue-50 border-blue-400 text-[#0F2942] font-medium" : "bg-white border-slate-200 text-slate-700"
                            }`}
                          >
                            <input
                              type="checkbox"
                              disabled={isBase}
                              checked={checked}
                              onChange={() => {
                                setEngSelectedIds((prev) =>
                                  prev.includes(d.id) ? prev.filter((x) => x !== d.id) : [...prev, d.id]
                                );
                              }}
                            />
                            <span>{d.name}</span>
                            {isBase && <span className="text-[10px] px-1.5 py-0.5 rounded bg-[#0F2942] text-white">Base</span>}
                          </label>
                        );
                      })}
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        value={engGoal}
                        onChange={(e) => setEngGoal(e.target.value)}
                        placeholder="Optional goal hint (e.g. 'Align paid media and email to weekly DMA sales')..."
                        className="flex-1 min-w-[240px] px-2.5 py-1.5 border border-slate-300 rounded bg-white"
                      />
                      <button
                        type="button"
                        disabled={engBusy || engSelectedIds.filter((x) => x !== activeDatasetId).length === 0}
                        onClick={async () => {
                          if (!activeDatasetId) return;
                          setEngBusy(true);
                          setEngErr(null);
                          setEngAudit(null);
                          try {
                            const ids = [activeDatasetId, ...engSelectedIds.filter((x) => x !== activeDatasetId)];
                            const plan = await api.engineerSuggest({
                              dataset_ids: ids,
                              base_dataset_id: activeDatasetId,
                              goal_hint: engGoal || undefined,
                            });
                            setEngSpec(plan);
                            setEngOutputName(`Unified: ${detail.name} (+${plan.steps.length})`);
                          } catch (e: any) {
                            setEngErr(e.message);
                          } finally {
                            setEngBusy(false);
                          }
                        }}
                        className="px-3 py-1.5 bg-[#1D4ED8] text-white font-medium rounded hover:bg-blue-800 disabled:opacity-50"
                      >
                        {engBusy ? "Discovering Keys..." : "AI Auto-Match Keys & Grain"}
                      </button>
                    </div>
                  </div>

                  {engErr && <div className="text-rose-800 bg-rose-50 border border-rose-200 p-2.5 rounded">{engErr}</div>}

                  {/* Step B: Editable Multi-Step Plan */}
                  {engSpec && (
                    <div className="border border-blue-200 rounded-md p-3.5 space-y-3 bg-white">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <div className="font-semibold text-[#0F2942]">
                            2. Review & Refine Unification Steps ({engSpec.steps.length} join step{engSpec.steps.length === 1 ? "" : "s"})
                          </div>
                          <div className="text-[11px] text-slate-600">{engSpec.notes}</div>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="text-[10px] px-2 py-0.5 rounded bg-slate-100 border border-slate-200 text-slate-700">
                            {engSpec.reasoning_mode === "gemini_assisted" ? "Gemini-Assisted Plan" : "Deterministic Key Discovery"}
                          </span>
                          <select
                            value={engSpec.target_date_grain || ""}
                            onChange={(e) => setEngSpec({ ...engSpec, target_date_grain: e.target.value || null })}
                            className="px-2 py-1 border border-slate-300 rounded bg-white text-xs"
                          >
                            <option value="">Date Grain: Keep Native</option>
                            <option value="day">Align to Daily</option>
                            <option value="week">Align to Weekly</option>
                            <option value="month">Align to Monthly</option>
                            <option value="quarter">Align to Quarterly</option>
                          </select>
                        </div>
                      </div>

                      <div className="space-y-2.5">
                        {engSpec.steps.map((st: any, idx: number) => (
                          <div key={idx} className="p-3 rounded border border-slate-200 bg-slate-50/70 space-y-2">
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-semibold text-[#0F2942]">
                                Step {st.step_index}: Join → {st.right_dataset_name}
                              </span>
                              <span className="text-[11px] text-slate-500">{st.rationale}</span>
                            </div>
                            <div className="grid grid-cols-1 md:grid-cols-6 gap-2">
                              <div>
                                <label className="block text-[10px] text-slate-500 mb-0.5">Left Key(s) (comma-sep)</label>
                                <input
                                  value={(st.left_keys || []).join(", ")}
                                  onChange={(e) => {
                                    const next = [...engSpec.steps];
                                    next[idx] = { ...st, left_keys: e.target.value.split(",").map((x) => x.trim()).filter(Boolean) };
                                    setEngSpec({ ...engSpec, steps: next });
                                  }}
                                  className="w-full px-2 py-1 border border-slate-300 rounded bg-white font-mono text-[11px]"
                                />
                              </div>
                              <div>
                                <label className="block text-[10px] text-slate-500 mb-0.5">Right Key(s) (comma-sep)</label>
                                <input
                                  value={(st.right_keys || []).join(", ")}
                                  onChange={(e) => {
                                    const next = [...engSpec.steps];
                                    next[idx] = { ...st, right_keys: e.target.value.split(",").map((x) => x.trim()).filter(Boolean) };
                                    setEngSpec({ ...engSpec, steps: next });
                                  }}
                                  className="w-full px-2 py-1 border border-slate-300 rounded bg-white font-mono text-[11px]"
                                />
                              </div>
                              <div>
                                <label className="block text-[10px] text-slate-500 mb-0.5">Join Type</label>
                                <select
                                  value={st.join_type || "left"}
                                  onChange={(e) => {
                                    const next = [...engSpec.steps];
                                    next[idx] = { ...st, join_type: e.target.value };
                                    setEngSpec({ ...engSpec, steps: next });
                                  }}
                                  className="w-full px-2 py-1 border border-slate-300 rounded bg-white"
                                >
                                  <option value="left">LEFT</option>
                                  <option value="inner">INNER</option>
                                  <option value="outer">FULL OUTER</option>
                                </select>
                              </div>
                              <div>
                                <label className="block text-[10px] text-slate-500 mb-0.5">Key Normalization</label>
                                <select
                                  value={st.normalize_keys || "lower_strip"}
                                  onChange={(e) => {
                                    const next = [...engSpec.steps];
                                    next[idx] = { ...st, normalize_keys: e.target.value };
                                    setEngSpec({ ...engSpec, steps: next });
                                  }}
                                  className="w-full px-2 py-1 border border-slate-300 rounded bg-white"
                                >
                                  <option value="lower_strip">Case & Trim</option>
                                  <option value="state_to_name">US State Abbr → Name</option>
                                  <option value="alphanumeric">Alphanumeric Only</option>
                                  <option value="none">Exact Match</option>
                                </select>
                              </div>
                              <div>
                                <label className="block text-[10px] text-slate-500 mb-0.5">Column Prefix</label>
                                <input
                                  value={st.column_prefix || ""}
                                  onChange={(e) => {
                                    const next = [...engSpec.steps];
                                    next[idx] = { ...st, column_prefix: e.target.value };
                                    setEngSpec({ ...engSpec, steps: next });
                                  }}
                                  placeholder="e.g. email_"
                                  className="w-full px-2 py-1 border border-slate-300 rounded bg-white font-mono text-[11px]"
                                />
                              </div>
                              <div className="flex items-end pb-1">
                                <label className="inline-flex items-center gap-1.5 text-slate-700">
                                  <input
                                    type="checkbox"
                                    checked={Boolean(st.aggregate_before_join)}
                                    onChange={(e) => {
                                      const next = [...engSpec.steps];
                                      next[idx] = { ...st, aggregate_before_join: e.target.checked };
                                      setEngSpec({ ...engSpec, steps: next });
                                    }}
                                  />
                                  Pre-Aggregate
                                </label>
                              </div>
                            </div>
                          </div>
                        ))}
                      </div>

                      {/* Priority 5: Interactive Visual DAG Node Canvas for Engineer Pipeline */}
                      {(() => {
                        const baseDs = datasets.find((d) => d.id === engSpec.base_dataset_id);
                        const nodes: CanvasNode[] = [
                          {
                            id: "base",
                            label: baseDs?.name || engSpec.base_dataset_id,
                            subtitle: `Base Table · ${engSpec.target_date_grain || "native"} grain`,
                            kind: "source",
                            x: 16,
                            y: 24,
                            meta: { role: "Base Dataset", rows: baseDs?.row_count ?? "—", grain: engSpec.target_date_grain || "native" },
                          },
                        ];
                        const edges: CanvasEdge[] = [];
                        let prevNode = "base";
                        (engSpec.steps || []).forEach((st: any, i: number) => {
                          const rDs = datasets.find((d) => d.id === st.right_dataset_id);
                          const srcId = `src_${i}`;
                          const jId = `join_${i}`;
                          const auditStep = engAudit?.step_audits?.[i];
                          nodes.push({
                            id: srcId,
                            label: rDs?.name || st.right_dataset_id,
                            subtitle: `Right Source · ${st.normalize_keys || "exact"}`,
                            kind: "source",
                            x: 16,
                            y: 112 + i * 86,
                            meta: { keys: (st.right_keys || []).join(", "), prefix: st.column_prefix || "(none)" },
                          });
                          nodes.push({
                            id: jId,
                            label: `Step ${i + 1}: ${(st.join_type || "left").toUpperCase()} JOIN`,
                            subtitle: `${(st.left_keys || []).join("+")} = ${(st.right_keys || []).join("+")}`,
                            kind: auditStep?.has_inflation_risk ? "warning" : "join",
                            x: 245 + i * 215,
                            y: 66 + (i % 2) * 32,
                            meta: {
                              pre_aggregate: st.aggregate_before_join ? "Enabled" : "Disabled",
                              cardinality: auditStep?.cardinality || "Pending Audit",
                              match_rate: auditStep ? `${auditStep.match_rate_pct}%` : "Pending",
                            },
                          });
                          edges.push({ from: prevNode, to: jId, label: i === 0 ? "Base" : `Step ${i}` });
                          edges.push({ from: srcId, to: jId, label: st.aggregate_before_join ? "Pre-Agg" : "Raw" });
                          prevNode = jId;
                        });
                        nodes.push({
                          id: "out",
                          label: engOutputName || "Unified Output Dataset",
                          subtitle: engAudit ? `${engAudit.final_rows?.toLocaleString()} rows · ${engAudit.has_inflation_risk ? "Risk" : "0% Inflation"}` : "Ready to Materialize",
                          kind: engAudit?.has_inflation_risk ? "warning" : "output",
                          x: 245 + (engSpec.steps?.length || 1) * 215,
                          y: 72,
                          meta: {
                            status: engAudit ? (engAudit.has_inflation_risk ? "Inflation Warning" : "Verified Safe") : "Preview Pending",
                          },
                        });
                        edges.push({ from: prevNode, to: "out", label: "Output" });
                        return (
                          <VisualNodeCanvas
                            title="Engineer Visual Node Canvas (DAG)"
                            nodes={nodes}
                            edges={edges}
                            height={Math.max(250, 120 + (engSpec.steps?.length || 1) * 90)}
                          />
                        );
                      })()}

                      <div className="flex flex-wrap items-center gap-2 pt-1">
                        <input
                          value={engOutputName}
                          onChange={(e) => setEngOutputName(e.target.value)}
                          placeholder="Unified dataset name..."
                          className="px-2.5 py-1.5 border border-slate-300 rounded bg-white w-64"
                        />
                        <button
                          type="button"
                          disabled={engBusy}
                          onClick={async () => {
                            setEngBusy(true);
                            setEngErr(null);
                            try {
                              const res = await api.engineerExecute({ spec: engSpec, materialize: false });
                              setEngAudit(res);
                            } catch (e: any) {
                              setEngErr(e.message);
                            } finally {
                              setEngBusy(false);
                            }
                          }}
                          className="px-3 py-1.5 border border-slate-300 rounded bg-white text-slate-800 font-medium hover:bg-slate-50"
                        >
                          Audit & Preview Pipeline
                        </button>
                        <button
                          type="button"
                          disabled={engBusy}
                          onClick={async () => {
                            setEngBusy(true);
                            setEngErr(null);
                            try {
                              const res = await api.engineerExecute({
                                spec: engSpec,
                                materialize: true,
                                output_name: engOutputName || undefined,
                                save_recipe: true,
                                recipe_name: engOutputName || undefined,
                              });
                              setEngAudit(res);
                              await onRefresh();
                              setEngRecipes(await api.listJoinRecipes(projectId));
                              if (res.materialized_dataset) {
                                onSelectDataset(res.materialized_dataset.id);
                                setSubTab("preview");
                              }
                            } catch (e: any) {
                              setEngErr(e.message);
                            } finally {
                              setEngBusy(false);
                            }
                          }}
                          className="px-3 py-1.5 bg-[#0F2942] text-white font-medium rounded hover:bg-slate-800"
                        >
                          Materialize & Save Recipe
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Step C: Pipeline Audit Results */}
                  {engAudit && (
                    <div className="space-y-3 border border-slate-200 rounded-md p-3.5 bg-white">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 tabular-nums">
                        <div className="p-2 bg-slate-50 border border-slate-200 rounded">
                          <div className="text-slate-500">Unified Rows</div>
                          <div className="font-semibold text-[#0F2942]">{engAudit.final_rows.toLocaleString()}</div>
                        </div>
                        <div className="p-2 bg-slate-50 border border-slate-200 rounded">
                          <div className="text-slate-500">Unified Columns</div>
                          <div className="font-semibold text-[#0F2942]">{engAudit.final_columns}</div>
                        </div>
                        <div className="p-2 bg-slate-50 border border-slate-200 rounded">
                          <div className="text-slate-500">Date Grain</div>
                          <div className="font-semibold text-[#0F2942]">{engAudit.target_date_grain || "Native"}</div>
                        </div>
                        <div className="p-2 bg-slate-50 border border-slate-200 rounded">
                          <div className="text-slate-500">Inflation Risk</div>
                          <div className={`font-semibold ${engAudit.has_inflation_risk ? "text-rose-700" : "text-emerald-700"}`}>
                            {engAudit.has_inflation_risk ? "WARNING" : "Safe (0% Inflation)"}
                          </div>
                        </div>
                      </div>
                      <div className="overflow-x-auto border border-slate-200 rounded">
                        <table className="w-full text-xs text-left tabular-nums">
                          <thead className="bg-slate-50 border-b border-slate-200">
                            <tr>
                              <th className="px-2.5 py-1.5">Step</th>
                              <th className="px-2.5 py-1.5">Source</th>
                              <th className="px-2.5 py-1.5">Keys</th>
                              <th className="px-2.5 py-1.5">Cardinality</th>
                              <th className="px-2.5 py-1.5">Match Rate</th>
                              <th className="px-2.5 py-1.5">Rows</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {engAudit.step_audits.map((sa: any) => (
                              <tr key={sa.step_index}>
                                <td className="px-2.5 py-1.5 font-semibold">#{sa.step_index}</td>
                                <td className="px-2.5 py-1.5">{sa.right_dataset_name}</td>
                                <td className="px-2.5 py-1.5 font-mono text-[11px]">{sa.left_keys.join("+")} = {sa.right_keys.join("+")}</td>
                                <td className="px-2.5 py-1.5">{sa.cardinality}</td>
                                <td className="px-2.5 py-1.5">{sa.match_rate_pct}%</td>
                                <td className="px-2.5 py-1.5">{sa.result_rows.toLocaleString()}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {/* Saved Join Recipes */}
                  {engRecipes.length > 0 && (
                    <div className="border border-slate-200 rounded overflow-hidden">
                      <div className="px-3 py-2 bg-slate-50 border-b border-slate-200 font-semibold text-slate-700">
                        Saved Join Recipes ({engRecipes.length})
                      </div>
                      <div className="divide-y divide-slate-100">
                        {engRecipes.map((rec) => (
                          <div key={rec.id} className="px-3 py-2 flex items-center justify-between gap-2">
                            <div>
                              <div className="font-medium text-[#0F2942]">{rec.name}</div>
                              <div className="text-[10px] text-slate-500">{rec.spec?.steps?.length || 0} join step(s) · grain: {rec.spec?.target_date_grain || "native"}</div>
                            </div>
                            <button
                              type="button"
                              onClick={async () => {
                                const r = await api.runJoinRecipe(rec.id, { materialize: true });
                                await onRefresh();
                                if (r.materialized_dataset) {
                                  onSelectDataset(r.materialized_dataset.id);
                                  setSubTab("preview");
                                }
                              }}
                              className="px-2.5 py-1 bg-[#1D4ED8] text-white rounded text-[11px] font-medium hover:bg-blue-800"
                            >
                              Re-run Recipe
                            </button>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Subtab: Priority 3 Connectors Hub */}
              {subTab === "connectors" && (
                <ConnectorsPanel
                  projectId={projectId}
                  onSyncedDataset={async (dsId) => {
                    await onRefresh();
                    onSelectDataset(dsId);
                  }}
                  onOpenEngineer={() => setSubTab("engineer")}
                />
              )}

              {/* Subtab 6: §6.4 Quick 2-Table Audited Join Builder */}
              {subTab === "join" && (
                <div className="p-4 space-y-4">
                  <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs bg-slate-50 p-3 rounded border border-slate-200">
                    <div>
                      <label className="block text-[11px] font-medium text-slate-600 mb-1">Right Dataset</label>
                      <select
                        value={rightDsId}
                        onChange={(e) => setRightDsId(e.target.value)}
                        className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white"
                      >
                        <option value="">Select dataset...</option>
                        {datasets
                          .filter((d) => d.id !== activeDatasetId)
                          .map((d) => (
                            <option key={d.id} value={d.id}>
                              {d.name}
                            </option>
                          ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[11px] font-medium text-slate-600 mb-1">Left Join Key</label>
                      <select value={leftKey} onChange={(e) => setLeftKey(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                        {detail.profile.columns.map((c: any) => (
                          <option key={c.name} value={c.name}>{c.name}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[11px] font-medium text-slate-600 mb-1">Right Join Key</label>
                      <select value={rightKey} onChange={(e) => setRightKey(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                        {(rightDetail?.profile?.columns || []).map((c: any) => (
                          <option key={c.name} value={c.name}>{c.name}</option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="block text-[11px] font-medium text-slate-600 mb-1">Join Type</label>
                      <select value={joinType} onChange={(e) => setJoinType(e.target.value)} className="w-full px-2 py-1.5 border border-slate-300 rounded bg-white">
                        <option value="left">LEFT JOIN</option>
                        <option value="inner">INNER JOIN</option>
                        <option value="outer">FULL OUTER</option>
                      </select>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <label className="inline-flex items-center gap-2 text-slate-700">
                      <input type="checkbox" checked={aggRight} onChange={(e) => setAggRight(e.target.checked)} />
                      Aggregate right dataset by join key before joining (prevents 1:N / N:M metric inflation)
                    </label>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => handleRunJoin(false)}
                        disabled={!rightDsId}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-white border border-slate-300 text-slate-800 font-medium rounded hover:bg-slate-50 disabled:opacity-50"
                      >
                        <GitMerge className="w-3.5 h-3.5" /> Audit & Preview Join
                      </button>
                      <button
                        type="button"
                        onClick={() => handleRunJoin(true)}
                        disabled={!rightDsId}
                        className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#1D4ED8] text-white font-medium rounded hover:bg-blue-800 disabled:opacity-50"
                      >
                        Materialize Joined Dataset
                      </button>
                    </div>
                  </div>

                  {joinError && <div className="text-xs text-rose-700 bg-rose-50 border border-rose-200 p-2 rounded">{joinError}</div>}

                  {joinAudit && (
                    <div className="space-y-3 border-t border-slate-200 pt-3">
                      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs tabular-nums">
                        <div className="p-2 bg-slate-50 border border-slate-200 rounded">
                          <div className="text-slate-500">Cardinality</div>
                          <div className="font-semibold text-[#0F2942]">{joinAudit.cardinality}</div>
                        </div>
                        <div className="p-2 bg-slate-50 border border-slate-200 rounded">
                          <div className="text-slate-500">Match Rate</div>
                          <div className="font-semibold text-[#0F2942]">{joinAudit.match_rate_pct}%</div>
                        </div>
                        <div className="p-2 bg-slate-50 border border-slate-200 rounded">
                          <div className="text-slate-500">Result Rows</div>
                          <div className="font-semibold text-[#0F2942]">{joinAudit.result_rows.toLocaleString()} ({joinAudit.row_delta >= 0 ? "+" : ""}{joinAudit.row_delta.toLocaleString()})</div>
                        </div>
                        <div className="p-2 bg-slate-50 border border-slate-200 rounded">
                          <div className="text-slate-500">Inflation Risk</div>
                          <div className={`font-semibold ${joinAudit.has_inflation_risk ? "text-rose-700" : "text-emerald-700"}`}>
                            {joinAudit.has_inflation_risk ? "WARNING" : "Safe"}
                          </div>
                        </div>
                      </div>

                      {joinAudit.inflation_warnings?.map((w: string, i: number) => (
                        <div key={i} className="flex items-start gap-2 text-xs bg-rose-50 border border-rose-200 text-rose-900 px-3 py-2 rounded">
                          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-600" />
                          <span>{w}</span>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
