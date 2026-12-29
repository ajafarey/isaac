/** Typed API service layer for Isaac backend (/api/v1/*) */

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) || "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      msg = err.detail || JSON.stringify(err);
    } catch {
      msg = await res.text();
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

async function downloadBlob(path: string, filename: string, init?: RequestInit): Promise<void> {
  const res = await fetch(`${API_BASE}${path}`, init);
  if (!res.ok) {
    throw new Error(`Export failed (${res.status})`);
  }
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export const api = {
  authStatus: () => request<{ required: boolean; authenticated: boolean }>("/api/v1/auth/status"),
  authLogin: (password: string) =>
    request<{ authenticated: boolean; required: boolean; token?: string }>("/api/v1/auth/login", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ password }),
    }),
  authLogout: () => request<any>("/api/v1/auth/logout", { method: "POST" }),
  health: () => request<any>("/api/v1/health"),
  registries: () => request<any>("/api/v1/registries"),

  // Projects & Business Context
  listProjects: () => request<any[]>("/api/v1/projects"),
  createProject: (body: any) =>
    request<any>("/api/v1/projects", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  updateBusinessContext: (projectId: string, ctx: any) =>
    request<any>(`/api/v1/projects/${projectId}/context`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(ctx),
    }),
  loadSample: (projectId: string, sample: string) =>
    request<any>(`/api/v1/projects/${projectId}/load-sample?sample=${encodeURIComponent(sample)}`, {
      method: "POST",
    }),
  loadShowcase: (projectId: string) =>
    request<any>(`/api/v1/projects/${projectId}/load-showcase`, {
      method: "POST",
    }),

  // Datasets, Profiling, Mappings, Transforms & Joins
  listDatasets: (projectId?: string) =>
    request<any[]>(`/api/v1/datasets${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`),
  getDataset: (datasetId: string) => request<any>(`/api/v1/datasets/${datasetId}`),
  getDatasetRows: (
    datasetId: string,
    params: { offset?: number; limit?: number; sort_by?: string; sort_dir?: string; search?: string } = {}
  ) => {
    const q = new URLSearchParams();
    if (params.offset !== undefined) q.set("offset", String(params.offset));
    if (params.limit !== undefined) q.set("limit", String(params.limit));
    if (params.sort_by) q.set("sort_by", params.sort_by);
    if (params.sort_dir) q.set("sort_dir", params.sort_dir);
    if (params.search) q.set("search", params.search);
    return request<any>(`/api/v1/datasets/${datasetId}/rows?${q.toString()}`);
  },
  uploadDataset: async (projectId: string, file: File, name?: string) => {
    const fd = new FormData();
    fd.append("project_id", projectId);
    if (name) fd.append("name", name);
    fd.append("file", file);
    return request<any>("/api/v1/datasets/upload", { method: "POST", body: fd });
  },
  updateMappings: (datasetId: string, mappings: any[], saveAsDefault = true) =>
    request<any>(`/api/v1/datasets/${datasetId}/mappings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mappings, save_as_org_default: saveAsDefault }),
    }),
  getTransformHistory: (datasetId: string) =>
    request<any>(`/api/v1/datasets/${datasetId}/transforms`),
  applyTransform: (datasetId: string, operation: string, params: Record<string, any> = {}) =>
    request<any>(`/api/v1/datasets/${datasetId}/transforms`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ operation, params }),
    }),
  revertTransform: (datasetId: string, toStepIndex?: number | null) =>
    request<any>(`/api/v1/datasets/${datasetId}/transforms/revert`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ to_step_index: toStepIndex ?? null }),
    }),
  joinDatasets: (body: any) =>
    request<any>("/api/v1/datasets/join", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  engineerSuggest: (body: { dataset_ids: string[]; base_dataset_id?: string | null; goal_hint?: string }) =>
    request<any>("/api/v1/engineer/suggest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  engineerExecute: (body: { spec: any; materialize?: boolean; output_name?: string; save_recipe?: boolean; recipe_name?: string }) =>
    request<any>("/api/v1/engineer/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  listJoinRecipes: (projectId?: string) =>
    request<any[]>(`/api/v1/engineer/recipes${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`),
  runJoinRecipe: (recipeId: string, body: any = {}) =>
    request<any>(`/api/v1/engineer/recipes/${recipeId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  deleteDataset: (datasetId: string) =>
    request<any>(`/api/v1/datasets/${datasetId}`, { method: "DELETE" }),

  // Explore & Discovery
  exploreDataset: (datasetId: string) => request<any>(`/api/v1/datasets/${datasetId}/explore`),
  discoverDataset: (datasetId: string, categories?: string[] | null, autonomous = false) =>
    request<any>(`/api/v1/datasets/${datasetId}/discover`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ categories: categories && categories.length ? categories : null, autonomous }),
    }),

  // Analysis Studio & History
  runAnalysis: (datasetId: string, methodId: string, params: Record<string, any> = {}) =>
    request<any>("/api/v1/analytics/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id: datasetId, method_id: methodId, params }),
    }),
  listAnalyses: (projectId?: string, savedOnly = false) => {
    const q = new URLSearchParams();
    if (projectId) q.set("project_id", projectId);
    if (savedOnly) q.set("saved_only", "true");
    return request<any[]>(`/api/v1/analyses?${q.toString()}`);
  },
  getAnalysis: (analysisId: string) => request<any>(`/api/v1/analyses/${analysisId}`),
  saveAnalysis: (analysisId: string) =>
    request<any>(`/api/v1/analyses/${analysisId}/save`, { method: "POST" }),

  // Ask Isaac & Conversational Memory
  askIsaac: (projectId: string, datasetId: string, question: string, conversationId?: string | null) =>
    request<any>("/api/v1/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        project_id: projectId,
        dataset_id: datasetId,
        question,
        conversation_id: conversationId || null,
      }),
    }),
  listConversations: (projectId: string) =>
    request<any[]>(`/api/v1/conversations?project_id=${encodeURIComponent(projectId)}`),
  getConversationMessages: (conversationId: string) =>
    request<any[]>(`/api/v1/conversations/${conversationId}/messages`),
  getConversationContext: (conversationId: string) =>
    request<any>(`/api/v1/conversations/${conversationId}/context`),
  updateConversationContext: (conversationId: string, updates: Record<string, any>) =>
    request<any>(`/api/v1/conversations/${conversationId}/context`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ updates }),
    }),
  resetConversationContext: (conversationId: string) =>
    request<any>(`/api/v1/conversations/${conversationId}/context`, { method: "DELETE" }),

  // Scenario Lab
  getScenarioTemplate: (body: { dataset_id?: string | null; analysis_id?: string | null }) =>
    request<any>("/api/v1/scenarios/template", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  evaluateScenario: (payload: any) =>
    request<any>("/api/v1/scenarios/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  saveScenario: (body: any) =>
    request<any>("/api/v1/scenarios/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  listScenarios: (projectId: string) =>
    request<any[]>(`/api/v1/scenarios?project_id=${encodeURIComponent(projectId)}`),

  // Blueprints (multi-step, edit, remap, runs & comparison)
  listBlueprints: (projectId?: string) =>
    request<any[]>(`/api/v1/blueprints${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`),
  saveAsBlueprint: (body: { analysis_id: string; name: string; description?: string; parameter_overrides?: any }) =>
    request<any>("/api/v1/blueprints/from-analysis", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  saveConversationAsBlueprint: (body: { conversation_id: string; name: string; description?: string }) =>
    request<any>("/api/v1/blueprints/from-conversation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  updateBlueprint: (blueprintId: string, body: any) =>
    request<any>(`/api/v1/blueprints/${blueprintId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  runBlueprint: (blueprintId: string, datasetId: string, paramOverrides: any = {}, fieldRemapping: Record<string, string> = {}) =>
    request<any>(`/api/v1/blueprints/${blueprintId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_id: datasetId, param_overrides: paramOverrides, field_remapping: fieldRemapping }),
    }),
  listBlueprintRuns: (blueprintId: string) =>
    request<any[]>(`/api/v1/blueprints/${blueprintId}/runs`),
  compareBlueprintRuns: (blueprintId: string, runA: string, runB: string) =>
    request<any>(`/api/v1/blueprints/${blueprintId}/compare?run_a=${encodeURIComponent(runA)}&run_b=${encodeURIComponent(runB)}`),

  // Reports & Exports
  exportExcel: (body: any) =>
    downloadBlob("/api/v1/reports/export/xlsx", "isaac_report.xlsx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  exportPptx: (body: any) =>
    downloadBlob("/api/v1/reports/export/pptx", "isaac_report.pptx", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  exportPdf: (body: any) =>
    downloadBlob("/api/v1/reports/export/pdf", "isaac_report.pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  exportCsv: (analysisId: string) =>
    downloadBlob(`/api/v1/analyses/${analysisId}/export/csv`, `${analysisId}.csv`),
  exportValidationPackage: (analysisId: string) =>
    downloadBlob(`/api/v1/analyses/${analysisId}/validation-package`, `${analysisId}_validation.json`),

  // Permissions, KPIs, LLM Settings & Adapters
  listPermissions: (projectId?: string) =>
    request<any[]>(`/api/v1/permissions${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`),
  upsertPermission: (body: any) =>
    request<any>("/api/v1/permissions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  revokePermission: (grantId: string) =>
    request<any>(`/api/v1/permissions/${grantId}/revoke`, { method: "POST" }),
  permissionAudit: () => request<any[]>("/api/v1/permissions/audit"),

  getKpis: (projectId?: string) =>
    request<any>(`/api/v1/kpis${projectId ? `?project_id=${encodeURIComponent(projectId)}` : ""}`),
  createCustomKpi: (body: any) =>
    request<any>("/api/v1/kpis", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  getLlmSettings: () => request<any>("/api/v1/settings/llm"),
  getLlmModels: () => request<{ models: string[] }>("/api/v1/settings/llm/models"),
  updateLlmSettings: (body: any) =>
    request<any>("/api/v1/settings/llm", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  listAdapters: () => request<any[]>("/api/v1/adapters"),
  syntheticUsaExportJson: (datasetId: string, analysisId?: string) =>
    downloadBlob(
      `/api/v1/adapters/synthetic-usa/export/${datasetId}${analysisId ? `?analysis_id=${encodeURIComponent(analysisId)}` : ""}`,
      `synthetic_usa_bridge_${datasetId}.json`
    ),
  syntheticUsaExportCsv: (datasetId: string) =>
    downloadBlob(`/api/v1/adapters/synthetic-usa/export/${datasetId}/csv`, `synthetic_usa_1pd_${datasetId}.csv`),
  syntheticUsaPush: (body: { dataset_id: string; analysis_id?: string; target_url?: string }) =>
    request<any>("/api/v1/adapters/synthetic-usa/push", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  syntheticUsaIngest: (projectId: string, body: { source_url?: string; payload?: any; materialize_dataset?: boolean }) =>
    request<any>(`/api/v1/adapters/synthetic-usa/ingest/${projectId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  syntheticUsaUpload: async (projectId: string, file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("materialize_dataset", "true");
    return request<any>(`/api/v1/adapters/synthetic-usa/upload/${projectId}`, { method: "POST", body: fd });
  },
  syntheticUsaDenominators: (projectId: string) =>
    request<any>(`/api/v1/adapters/synthetic-usa/denominators/${projectId}`),

  // Priority 3: Live Ad-Platform, Owned-Channel & Warehouse Connectors
  listConnectorCatalog: (category?: string) =>
    request<any[]>(`/api/v1/connectors/catalog${category ? `?category=${encodeURIComponent(category)}` : ""}`),
  listConnections: (projectId: string) =>
    request<any[]>(`/api/v1/connectors/connections?project_id=${encodeURIComponent(projectId)}`),
  createConnection: (body: { project_id: string; connector_id: string; name: string; mode: "sandbox_demo" | "live_api"; config?: Record<string, any> }) =>
    request<any>("/api/v1/connectors/connections", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  deleteConnection: (connectionId: string) =>
    request<any>(`/api/v1/connectors/connections/${connectionId}`, { method: "DELETE" }),
  testConnection: (connectionId: string) =>
    request<any>(`/api/v1/connectors/connections/${connectionId}/test`, { method: "POST" }),
  syncConnection: (connectionId: string, datasetName?: string) =>
    request<any>(`/api/v1/connectors/connections/${connectionId}/sync`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ dataset_name: datasetName || null }),
    }),
  listConnectorRuns: (projectId: string) =>
    request<any[]>(`/api/v1/connectors/runs?project_id=${encodeURIComponent(projectId)}`),

  // Priority 5: Enterprise Identity (SSO/IAP RBAC) & Permissioned Scheduled Monitors
  authMe: () => request<any>("/api/v1/auth/me"),
  listScheduledJobs: (projectId: string) =>
    request<any[]>(`/api/v1/schedules?project_id=${encodeURIComponent(projectId)}`),
  createScheduledJob: (body: { project_id: string; dataset_id: string; name: string; job_type: string; schedule_cron: string; config?: any }) =>
    request<any>("/api/v1/schedules", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  toggleScheduledJob: (jobId: string, enabled: boolean) =>
    request<any>(`/api/v1/schedules/${jobId}/toggle`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ enabled }),
    }),
  triggerScheduledJob: (jobId: string) =>
    request<any>(`/api/v1/schedules/${jobId}/trigger`, { method: "POST" }),
  deleteScheduledJob: (jobId: string) =>
    request<any>(`/api/v1/schedules/${jobId}`, { method: "DELETE" }),
  listScheduledRuns: (projectId: string) =>
    request<any[]>(`/api/v1/schedules/runs?project_id=${encodeURIComponent(projectId)}`),

  // Priority 6: L5 Digital Activation & Investment Execution Hub (16 Platforms)
  listActivationCatalog: (category?: string) =>
    request<any[]>(`/api/v1/activations/catalog${category ? `?category=${encodeURIComponent(category)}` : ""}`),
  listActivationProposals: (projectId: string) =>
    request<any[]>(`/api/v1/activations/proposals?project_id=${encodeURIComponent(projectId)}`),
  proposeActivation: (body: any) =>
    request<any>("/api/v1/activations/proposals", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  proposeActivationsFromScenario: (body: any) =>
    request<any[]>("/api/v1/activations/proposals/from-scenario", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }),
  approveActivation: (proposalId: string, guardrailOverrideReason = "") =>
    request<any>(`/api/v1/activations/proposals/${proposalId}/approve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ guardrail_override_reason: guardrailOverrideReason }),
    }),
  rejectActivation: (proposalId: string, reason = "") =>
    request<any>(`/api/v1/activations/proposals/${proposalId}/reject`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reason }),
    }),
  executeActivation: (proposalId: string) =>
    request<any>(`/api/v1/activations/proposals/${proposalId}/execute`, { method: "POST" }),
  rollbackActivation: (proposalId: string) =>
    request<any>(`/api/v1/activations/proposals/${proposalId}/rollback`, { method: "POST" }),
};
