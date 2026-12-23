"""Isaac FastAPI Backend — versioned /api/v1 endpoints + static React workspace server."""
from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from adapters.ecosystem import ECOSYSTEM_CATALOG, export_for_common_ground, ingest_common_ground_context
from backend.analytics.dispatcher import execute_registered_method
from backend.analytics.explore_and_discovery import run_auto_explore, run_discovery_engine
from backend.analytics.optimization import default_scenario_template, evaluate_and_optimize_scenario, list_scenarios, save_scenario
from backend.blueprints.service import list_blueprints, run_blueprint, save_analysis_as_blueprint, update_blueprint
from backend.core.config import settings
from backend.core.models import BusinessContext, PermissionGrantCreate, ProjectCreate, utc_now_iso
from backend.core.permissions import permissions
from backend.ingestion.service import (
    audit_and_execute_join,
    get_dataset_detail,
    ingest_dataframe,
    read_uploaded_file,
    update_dataset_mappings,
)
from backend.orchestration.ask_isaac import ask_isaac, get_conversation_messages, list_conversations
from backend.orchestration.llm_provider import llm_client
from backend.registry_engine import registry
from backend.reporting.exporter import (
    build_validation_package,
    export_analysis_csv,
    export_analysis_excel,
    export_analysis_pptx,
    get_analysis_by_id,
)
from backend.semantic.metrics_engine import create_custom_kpi, list_custom_kpis
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


app = FastAPI(
    title="Isaac — Analytics & Decision-Support Platform API",
    version=settings.version,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _expected_session_token() -> str:
    pwd = (settings.access_password or "").strip()
    return hmac.new(settings.session_secret.encode("utf-8"), pwd.encode("utf-8"), hashlib.sha256).hexdigest()


def _is_request_authenticated(request: Request) -> bool:
    if not (settings.access_password and settings.access_password.strip()):
        return True
    expected = _expected_session_token()
    cookie_tok = request.cookies.get("isaac_session", "")
    header_tok = request.headers.get("X-Isaac-Token", "")
    return hmac.compare_digest(cookie_tok, expected) or hmac.compare_digest(header_tok, expected)


@app.middleware("http")
async def access_gate_middleware(request: Request, call_next):
    path = request.url.path
    if (
        settings.access_password
        and settings.access_password.strip()
        and path.startswith("/api/v1/")
        and path not in ("/api/v1/health", "/api/v1/auth/status", "/api/v1/auth/login", "/api/v1/auth/logout")
    ):
        if not _is_request_authenticated(request):
            return JSONResponse(status_code=401, content={"detail": "Authentication required."})
    return await call_next(request)


class LoginReq(BaseModel):
    password: str


@app.get("/api/v1/auth/status")
def auth_status(request: Request) -> dict[str, Any]:
    required = bool(settings.access_password and settings.access_password.strip())
    return {"required": required, "authenticated": _is_request_authenticated(request)}


@app.post("/api/v1/auth/login")
def auth_login(req: LoginReq, response: Response) -> dict[str, Any]:
    pwd = (settings.access_password or "").strip()
    if not pwd:
        return {"authenticated": True, "required": False}
    if not hmac.compare_digest(req.password.strip(), pwd):
        raise HTTPException(status_code=401, detail="Invalid passcode.")
    token = _expected_session_token()
    response.set_cookie(
        key="isaac_session",
        value=token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 7,
    )
    return {"authenticated": True, "required": True, "token": token}


@app.post("/api/v1/auth/logout")
def auth_logout(response: Response) -> dict[str, Any]:
    response.delete_cookie("isaac_session")
    return {"authenticated": False}


# --- Request payloads ---
class MappingUpdateReq(BaseModel):
    mappings: list[dict[str, Any]]
    save_as_org_default: bool = True


class JoinReq(BaseModel):
    left_dataset_id: str
    right_dataset_id: str
    left_keys: list[str]
    right_keys: list[str]
    join_type: str = "left"
    aggregate_right_before_join: bool = False
    materialize: bool = False
    output_name: str | None = None


class CustomKPIReq(BaseModel):
    project_id: str | None = "proj_default"
    metric_id: str
    name: str
    formula: str
    unit: str = ""
    description: str = ""


class RunAnalysisReq(BaseModel):
    dataset_id: str
    method_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class DiscoverReq(BaseModel):
    categories: list[str] | None = None
    autonomous: bool = False


class AskReq(BaseModel):
    project_id: str = "proj_default"
    dataset_id: str
    question: str
    conversation_id: str | None = None


class ScenarioTemplateReq(BaseModel):
    dataset_id: str | None = None
    analysis_id: str | None = None


class ScenarioSaveReq(BaseModel):
    project_id: str = "proj_default"
    dataset_id: str | None = None
    name: str
    spec: dict[str, Any]
    result: dict[str, Any]


class BlueprintFromAnalysisReq(BaseModel):
    analysis_id: str
    name: str
    description: str = ""
    parameter_overrides: dict[str, Any] = Field(default_factory=dict)


class BlueprintUpdateReq(BaseModel):
    name: str | None = None
    description: str | None = None
    default_params: dict[str, Any] | None = None


class BlueprintRunReq(BaseModel):
    dataset_id: str
    param_overrides: dict[str, Any] = Field(default_factory=dict)


class ReportExportReq(BaseModel):
    analysis_ids: list[str]
    title: str = "Isaac Analytical Report"
    audience: str = "Executive"
    commentary: str = ""
    brand_name: str = "Isaac Analytics"


class LLMConfigReq(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    api_key: str | None = None
    ollama_base_url: str = "http://127.0.0.1:11434"


# --- Health & Registries ---
@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.version,
        "registries": registry.summary(),
        "llm_provider": llm_client.get_active_config()["provider"],
        "llm_ready": llm_client.get_active_config()["has_api_key"],
    }


@app.get("/api/v1/registries")
def get_registries() -> dict[str, Any]:
    return {
        "summary": registry.summary(),
        "semantic_concepts": registry.semantic,
        "metrics": registry.metrics,
        "business_questions": registry.business_questions,
        "methodologies": registry.methodologies,
    }


# --- Projects & Business Context ---
@app.get("/api/v1/projects")
def list_projects() -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["business_context"] = json.loads(d.pop("business_context_json"))
        out.append(d)
    return out


@app.post("/api/v1/projects")
def create_project(payload: ProjectCreate) -> dict[str, Any]:
    pid = db.new_id("proj")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO projects (id, name, description, organization_id, client_id, business_context_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pid,
                payload.name,
                payload.description,
                payload.organization_id,
                payload.client_id,
                payload.business_context.model_dump_json(),
                now,
                now,
            ),
        )
        row = conn.execute("SELECT * FROM projects WHERE id = ?", (pid,)).fetchone()
    d = dict(row)
    d["business_context"] = json.loads(d.pop("business_context_json"))
    return d


@app.put("/api/v1/projects/{project_id}/context")
def update_business_context(project_id: str, context: BusinessContext) -> dict[str, Any]:
    now = utc_now_iso()
    with db.connect() as conn:
        row = conn.execute("SELECT id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Project not found.")
        conn.execute(
            "UPDATE projects SET business_context_json = ?, updated_at = ? WHERE id = ?",
            (context.model_dump_json(), now, project_id),
        )
    return {"project_id": project_id, "business_context": context.model_dump()}


@app.post("/api/v1/projects/{project_id}/load-sample")
def load_sample_dataset(project_id: str, sample: str = Query("weekly_media_sales_3yr")) -> dict[str, Any]:
    """Load one of the pre-generated synthetic benchmark datasets into the project."""
    allowed = {
        "weekly_media_sales_3yr": ("3-Year Weekly Media & Sales (MMM Ready)", "weekly_media_sales_3yr.csv"),
        "daily_campaign_50k": ("Daily Campaign Performance (52k Rows + Nov Drop)", "daily_campaign_50k.csv"),
        "dma_market_reference": ("DMA Market Demographics Reference (25 DMAs)", "dma_market_reference.csv"),
    }
    if sample not in allowed:
        raise HTTPException(status_code=400, detail=f"Unknown sample '{sample}'. Choose from: {list(allowed.keys())}")
    label, fname = allowed[sample]
    fpath = settings.sample_data_dir / fname
    if not fpath.exists():
        from sample_data.generate_fixtures import generate_all
        generate_all(settings.sample_data_dir)
    content = fpath.read_bytes()
    df, ext = read_uploaded_file(fname, content)
    return ingest_dataframe(
        project_id=project_id,
        name=label,
        source_filename=fname,
        file_format=ext,
        df=df,
        lineage={"source": "synthetic_benchmark", "sample_id": sample},
    )


# --- Data Ingestion, Profiling, Mapping, Joining ---
@app.post("/api/v1/datasets/upload")
async def upload_dataset(
    project_id: str = Form("proj_default"),
    name: str | None = Form(None),
    file: UploadFile = File(...),
) -> dict[str, Any]:
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_mb} MB limit.")
    df, ext = read_uploaded_file(file.filename or "upload.csv", content)
    ds_name = (name or Path(file.filename or "Dataset").stem).strip()
    return ingest_dataframe(project_id=project_id, name=ds_name, source_filename=file.filename or "upload", file_format=ext, df=df)


@app.get("/api/v1/datasets")
def list_datasets(project_id: str | None = None) -> list[dict[str, Any]]:
    with db.connect() as conn:
        if project_id:
            rows = conn.execute("SELECT * FROM datasets WHERE project_id = ? ORDER BY created_at DESC", (project_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        prof = json.loads(d.pop("profile_json"))
        d["warning_count"] = len(prof.get("quality_warnings", []))
        d["duplicate_rows"] = prof.get("duplicate_rows", 0)
        d["inferred_frequency"] = prof.get("time_profile", {}).get("inferred_frequency")
        d["lineage"] = json.loads(d.pop("lineage_json"))
        out.append(d)
    return out


@app.get("/api/v1/datasets/{dataset_id}")
def dataset_detail(dataset_id: str) -> dict[str, Any]:
    return get_dataset_detail(dataset_id)


@app.get("/api/v1/datasets/{dataset_id}/rows")
def dataset_rows(
    dataset_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    sort_by: str | None = None,
    sort_dir: str = "asc",
    search: str | None = None,
) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    rows, total, columns = parquet_store.query_page(
        ds["parquet_path"], offset=offset, limit=limit, sort_by=sort_by, sort_dir=sort_dir, search=search
    )
    return {"dataset_id": dataset_id, "columns": columns, "rows": rows, "total_rows": total, "offset": offset, "limit": limit}


@app.put("/api/v1/datasets/{dataset_id}/mappings")
def update_mappings(dataset_id: str, req: MappingUpdateReq) -> dict[str, Any]:
    updated = update_dataset_mappings(dataset_id, req.mappings, save_as_org_default=req.save_as_org_default)
    return {"dataset_id": dataset_id, "mappings": updated}


@app.post("/api/v1/datasets/join")
def join_datasets(req: JoinReq) -> dict[str, Any]:
    return audit_and_execute_join(
        left_dataset_id=req.left_dataset_id,
        right_dataset_id=req.right_dataset_id,
        left_keys=req.left_keys,
        right_keys=req.right_keys,
        join_type=req.join_type,
        aggregate_right_before_join=req.aggregate_right_before_join,
        materialize=req.materialize,
        output_name=req.output_name,
    )


@app.delete("/api/v1/datasets/{dataset_id}")
def delete_dataset(dataset_id: str) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    parquet_store.delete_dataset_files(ds["parquet_path"])
    with db.connect() as conn:
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
    return {"deleted": True, "dataset_id": dataset_id}


# --- Custom KPIs ---
@app.get("/api/v1/kpis")
def get_kpis(project_id: str | None = None) -> dict[str, Any]:
    return {"system_kpis": registry.metrics, "custom_kpis": list_custom_kpis(project_id)}


@app.post("/api/v1/kpis")
def add_custom_kpi(req: CustomKPIReq) -> dict[str, Any]:
    return create_custom_kpi(req.project_id, req.metric_id, req.name, req.formula, req.unit, req.description)


# --- Mode 1: Explore & Discovery Engine ---
@app.get("/api/v1/datasets/{dataset_id}/explore")
def explore_dataset(dataset_id: str) -> dict[str, Any]:
    return run_auto_explore(dataset_id)


@app.post("/api/v1/datasets/{dataset_id}/discover")
def discover_dataset(dataset_id: str, req: DiscoverReq) -> dict[str, Any]:
    return run_discovery_engine(dataset_id=dataset_id, categories=req.categories, autonomous=req.autonomous)


# --- Mode 3: Analysis Studio & History ---
@app.post("/api/v1/analytics/run")
def run_analysis(req: RunAnalysisReq) -> dict[str, Any]:
    res = execute_registered_method(dataset_id=req.dataset_id, method_id=req.method_id, params=req.params)
    return res.model_dump()


@app.get("/api/v1/analyses")
def list_analyses(project_id: str | None = None, saved_only: bool = False, limit: int = 100) -> list[dict[str, Any]]:
    with db.connect() as conn:
        clauses = []
        params: list[Any] = []
        if project_id:
            clauses.append("project_id = ?")
            params.append(project_id)
        if saved_only:
            clauses.append("saved = 1")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        rows = conn.execute(
            f"SELECT id, project_id, dataset_id, title, question, category, method_id, classification, status, saved, provenance_hash, created_at FROM analyses {where} ORDER BY created_at DESC LIMIT ?",
            params + [int(limit)],
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/v1/analyses/{analysis_id}")
def get_analysis(analysis_id: str) -> dict[str, Any]:
    return get_analysis_by_id(analysis_id)


@app.post("/api/v1/analyses/{analysis_id}/save")
def save_analysis(analysis_id: str) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute("SELECT id, result_json FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        data = json.loads(row["result_json"])
        data["saved"] = True
        conn.execute("UPDATE analyses SET saved = 1, result_json = ? WHERE id = ?", (json.dumps(data), analysis_id))
    return {"analysis_id": analysis_id, "saved": True}


# --- Mode 2: Ask Isaac ---
@app.post("/api/v1/ask")
def ask_endpoint(req: AskReq) -> dict[str, Any]:
    return ask_isaac(project_id=req.project_id, dataset_id=req.dataset_id, question=req.question, conversation_id=req.conversation_id)


@app.get("/api/v1/conversations")
def get_conversations(project_id: str = "proj_default") -> list[dict[str, Any]]:
    return list_conversations(project_id)


@app.get("/api/v1/conversations/{conversation_id}/messages")
def conversation_messages(conversation_id: str) -> list[dict[str, Any]]:
    return get_conversation_messages(conversation_id)


# --- Scenario Lab ---
@app.post("/api/v1/scenarios/template")
def scenario_template(req: ScenarioTemplateReq) -> dict[str, Any]:
    model_payload = None
    if req.analysis_id:
        res = get_analysis_by_id(req.analysis_id)
        model_payload = res.get("transferable_model")
    return default_scenario_template(dataset_id=req.dataset_id, model_payload=model_payload)


@app.post("/api/v1/scenarios/evaluate")
def scenario_evaluate(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return evaluate_and_optimize_scenario(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v1/scenarios/save")
def scenario_save(req: ScenarioSaveReq) -> dict[str, Any]:
    return save_scenario(req.project_id, req.dataset_id, req.name, req.spec, req.result)


@app.get("/api/v1/scenarios")
def get_scenarios(project_id: str = "proj_default") -> list[dict[str, Any]]:
    return list_scenarios(project_id)


# --- Blueprints ---
@app.get("/api/v1/blueprints")
def get_blueprints(project_id: str | None = None) -> list[dict[str, Any]]:
    return list_blueprints(project_id)


@app.post("/api/v1/blueprints/from-analysis")
def create_blueprint_from_analysis(req: BlueprintFromAnalysisReq) -> dict[str, Any]:
    return save_analysis_as_blueprint(req.analysis_id, req.name, req.description, req.parameter_overrides)


@app.put("/api/v1/blueprints/{blueprint_id}")
def edit_blueprint(blueprint_id: str, req: BlueprintUpdateReq) -> dict[str, Any]:
    return update_blueprint(blueprint_id, req.name, req.description, req.default_params)


@app.post("/api/v1/blueprints/{blueprint_id}/run")
def execute_blueprint(blueprint_id: str, req: BlueprintRunReq) -> dict[str, Any]:
    res = run_blueprint(blueprint_id, req.dataset_id, req.param_overrides)
    return res.model_dump()


# --- Reports, Exports & Validation Handoff ---
@app.post("/api/v1/reports/export/xlsx")
def download_xlsx(req: ReportExportReq) -> Response:
    data = export_analysis_excel(req.analysis_ids, req.title, req.audience, req.commentary)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="isaac_report.xlsx"'},
    )


@app.post("/api/v1/reports/export/pptx")
def download_pptx(req: ReportExportReq) -> Response:
    data = export_analysis_pptx(req.analysis_ids, req.title, req.audience, req.commentary, req.brand_name)
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": 'attachment; filename="isaac_report.pptx"'},
    )


@app.get("/api/v1/analyses/{analysis_id}/export/csv")
def download_csv(analysis_id: str) -> Response:
    data = export_analysis_csv(analysis_id)
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{analysis_id}.csv"'},
    )


@app.get("/api/v1/analyses/{analysis_id}/validation-package")
def validation_package(analysis_id: str) -> JSONResponse:
    pkg = build_validation_package(analysis_id)
    return JSONResponse(
        content=pkg,
        headers={"Content-Disposition": f'attachment; filename="{analysis_id}_validation.json"'},
    )


# --- Permissioned Agency (L0-L5) ---
@app.get("/api/v1/permissions")
def list_permissions(project_id: str | None = None) -> list[dict[str, Any]]:
    return permissions.list_grants(project_id=project_id)


@app.post("/api/v1/permissions")
def upsert_permission(payload: PermissionGrantCreate) -> dict[str, Any]:
    return permissions.upsert_grant(payload)


@app.post("/api/v1/permissions/{grant_id}/revoke")
def revoke_permission(grant_id: str) -> dict[str, Any]:
    return permissions.revoke_grant(grant_id)


@app.get("/api/v1/permissions/audit")
def permission_audit(limit: int = 100) -> list[dict[str, Any]]:
    return permissions.get_audit_log(limit=limit)


# --- Settings & LLM Config ---
@app.get("/api/v1/settings/llm")
def get_llm_settings() -> dict[str, Any]:
    cfg = llm_client.get_active_config()
    return {
        "provider": cfg["provider"],
        "model": cfg["model"],
        "has_api_key": cfg["has_api_key"],
        "ollama_base_url": cfg["ollama_base_url"],
        "allow_raw_rows": cfg["allow_raw_rows"],
    }


@app.put("/api/v1/settings/llm")
def update_llm_settings(req: LLMConfigReq) -> dict[str, Any]:
    existing = db.get_setting("llm_config", {}) or {}
    new_cfg = {
        "provider": req.provider,
        "model": req.model,
        "api_key": req.api_key if (req.api_key is not None and req.api_key.strip() != "") else existing.get("api_key"),
        "ollama_base_url": req.ollama_base_url,
    }
    db.set_setting("llm_config", new_cfg)
    return get_llm_settings()


# --- Ecosystem Adapters (§15) ---
@app.get("/api/v1/adapters")
def list_adapters() -> list[dict[str, Any]]:
    return ECOSYSTEM_CATALOG


@app.get("/api/v1/adapters/common-ground/brief/{project_id}/{analysis_id}")
def common_ground_brief(project_id: str, analysis_id: str) -> dict[str, Any]:
    return export_for_common_ground(project_id, analysis_id)


@app.post("/api/v1/adapters/common-ground/context/{project_id}")
def common_ground_context_ingest(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return ingest_common_ground_context(project_id, payload)


# --- Serve built React frontend in production / unified local mode ---
if settings.frontend_dist_dir.exists():
    assets_dir = settings.frontend_dist_dir / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        candidate = settings.frontend_dist_dir / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(settings.frontend_dist_dir / "index.html"))
