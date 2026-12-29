"""Isaac FastAPI Backend — versioned /api/v1 endpoints with project isolation,
permissioned agency enforcement, data preparation, multi-step blueprints, rich reporting, and static React workspace server."""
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

from adapters.ecosystem import (
    ECOSYSTEM_CATALOG,
    export_for_common_ground,
    export_for_synthetic_usa,
    export_synthetic_usa_1pd_csv,
    get_project_synthetic_usa_denominators,
    ingest_common_ground_context,
    ingest_synthetic_usa_denominators,
    push_to_synthetic_usa,
)
from backend.activation.engine import (
    approve_activation,
    execute_activation,
    list_activation_catalog,
    list_activation_proposals,
    propose_activation,
    propose_activations_from_scenario,
    reject_activation,
    rollback_activation,
)
from backend.analytics.dispatcher import execute_registered_method
from backend.analytics.explore_and_discovery import run_auto_explore, run_discovery_engine
from backend.analytics.optimization import default_scenario_template, evaluate_and_optimize_scenario, list_scenarios, save_scenario
from backend.blueprints.service import (
    compare_blueprint_runs,
    list_blueprint_runs,
    list_blueprints,
    run_blueprint,
    save_analysis_as_blueprint,
    save_conversation_as_blueprint,
    update_blueprint,
)
from backend.connectors.engine import (
    create_connection,
    delete_connection,
    list_connections,
    list_connector_catalog,
    list_sync_runs,
    sync_connection,
    test_connection,
)
from backend.core.auth import require_role, resolve_user_identity
from backend.core.config import settings
from backend.core.models import BusinessContext, PermissionGrantCreate, ProjectCreate, utc_now_iso
from backend.core.permissions import (
    assert_project_access,
    permissions,
    verify_analysis_project,
    verify_conversation_project,
)
from backend.core.scheduler import (
    create_scheduled_job,
    delete_scheduled_job,
    list_scheduled_jobs,
    list_scheduled_runs,
    set_scheduled_job_enabled,
    trigger_scheduled_job,
)
from backend.ingestion.engineer import execute_engineer_pipeline, list_join_recipes, run_join_recipe, save_join_recipe, suggest_join_plan
from backend.ingestion.service import (
    audit_and_execute_join,
    get_dataset_detail,
    ingest_dataframe,
    read_uploaded_file,
    update_dataset_mappings,
)
from backend.ingestion.transforms import apply_dataset_transform, get_transform_history, revert_dataset_transform
from backend.orchestration.ask_isaac import (
    ask_isaac,
    get_conversation_context,
    get_conversation_messages,
    list_conversations,
    reset_conversation_context,
    update_conversation_context,
)
from backend.orchestration.llm_provider import llm_client
from backend.registry_engine import registry
from backend.reporting.exporter import (
    build_validation_package,
    export_analysis_csv,
    export_analysis_excel,
    export_analysis_pptx,
    get_analysis_by_id,
)
from backend.reporting.pdf_exporter import export_analysis_pdf
from backend.semantic.metrics_engine import create_custom_kpi, list_custom_kpis
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


app = FastAPI(
    title="Isaac — Always On Analytics API",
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
    # Enterprise SSO / Google Cloud IAP headers satisfy authentication directly
    ident = resolve_user_identity(request, passcode_authenticated=False)
    if ident.auth_source in ("google_iap", "sso_proxy") and ident.authenticated:
        return True
    if not (settings.access_password and settings.access_password.strip()):
        return True
    expected = _expected_session_token()
    cookie_tok = request.cookies.get("isaac_session", "")
    header_tok = request.headers.get("X-Isaac-Token", "")
    return hmac.compare_digest(cookie_tok, expected) or hmac.compare_digest(header_tok, expected)


def _active_project_id(request: Request, explicit_project_id: str | None = None) -> str | None:
    """Resolve optional project scope from query/body or X-Isaac-Project-Id header for strict isolation."""
    return explicit_project_id or request.headers.get("X-Isaac-Project-Id") or request.query_params.get("project_id")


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
    authed = _is_request_authenticated(request)
    ident = resolve_user_identity(request, passcode_authenticated=authed)
    return {"required": required, "authenticated": authed, "identity": ident.to_dict()}


@app.get("/api/v1/auth/me")
def auth_me(request: Request) -> dict[str, Any]:
    authed = _is_request_authenticated(request)
    ident = resolve_user_identity(request, passcode_authenticated=authed)
    return ident.to_dict()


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


class TransformReq(BaseModel):
    operation: str
    params: dict[str, Any] = Field(default_factory=dict)


class TransformRevertReq(BaseModel):
    to_step_index: int | None = None


class JoinReq(BaseModel):
    left_dataset_id: str
    right_dataset_id: str
    left_keys: list[str]
    right_keys: list[str]
    join_type: str = "left"
    aggregate_right_before_join: bool = False
    materialize: bool = False
    output_name: str | None = None


class EngineerSuggestReq(BaseModel):
    dataset_ids: list[str]
    base_dataset_id: str | None = None
    goal_hint: str | None = None


class EngineerExecuteReq(BaseModel):
    spec: dict[str, Any]
    materialize: bool = False
    output_name: str | None = None
    save_recipe: bool = False
    recipe_name: str | None = None


class EngineerRecipeRunReq(BaseModel):
    dataset_overrides: dict[str, str] = Field(default_factory=dict)
    materialize: bool = True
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
    project_id: str | None = None


class DiscoverReq(BaseModel):
    categories: list[str] | None = None
    autonomous: bool = False


class AskReq(BaseModel):
    project_id: str = "proj_default"
    dataset_id: str
    question: str
    conversation_id: str | None = None


class ContextUpdateReq(BaseModel):
    updates: dict[str, Any] = Field(default_factory=dict)


class ScenarioTemplateReq(BaseModel):
    dataset_id: str | None = None
    analysis_id: str | None = None
    project_id: str | None = None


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


class BlueprintFromConversationReq(BaseModel):
    conversation_id: str
    name: str
    description: str = ""


class BlueprintUpdateReq(BaseModel):
    name: str | None = None
    description: str | None = None
    default_params: dict[str, Any] | None = None
    steps: list[dict[str, Any]] | None = None
    field_remapping: dict[str, str] | None = None


class BlueprintRunReq(BaseModel):
    dataset_id: str
    param_overrides: dict[str, Any] = Field(default_factory=dict)
    field_remapping: dict[str, str] = Field(default_factory=dict)


class ReportExportReq(BaseModel):
    analysis_ids: list[str]
    title: str = "Isaac — Always On Analytics Report"
    audience: str = "Executive"
    commentary: str = ""
    brand_name: str = "Isaac — Always On Analytics"
    primary_hex: str = "0F2942"
    accent_hex: str = "1D4ED8"
    include_methodology_appendix: bool = True
    section_commentaries: dict[str, str] = Field(default_factory=dict)


class LLMConfigReq(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-3.8-flash"
    ollama_base_url: str = "http://127.0.0.1:11434"


# --- Health & Registries ---
@app.get("/api/v1/health")
def health() -> dict[str, Any]:
    cfg = llm_client.get_active_config()
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.version,
        "registries": registry.summary(),
        "llm_provider": cfg["provider"],
        "llm_ready": cfg["has_api_key"],
        "credential_source": cfg["credential_source"],
        "storage": db.get_backend_info(),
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
        "meridian_flagship_omnichannel": ("Meridian Omnichannel Performance (Flagship Showcase)", "meridian_flagship_omnichannel.csv"),
        "meridian_1pd_customers_clv": ("Meridian 1PD Customers & CLV (SyntheticUSA Spine)", "meridian_1pd_customers_clv.csv"),
        "meridian_owned_pos_daily": ("Meridian Daily Store POS (Engineer Join Companion)", "meridian_owned_pos_daily.csv"),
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


def _seed_flagship_showcase_into_project(project_id: str, skip_if_present: bool = False) -> dict[str, Any]:
    """Load the 3 coordinated Meridian Flagship Showcase datasets into a project (idempotent when skip_if_present=True)."""
    specs = [
        ("meridian_flagship_omnichannel", "Meridian Omnichannel Performance (Flagship Showcase)", "meridian_flagship_omnichannel.csv"),
        ("meridian_1pd_customers_clv", "Meridian 1PD Customers & CLV (SyntheticUSA Spine)", "meridian_1pd_customers_clv.csv"),
        ("meridian_owned_pos_daily", "Meridian Daily Store POS (Engineer Join Companion)", "meridian_owned_pos_daily.csv"),
    ]
    with db.connect() as conn:
        existing_rows = conn.execute("SELECT id, name FROM datasets WHERE project_id = ?", (project_id,)).fetchall()
    existing_by_name = {r["name"]: r["id"] for r in existing_rows}

    loaded: list[dict[str, Any]] = []
    primary_id: str | None = None
    for sid, label, fname in specs:
        if skip_if_present and label in existing_by_name:
            if sid == "meridian_flagship_omnichannel":
                primary_id = existing_by_name[label]
            continue
        fpath = settings.sample_data_dir / fname
        if not fpath.exists():
            from sample_data.generate_fixtures import generate_all
            generate_all(settings.sample_data_dir)
        df, ext = read_uploaded_file(fname, fpath.read_bytes())
        ds = ingest_dataframe(
            project_id=project_id,
            name=label,
            source_filename=fname,
            file_format=ext,
            df=df,
            lineage={"source": "flagship_showcase", "sample_id": sid},
        )
        loaded.append(ds)
        if sid == "meridian_flagship_omnichannel":
            primary_id = ds["id"]
    return {"project_id": project_id, "primary_dataset_id": primary_id, "datasets": loaded}


@app.post("/api/v1/projects/{project_id}/load-showcase")
def load_showcase_suite(project_id: str) -> dict[str, Any]:
    """Load (or return existing) Meridian Flagship Showcase Suite across all 3 coordinated datasets."""
    return _seed_flagship_showcase_into_project(project_id, skip_if_present=True)


@app.on_event("startup")
def _auto_seed_flagship_showcase_on_startup() -> None:
    """Ensure the default demo workspace always has the Meridian Flagship Showcase pre-loaded on boot."""
    try:
        _seed_flagship_showcase_into_project("proj_default", skip_if_present=True)
    except Exception:
        pass


# --- Data Ingestion, Profiling, Mapping, Joining, Preparation ---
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
def dataset_detail(dataset_id: str, request: Request) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], _active_project_id(request), f"dataset '{dataset_id}'")
    return ds


@app.get("/api/v1/datasets/{dataset_id}/rows")
def dataset_rows(
    dataset_id: str,
    request: Request,
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    sort_by: str | None = None,
    sort_dir: str = "asc",
    search: str | None = None,
) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], _active_project_id(request), f"dataset '{dataset_id}'")
    rows, total, columns = parquet_store.query_page(
        ds["parquet_path"], offset=offset, limit=limit, sort_by=sort_by, sort_dir=sort_dir, search=search
    )
    return {"dataset_id": dataset_id, "columns": columns, "rows": rows, "total_rows": total, "offset": offset, "limit": limit}


@app.put("/api/v1/datasets/{dataset_id}/mappings")
def update_mappings(dataset_id: str, req: MappingUpdateReq, request: Request) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], _active_project_id(request), f"dataset '{dataset_id}'")
    updated = update_dataset_mappings(dataset_id, req.mappings, save_as_org_default=req.save_as_org_default)
    return {"dataset_id": dataset_id, "mappings": updated}


@app.get("/api/v1/datasets/{dataset_id}/transforms")
def dataset_transform_history(dataset_id: str, request: Request) -> dict[str, Any]:
    return get_transform_history(dataset_id, active_project_id=_active_project_id(request))


@app.post("/api/v1/datasets/{dataset_id}/transforms")
def dataset_apply_transform(dataset_id: str, req: TransformReq, request: Request) -> dict[str, Any]:
    return apply_dataset_transform(dataset_id, req.operation, req.params, active_project_id=_active_project_id(request))


@app.post("/api/v1/datasets/{dataset_id}/transforms/revert")
def dataset_revert_transform(dataset_id: str, req: TransformRevertReq, request: Request) -> dict[str, Any]:
    return revert_dataset_transform(dataset_id, req.to_step_index, active_project_id=_active_project_id(request))


@app.post("/api/v1/datasets/join")
def join_datasets(req: JoinReq, request: Request) -> dict[str, Any]:
    active_proj = _active_project_id(request)
    left_ds = get_dataset_detail(req.left_dataset_id)
    right_ds = get_dataset_detail(req.right_dataset_id)
    assert_project_access(left_ds["project_id"], active_proj, f"left dataset '{req.left_dataset_id}'")
    assert_project_access(right_ds["project_id"], active_proj, f"right dataset '{req.right_dataset_id}'")
    if left_ds["project_id"] != right_ds["project_id"]:
        raise HTTPException(status_code=403, detail="Project isolation violation: cannot join datasets from different projects.")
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
def delete_dataset(dataset_id: str, request: Request) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], _active_project_id(request), f"dataset '{dataset_id}'")
    parquet_store.delete_dataset_files(ds["parquet_path"])
    with db.connect() as conn:
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))
    return {"deleted": True, "dataset_id": dataset_id}


# --- Priority 1: Engineer (Multi-Dataset Unification & Join Recipes) ---
@app.post("/api/v1/engineer/suggest")
def engineer_suggest(req: EngineerSuggestReq, request: Request) -> dict[str, Any]:
    return suggest_join_plan(
        dataset_ids=req.dataset_ids,
        base_dataset_id=req.base_dataset_id,
        goal_hint=req.goal_hint,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/engineer/execute")
def engineer_execute(req: EngineerExecuteReq, request: Request) -> dict[str, Any]:
    return execute_engineer_pipeline(
        spec=req.spec,
        materialize=req.materialize,
        output_name=req.output_name,
        save_recipe=req.save_recipe,
        recipe_name=req.recipe_name,
        active_project_id=_active_project_id(request),
    )


@app.get("/api/v1/engineer/recipes")
def engineer_list_recipes(project_id: str | None = None) -> list[dict[str, Any]]:
    return list_join_recipes(project_id=project_id)


@app.post("/api/v1/engineer/recipes/{recipe_id}/run")
def engineer_run_recipe(recipe_id: str, req: EngineerRecipeRunReq, request: Request) -> dict[str, Any]:
    return run_join_recipe(
        recipe_id=recipe_id,
        dataset_overrides=req.dataset_overrides,
        materialize=req.materialize,
        output_name=req.output_name,
        active_project_id=_active_project_id(request),
    )


# --- Custom KPIs ---
@app.get("/api/v1/kpis")
def get_kpis(project_id: str | None = None) -> dict[str, Any]:
    return {"system_kpis": registry.metrics, "custom_kpis": list_custom_kpis(project_id)}


@app.post("/api/v1/kpis")
def add_custom_kpi(req: CustomKPIReq) -> dict[str, Any]:
    return create_custom_kpi(req.project_id, req.metric_id, req.name, req.formula, req.unit, req.description)


# --- Mode 1: Explore & Discovery Engine ---
@app.get("/api/v1/datasets/{dataset_id}/explore")
def explore_dataset(dataset_id: str, request: Request) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], _active_project_id(request), f"dataset '{dataset_id}'")
    return run_auto_explore(dataset_id)


@app.post("/api/v1/datasets/{dataset_id}/discover")
def discover_dataset(dataset_id: str, req: DiscoverReq, request: Request) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], _active_project_id(request), f"dataset '{dataset_id}'")
    return run_discovery_engine(dataset_id=dataset_id, categories=req.categories, autonomous=req.autonomous)


# --- Mode 3: Analysis Studio & History ---
@app.post("/api/v1/analytics/run")
def run_analysis(req: RunAnalysisReq, request: Request) -> dict[str, Any]:
    active_proj = _active_project_id(request, req.project_id)
    res = execute_registered_method(dataset_id=req.dataset_id, method_id=req.method_id, params=req.params, project_id=active_proj)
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
def get_analysis(analysis_id: str, request: Request) -> dict[str, Any]:
    return get_analysis_by_id(analysis_id, active_project_id=_active_project_id(request))


@app.post("/api/v1/analyses/{analysis_id}/save")
def save_analysis(analysis_id: str, request: Request) -> dict[str, Any]:
    verify_analysis_project(analysis_id, _active_project_id(request))
    with db.connect() as conn:
        row = conn.execute("SELECT id, result_json FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        data = json.loads(row["result_json"])
        data["saved"] = True
        conn.execute("UPDATE analyses SET saved = 1, result_json = ? WHERE id = ?", (json.dumps(data), analysis_id))
    return {"analysis_id": analysis_id, "saved": True}


# --- Mode 2: Ask Isaac & Conversational Memory ---
@app.post("/api/v1/ask")
def ask_endpoint(req: AskReq) -> dict[str, Any]:
    return ask_isaac(project_id=req.project_id, dataset_id=req.dataset_id, question=req.question, conversation_id=req.conversation_id)


@app.get("/api/v1/conversations")
def get_conversations(project_id: str = "proj_default") -> list[dict[str, Any]]:
    return list_conversations(project_id)


@app.get("/api/v1/conversations/{conversation_id}/messages")
def conversation_messages(conversation_id: str, request: Request) -> list[dict[str, Any]]:
    return get_conversation_messages(conversation_id, active_project_id=_active_project_id(request))


@app.get("/api/v1/conversations/{conversation_id}/context")
def conversation_context_get(conversation_id: str, request: Request) -> dict[str, Any]:
    return get_conversation_context(conversation_id, active_project_id=_active_project_id(request))


@app.put("/api/v1/conversations/{conversation_id}/context")
def conversation_context_update(conversation_id: str, req: ContextUpdateReq, request: Request) -> dict[str, Any]:
    return update_conversation_context(conversation_id, req.updates, active_project_id=_active_project_id(request))


@app.delete("/api/v1/conversations/{conversation_id}/context")
def conversation_context_reset(conversation_id: str, request: Request) -> dict[str, Any]:
    return reset_conversation_context(conversation_id, active_project_id=_active_project_id(request))


# --- Scenario Lab ---
@app.post("/api/v1/scenarios/template")
def scenario_template(req: ScenarioTemplateReq, request: Request) -> dict[str, Any]:
    active_proj = _active_project_id(request, req.project_id)
    if req.dataset_id:
        ds = get_dataset_detail(req.dataset_id)
        assert_project_access(ds["project_id"], active_proj, f"dataset '{req.dataset_id}'")
    model_payload = None
    if req.analysis_id:
        res = get_analysis_by_id(req.analysis_id, active_project_id=active_proj)
        model_payload = res.get("transferable_model")
    return default_scenario_template(dataset_id=req.dataset_id, model_payload=model_payload)


@app.post("/api/v1/scenarios/evaluate")
def scenario_evaluate(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        return evaluate_and_optimize_scenario(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v1/scenarios/save")
def scenario_save(req: ScenarioSaveReq, request: Request) -> dict[str, Any]:
    active_proj = _active_project_id(request)
    if active_proj:
        assert_project_access(req.project_id, active_proj, "scenario")
    if req.dataset_id:
        ds = get_dataset_detail(req.dataset_id)
        assert_project_access(ds["project_id"], req.project_id, f"dataset '{req.dataset_id}'")
    return save_scenario(req.project_id, req.dataset_id, req.name, req.spec, req.result)


@app.get("/api/v1/scenarios")
def get_scenarios(project_id: str = "proj_default") -> list[dict[str, Any]]:
    return list_scenarios(project_id)


# --- Blueprints ---
@app.get("/api/v1/blueprints")
def get_blueprints(project_id: str | None = None) -> list[dict[str, Any]]:
    return list_blueprints(project_id)


@app.post("/api/v1/blueprints/from-analysis")
def create_blueprint_from_analysis(req: BlueprintFromAnalysisReq, request: Request) -> dict[str, Any]:
    return save_analysis_as_blueprint(
        req.analysis_id,
        req.name,
        req.description,
        req.parameter_overrides,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/blueprints/from-conversation")
def create_blueprint_from_conversation(req: BlueprintFromConversationReq, request: Request) -> dict[str, Any]:
    return save_conversation_as_blueprint(
        req.conversation_id,
        req.name,
        req.description,
        project_id=_active_project_id(request),
    )


@app.put("/api/v1/blueprints/{blueprint_id}")
def edit_blueprint(blueprint_id: str, req: BlueprintUpdateReq, request: Request) -> dict[str, Any]:
    return update_blueprint(
        blueprint_id,
        req.name,
        req.description,
        req.default_params,
        req.steps,
        req.field_remapping,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/blueprints/{blueprint_id}/run")
def execute_blueprint(blueprint_id: str, req: BlueprintRunReq, request: Request) -> dict[str, Any]:
    res = run_blueprint(
        blueprint_id,
        req.dataset_id,
        req.param_overrides,
        req.field_remapping,
        active_project_id=_active_project_id(request),
    )
    return res.model_dump()


@app.get("/api/v1/blueprints/{blueprint_id}/runs")
def blueprint_runs(blueprint_id: str, request: Request) -> list[dict[str, Any]]:
    return list_blueprint_runs(blueprint_id, active_project_id=_active_project_id(request))


@app.get("/api/v1/blueprints/{blueprint_id}/compare")
def blueprint_compare_runs(blueprint_id: str, run_a: str, run_b: str, request: Request) -> dict[str, Any]:
    return compare_blueprint_runs(blueprint_id, run_a, run_b, active_project_id=_active_project_id(request))


# --- Reports, Exports & Validation Handoff ---
@app.post("/api/v1/reports/export/xlsx")
def download_xlsx(req: ReportExportReq, request: Request) -> Response:
    data = export_analysis_excel(
        req.analysis_ids,
        req.title,
        req.audience,
        req.commentary,
        active_project_id=_active_project_id(request),
        primary_hex=req.primary_hex,
        section_commentaries=req.section_commentaries,
    )
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="isaac_report.xlsx"'},
    )


@app.post("/api/v1/reports/export/pptx")
def download_pptx(req: ReportExportReq, request: Request) -> Response:
    data = export_analysis_pptx(
        req.analysis_ids,
        req.title,
        req.audience,
        req.commentary,
        req.brand_name,
        active_project_id=_active_project_id(request),
        primary_hex=req.primary_hex,
        accent_hex=req.accent_hex,
        include_methodology_appendix=req.include_methodology_appendix,
        section_commentaries=req.section_commentaries,
    )
    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
        headers={"Content-Disposition": 'attachment; filename="isaac_report.pptx"'},
    )


@app.post("/api/v1/reports/export/pdf")
def download_pdf(req: ReportExportReq, request: Request) -> Response:
    data = export_analysis_pdf(
        req.analysis_ids,
        req.title,
        req.audience,
        req.commentary,
        active_project_id=_active_project_id(request),
        primary_hex=req.primary_hex,
        accent_hex=req.accent_hex,
    )
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="isaac_report.pdf"'},
    )


@app.get("/api/v1/analyses/{analysis_id}/export/csv")
def download_csv(analysis_id: str, request: Request) -> Response:
    data = export_analysis_csv(analysis_id, active_project_id=_active_project_id(request))
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{analysis_id}.csv"'},
    )


@app.get("/api/v1/analyses/{analysis_id}/validation-package")
def validation_package(analysis_id: str, request: Request) -> JSONResponse:
    pkg = build_validation_package(analysis_id, active_project_id=_active_project_id(request))
    return JSONResponse(
        content=pkg,
        headers={"Content-Disposition": f'attachment; filename="{analysis_id}_validation.json"'},
    )


# --- Permissioned Agency (L0-L5) ---
@app.get("/api/v1/permissions")
def list_permissions(project_id: str | None = None) -> list[dict[str, Any]]:
    return permissions.list_grants(project_id=project_id)


@app.post("/api/v1/permissions")
def upsert_permission(payload: PermissionGrantCreate, request: Request) -> dict[str, Any]:
    authed = _is_request_authenticated(request)
    ident = resolve_user_identity(request, passcode_authenticated=authed)
    # Honor explicit X-Isaac-Role header or resolved RBAC identity role
    actor_role = request.headers.get("X-Isaac-Role") or ident.role
    return permissions.upsert_grant(
        payload,
        authenticated=authed,
        actor_role=actor_role,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/permissions/{grant_id}/revoke")
def revoke_permission(grant_id: str, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "revoking agency permission grants")
    return permissions.revoke_grant(grant_id, active_project_id=_active_project_id(request))


@app.get("/api/v1/permissions/audit")
def permission_audit(limit: int = 100) -> list[dict[str, Any]]:
    return permissions.get_audit_log(limit=limit)


# --- Priority 5: Permissioned L2-L5 Scheduled Monitoring & Autonomous Discovery ---
class ScheduledJobCreateReq(BaseModel):
    project_id: str = "proj_default"
    dataset_id: str
    name: str = ""
    job_type: str = "kpi_anomaly_monitor"
    schedule_cron: str = "0 8 * * 1"
    config: dict[str, Any] = Field(default_factory=dict)


class ScheduledJobToggleReq(BaseModel):
    enabled: bool


@app.get("/api/v1/schedules")
def schedules_list(request: Request, project_id: str = "proj_default") -> list[dict[str, Any]]:
    return list_scheduled_jobs(project_id, active_project_id=_active_project_id(request))


@app.post("/api/v1/schedules")
def schedules_create(req: ScheduledJobCreateReq, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "creating scheduled L2-L5 autonomous jobs")
    return create_scheduled_job(
        project_id=req.project_id,
        dataset_id=req.dataset_id,
        name=req.name,
        job_type=req.job_type,
        schedule_cron=req.schedule_cron,
        config=req.config,
        created_by=ident.email,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/schedules/{job_id}/toggle")
def schedules_toggle(job_id: str, req: ScheduledJobToggleReq, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "toggling scheduled autonomous jobs")
    return set_scheduled_job_enabled(job_id, req.enabled, active_project_id=_active_project_id(request))


@app.post("/api/v1/schedules/{job_id}/trigger")
def schedules_trigger(job_id: str, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "triggering scheduled L2-L5 autonomous jobs")
    return trigger_scheduled_job(job_id, active_project_id=_active_project_id(request))


@app.delete("/api/v1/schedules/{job_id}")
def schedules_delete(job_id: str, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "deleting scheduled autonomous jobs")
    return delete_scheduled_job(job_id, active_project_id=_active_project_id(request))


@app.get("/api/v1/schedules/runs")
def schedules_runs(request: Request, project_id: str = "proj_default", limit: int = 50) -> list[dict[str, Any]]:
    return list_scheduled_runs(project_id, active_project_id=_active_project_id(request), limit=limit)


# --- Settings & LLM Config (P0 #12: credentials stored exclusively in backend env/secrets, never in SQLite or frontend) ---
@app.get("/api/v1/settings/llm")
def get_llm_settings() -> dict[str, Any]:
    cfg = llm_client.get_active_config()
    return {
        "provider": cfg["provider"],
        "model": cfg["model"],
        "has_api_key": cfg["has_api_key"],
        "credential_source": cfg["credential_source"],
        "ollama_base_url": cfg["ollama_base_url"],
        "allow_raw_rows": cfg["allow_raw_rows"],
    }


@app.get("/api/v1/settings/llm/models")
def get_llm_models() -> dict[str, Any]:
    return {"models": llm_client.list_available_models()}


@app.put("/api/v1/settings/llm")
def update_llm_settings(req: LLMConfigReq) -> dict[str, Any]:
    new_cfg = {
        "provider": req.provider,
        "model": req.model,
        "ollama_base_url": req.ollama_base_url,
    }
    db.set_setting("llm_config", new_cfg)
    return get_llm_settings()


class SyntheticUsaPushReq(BaseModel):
    dataset_id: str
    analysis_id: str | None = None
    target_url: str | None = None


class SyntheticUsaIngestReq(BaseModel):
    source_url: str | None = None
    payload: dict[str, Any] | None = None
    materialize_dataset: bool = True


# --- Ecosystem Adapters (§15 & Priority 2 SyntheticUSA / Common Ground Bridge) ---
@app.get("/api/v1/adapters")
def list_adapters() -> list[dict[str, Any]]:
    return ECOSYSTEM_CATALOG


@app.get("/api/v1/adapters/synthetic-usa/export/{dataset_id}")
def synthetic_usa_export_json(dataset_id: str, request: Request, analysis_id: str | None = None) -> dict[str, Any]:
    return export_for_synthetic_usa(dataset_id, analysis_id=analysis_id, active_project_id=_active_project_id(request))


@app.get("/api/v1/adapters/synthetic-usa/export/{dataset_id}/csv")
def synthetic_usa_export_csv(dataset_id: str, request: Request) -> Response:
    data = export_synthetic_usa_1pd_csv(dataset_id, active_project_id=_active_project_id(request))
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="synthetic_usa_1pd_{dataset_id}.csv"'},
    )


@app.post("/api/v1/adapters/synthetic-usa/push")
def synthetic_usa_push(req: SyntheticUsaPushReq, request: Request) -> dict[str, Any]:
    return push_to_synthetic_usa(
        dataset_id=req.dataset_id,
        analysis_id=req.analysis_id,
        target_url=req.target_url,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/adapters/synthetic-usa/ingest/{project_id}")
def synthetic_usa_ingest(project_id: str, req: SyntheticUsaIngestReq, request: Request) -> dict[str, Any]:
    return ingest_synthetic_usa_denominators(
        project_id=project_id,
        payload=req.payload,
        source_url=req.source_url,
        materialize_dataset=req.materialize_dataset,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/adapters/synthetic-usa/upload/{project_id}")
async def synthetic_usa_upload(
    project_id: str,
    request: Request,
    file: UploadFile = File(...),
    materialize_dataset: bool = Form(True),
) -> dict[str, Any]:
    content = await file.read()
    return ingest_synthetic_usa_denominators(
        project_id=project_id,
        file_bytes=content,
        filename=file.filename or "synthetic_usa_export.parquet",
        materialize_dataset=materialize_dataset,
        active_project_id=_active_project_id(request),
    )


@app.get("/api/v1/adapters/synthetic-usa/denominators/{project_id}")
def synthetic_usa_denominators(project_id: str, request: Request) -> dict[str, Any]:
    assert_project_access(project_id, _active_project_id(request), f"project '{project_id}'")
    return {"project_id": project_id, "denominators": get_project_synthetic_usa_denominators(project_id)}


@app.get("/api/v1/adapters/common-ground/brief/{project_id}/{analysis_id}")
def common_ground_brief(project_id: str, analysis_id: str, request: Request) -> dict[str, Any]:
    assert_project_access(project_id, _active_project_id(request), f"project '{project_id}'")
    verify_analysis_project(analysis_id, project_id)
    return export_for_common_ground(project_id, analysis_id)


@app.post("/api/v1/adapters/common-ground/context/{project_id}")
def common_ground_context_ingest(project_id: str, payload: dict[str, Any], request: Request) -> dict[str, Any]:
    assert_project_access(project_id, _active_project_id(request), f"project '{project_id}'")
    return ingest_common_ground_context(project_id, payload)


# --- Priority 3: Live Ad-Platform, Owned-Channel & Cloud Warehouse Connectors ---
class ConnectionCreateReq(BaseModel):
    project_id: str = "proj_default"
    connector_id: str
    name: str = ""
    mode: str = "sandbox_demo"
    config: dict[str, Any] = Field(default_factory=dict)


class ConnectionSyncReq(BaseModel):
    dataset_name: str | None = None


@app.get("/api/v1/connectors/catalog")
def connectors_catalog(category: str | None = None) -> list[dict[str, Any]]:
    return list_connector_catalog(category=category)


@app.get("/api/v1/connectors/connections")
def connectors_list(request: Request, project_id: str = "proj_default") -> list[dict[str, Any]]:
    return list_connections(project_id, active_project_id=_active_project_id(request))


@app.post("/api/v1/connectors/connections")
def connectors_create(req: ConnectionCreateReq, request: Request) -> dict[str, Any]:
    return create_connection(
        project_id=req.project_id,
        connector_id=req.connector_id,
        name=req.name,
        mode=req.mode,
        config=req.config,
        active_project_id=_active_project_id(request),
    )


@app.delete("/api/v1/connectors/connections/{connection_id}")
def connectors_delete(connection_id: str, request: Request) -> dict[str, Any]:
    return delete_connection(connection_id, active_project_id=_active_project_id(request))


@app.post("/api/v1/connectors/connections/{connection_id}/test")
def connectors_test(connection_id: str, request: Request) -> dict[str, Any]:
    return test_connection(connection_id, active_project_id=_active_project_id(request))


@app.post("/api/v1/connectors/connections/{connection_id}/sync")
def connectors_sync(connection_id: str, req: ConnectionSyncReq | None = None, request: Request = None) -> dict[str, Any]:  # type: ignore[assignment]
    active_proj = _active_project_id(request) if request is not None else None
    return sync_connection(
        connection_id,
        dataset_name_override=(req.dataset_name if req else None),
        active_project_id=active_proj,
    )


@app.get("/api/v1/connectors/runs")
def connectors_runs(request: Request, project_id: str = "proj_default", limit: int = 50) -> list[dict[str, Any]]:
    return list_sync_runs(project_id, active_project_id=_active_project_id(request), limit=limit)


# --- Priority 6: L5 Digital Activation & Investment Execution Hub (16 Platforms) ---
class ActivationProposeReq(BaseModel):
    project_id: str = "proj_default"
    target_id: str
    action_type: str
    title: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)
    execution_mode: str = "dry_run_sandbox"
    source_type: str = "manual"
    source_ref_id: str | None = None
    guardrail_max_pct: float = 25.0


class ActivationFromScenarioReq(BaseModel):
    project_id: str = "proj_default"
    scenario_name: str = "Scenario Lab Allocation"
    scenario_result: dict[str, Any]
    execution_mode: str = "dry_run_sandbox"
    guardrail_max_pct: float = 25.0
    include_bigquery_mart: bool = True
    include_approval_webhook: bool = False


class ActivationApproveReq(BaseModel):
    guardrail_override_reason: str = ""


class ActivationRejectReq(BaseModel):
    reason: str = ""


@app.get("/api/v1/activations/catalog")
def activations_catalog(category: str | None = None) -> list[dict[str, Any]]:
    return list_activation_catalog(category=category)


@app.get("/api/v1/activations/proposals")
def activations_list(request: Request, project_id: str = "proj_default") -> list[dict[str, Any]]:
    return list_activation_proposals(project_id, active_project_id=_active_project_id(request))


@app.post("/api/v1/activations/proposals")
def activations_propose(req: ActivationProposeReq, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "analyst", "proposing L5 activations")
    return propose_activation(
        project_id=req.project_id,
        target_id=req.target_id,
        action_type=req.action_type,
        title=req.title,
        payload=req.payload,
        execution_mode=req.execution_mode,
        source_type=req.source_type,
        source_ref_id=req.source_ref_id,
        guardrail_max_pct=req.guardrail_max_pct,
        proposed_by=ident.email,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/activations/proposals/from-scenario")
def activations_propose_from_scenario(req: ActivationFromScenarioReq, request: Request) -> list[dict[str, Any]]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "analyst", "proposing scenario activations")
    return propose_activations_from_scenario(
        project_id=req.project_id,
        scenario_result=req.scenario_result,
        scenario_name=req.scenario_name,
        execution_mode=req.execution_mode,
        guardrail_max_pct=req.guardrail_max_pct,
        include_bigquery_mart=req.include_bigquery_mart,
        include_approval_webhook=req.include_approval_webhook,
        proposed_by=ident.email,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/activations/proposals/{proposal_id}/approve")
def activations_approve(proposal_id: str, req: ActivationApproveReq, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "approving L5 activations")
    return approve_activation(
        proposal_id,
        approved_by=ident.email,
        guardrail_override_reason=req.guardrail_override_reason,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/activations/proposals/{proposal_id}/reject")
def activations_reject(proposal_id: str, req: ActivationRejectReq, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "rejecting L5 activations")
    return reject_activation(
        proposal_id,
        rejected_by=ident.email,
        reason=req.reason,
        active_project_id=_active_project_id(request),
    )


@app.post("/api/v1/activations/proposals/{proposal_id}/execute")
def activations_execute(proposal_id: str, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "executing L5 activations")
    return execute_activation(proposal_id, active_project_id=_active_project_id(request))


@app.post("/api/v1/activations/proposals/{proposal_id}/rollback")
def activations_rollback(proposal_id: str, request: Request) -> dict[str, Any]:
    ident = resolve_user_identity(request, passcode_authenticated=_is_request_authenticated(request))
    require_role(ident, "director", "rolling back L5 activations")
    return rollback_activation(proposal_id, active_project_id=_active_project_id(request))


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
