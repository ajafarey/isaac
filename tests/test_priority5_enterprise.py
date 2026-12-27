"""Outcome-Based Verification Suite — Priority 5: Enterprise Hardening & Backlog
(WPP SSO/Google IAP RBAC, PostgreSQL Adapter Readiness, Permissioned L2-L5 Scheduler, Native PDF Export)."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend.analytics.dispatcher import execute_registered_method
from backend.api.main import (
    ReportExportReq,
    ScheduledJobCreateReq,
    auth_me,
    download_pdf,
    health,
    schedules_create,
    schedules_list,
    schedules_trigger,
)
from backend.core.auth import require_role, resolve_user_identity
from backend.core.models import AgencyLevel, PermissionGrantCreate, utc_now_iso
from backend.core.permissions import permissions
from backend.core.scheduler import list_scheduled_runs
from backend.ingestion.service import ingest_dataframe
from backend.storage.database import db, translate_sqlite_to_postgres_sql


def _make_request(project_id: str | None = None, extra_headers: dict[str, str] | None = None) -> Request:
    headers = []
    if project_id:
        headers.append((b"x-isaac-project-id", project_id.encode("utf-8")))
    for k, v in (extra_headers or {}).items():
        headers.append((k.lower().encode("utf-8"), v.encode("utf-8")))
    return Request({"type": "http", "method": "POST", "path": "/", "headers": headers})


def _create_temp_project(name: str) -> str:
    pid = db.new_id("proj")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, business_context_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (pid, name, "Priority 5 enterprise test project", "{}", now, now),
        )
    return pid


def test_p5_wpp_sso_iap_identity_and_rbac_enforcement():
    """Verify Google Cloud IAP & WPP SSO proxy identity resolution and RBAC hierarchy enforcement."""
    with patch.dict(
        "os.environ",
        {
            "ISAAC_ADMIN_EMAILS": "admin@wpp.com",
            "ISAAC_DIRECTOR_EMAILS": "director@wpp.com",
            "ISAAC_VIEWER_EMAILS": "viewer@wpp.com",
            "ISAAC_REQUIRE_SSO": "true",
        },
        clear=False,
    ):
        # 1) Google Cloud IAP header strips accounts.google.com: prefix and assigns director role
        req_iap = _make_request(
            extra_headers={
                "X-Goog-Authenticated-User-Email": "accounts.google.com:director@wpp.com",
                "X-Goog-Authenticated-User-Id": "accounts.google.com:123456789",
            }
        )
        me_iap = auth_me(req_iap)
        assert me_iap["email"] == "director@wpp.com"
        assert me_iap["auth_source"] == "google_iap"
        assert me_iap["role"] == "director"
        assert me_iap["authenticated"] is True
        assert me_iap["permissions"]["can_manage_agency_and_schedules"] is True

        # 2) WPP OIDC SSO proxy header for viewer
        req_sso = _make_request(extra_headers={"X-Auth-Request-Email": "viewer@wpp.com"})
        ident_v = resolve_user_identity(req_sso)
        assert ident_v.auth_source == "sso_proxy"
        assert ident_v.role == "viewer"
        with pytest.raises(HTTPException) as exc_v:
            require_role(ident_v, "analyst", "running analyses")
        assert exc_v.value.status_code == 403

        # 3) Missing SSO headers when ISAAC_REQUIRE_SSO=true => unauthenticated
        req_anon = _make_request()
        ident_anon = resolve_user_identity(req_anon)
        assert ident_anon.authenticated is False
        with pytest.raises(HTTPException) as exc_anon:
            require_role(ident_anon, "viewer", "reading data")
        assert exc_anon.value.status_code == 401


def test_p5_postgres_adapter_sql_translation_and_health_telemetry():
    """Verify SQLite->PostgreSQL bind parameter translation preserves string literals & /health reports storage engine."""
    sql = "SELECT * FROM analyses WHERE project_id = ? AND question != 'why?' AND saved = ?"
    pg = translate_sqlite_to_postgres_sql(sql)
    assert pg == "SELECT * FROM analyses WHERE project_id = %s AND question != 'why?' AND saved = %s"

    h = health()
    assert h["storage"]["metadata_backend"] == "sqlite"
    assert h["storage"]["postgres_adapter_ready"] is True


def test_p5_permissioned_l2_l5_scheduler_grant_and_revocation_enforcement():
    """Verify L3 continuous monitoring requires Director RBAC + active L3 grant, fires alerts on anomalies, and halts immediately upon revocation."""
    proj_a = _create_temp_project("P5 Scheduler A")
    proj_b = _create_temp_project("P5 Scheduler B")

    # Create weekly revenue series with a clear injected anomaly spike on week 20
    dates = pd.date_range("2025-01-06", periods=24, freq="W-MON")
    rev = np.full(24, 50_000.0) + np.sin(np.arange(24) / 3.0) * 1_500.0
    rev[19] = 145_000.0  # Strong +6-sigma anomaly
    ds = ingest_dataframe(
        proj_a,
        "P5 Monitored Revenue",
        "monitored.csv",
        "csv",
        pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "revenue": rev}),
    )

    # 1) Analyst role blocked by RBAC (403)
    req_analyst = _make_request(proj_a, {"X-Isaac-User-Email": "analyst@wpp.com", "X-Isaac-User-Role": "analyst"})
    with pytest.raises(HTTPException) as exc_rbac:
        schedules_create(
            ScheduledJobCreateReq(project_id=proj_a, dataset_id=ds["id"], name="Weekly Anomaly Watch", job_type="kpi_anomaly_monitor"),
            request=req_analyst,
        )
    assert exc_rbac.value.status_code == 403

    # 2) Director role WITHOUT L3 grant blocked by PermissionService (403)
    req_dir = _make_request(proj_a, {"X-Isaac-User-Email": "director@wpp.com", "X-Isaac-User-Role": "director"})
    with pytest.raises(HTTPException) as exc_perm:
        schedules_create(
            ScheduledJobCreateReq(project_id=proj_a, dataset_id=ds["id"], name="Weekly Anomaly Watch", job_type="kpi_anomaly_monitor"),
            request=req_dir,
        )
    assert exc_perm.value.status_code == 403

    # 3) Explicitly authorize L3 grant -> schedule creation & trigger SUCCEED and raise alert!
    grant = permissions.upsert_grant(
        PermissionGrantCreate(
            project_id=proj_a,
            agency_level=AgencyLevel.L3,
            capability="kpi_anomaly_monitor",
            enabled=True,
            authorizing_party="VP Analytics",
            scope_description="Weekly KPI anomaly monitoring on P5 Monitored Revenue",
        ),
        authenticated=True,
        actor_role="director",
        active_project_id=proj_a,
    )
    job = schedules_create(
        ScheduledJobCreateReq(project_id=proj_a, dataset_id=ds["id"], name="Weekly Anomaly Watch", job_type="kpi_anomaly_monitor"),
        request=req_dir,
    )
    assert job["agency_level"] == "L3"

    run_res = schedules_trigger(job["id"], request=req_dir)
    assert run_res["status"] == "completed"
    assert len(run_res["alerts"]) >= 1
    assert len(list_scheduled_runs(proj_a, active_project_id=proj_a)) == 1

    # 4) Cross-project isolation (403)
    with pytest.raises(HTTPException) as exc_iso:
        schedules_list(request=_make_request(proj_b), project_id=proj_a)
    assert exc_iso.value.status_code == 403

    # 5) Revoke L3 grant -> next scheduled trigger is IMMEDIATELY BLOCKED (403)!
    permissions.revoke_grant(grant["id"], active_project_id=proj_a)
    with pytest.raises(HTTPException) as exc_rev:
        schedules_trigger(job["id"], request=req_dir)
    assert exc_rev.value.status_code == 403


def test_p5_direct_native_pdf_report_export():
    """Verify pure-Python native PDF 1.4 export produces valid PDF bytes matching computed analysis metrics and enforces project isolation."""
    proj_a = _create_temp_project("P5 PDF A")
    proj_b = _create_temp_project("P5 PDF B")

    df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=14, freq="D").strftime("%Y-%m-%d"),
        "channel": ["CTV", "Paid Search"] * 7,
        "spend": [1000.0, 500.0] * 7,
        "revenue": [4200.0, 2600.0] * 7,
    })
    ds = ingest_dataframe(proj_a, "P5 PDF Revenue", "pdf_rev.csv", "csv", df)
    anl = execute_registered_method(ds["id"], "descriptive_summary", {})

    resp = download_pdf(
        ReportExportReq(
            analysis_ids=[anl.analysis_id],
            title="Q4 Executive Marketing Performance Brief",
            audience="Executive",
            commentary="Verified directly from Isaac computational engine.",
        ),
        request=_make_request(proj_a),
    )
    assert resp.media_type == "application/pdf"
    pdf_bytes = resp.body
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf_bytes
    assert b"Q4 Executive Marketing Performance Brief" in pdf_bytes
    assert b"Isaac -- Always On Analytics" in pdf_bytes
    assert anl.methodology.provenance_hash[:12].encode("ascii") in pdf_bytes

    # Cross-project isolation on PDF export (403)
    with pytest.raises(HTTPException) as exc_pdf:
        download_pdf(ReportExportReq(analysis_ids=[anl.analysis_id]), request=_make_request(proj_b))
    assert exc_pdf.value.status_code == 403
