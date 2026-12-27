"""Priority 5 — Permissioned L2-L5 Scheduled Monitoring & Autonomous Discovery Runner.
Every schedule creation and execution is strictly gated by backend PermissionService grants
(L2-L5 disabled by default; revoking or expiring a grant immediately blocks the next run)."""
from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException

from backend.analytics.dispatcher import execute_registered_method
from backend.analytics.explore_and_discovery import run_discovery_engine
from backend.core.models import AgencyLevel, utc_now_iso
from backend.core.permissions import assert_project_access, permissions
from backend.ingestion.service import get_dataset_detail
from backend.storage.database import db


SUPPORTED_JOB_TYPES: dict[str, AgencyLevel] = {
    "autonomous_discovery": AgencyLevel.L2,
    "kpi_anomaly_monitor": AgencyLevel.L3,
    "intervention_advisor": AgencyLevel.L4,
    "external_action_hook": AgencyLevel.L5,
}


def create_scheduled_job(
    project_id: str,
    dataset_id: str,
    name: str,
    job_type: str = "kpi_anomaly_monitor",
    schedule_cron: str = "0 8 * * 1",
    config: dict[str, Any] | None = None,
    created_by: str = "local_user",
    active_project_id: str | None = None,
) -> dict[str, Any]:
    assert_project_access(project_id, active_project_id, f"project '{project_id}'")
    if job_type not in SUPPORTED_JOB_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported job_type '{job_type}'. Valid types: {sorted(SUPPORTED_JOB_TYPES.keys())}",
        )
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], project_id, f"dataset '{dataset_id}'")

    req_level = SUPPORTED_JOB_TYPES[job_type]
    # Enforce elevated permission grant BEFORE allowing schedule creation!
    permissions.check_permission(
        agency_level=req_level,
        capability=job_type,
        project_id=project_id,
        dataset_id=dataset_id,
        enforce=True,
    )

    job_id = db.new_id("sched")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO scheduled_jobs (
                id, project_id, dataset_id, name, job_type, agency_level,
                schedule_cron, enabled, config_json, created_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
            """,
            (
                job_id,
                project_id,
                dataset_id,
                name.strip() or f"{job_type} ({ds['name']})",
                job_type,
                req_level.value,
                schedule_cron.strip() or "0 8 * * 1",
                json.dumps(config or {}),
                created_by,
                now,
                now,
            ),
        )
    return get_scheduled_job(job_id, active_project_id=project_id)


def get_scheduled_job(job_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM scheduled_jobs WHERE id = ?", (job_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Scheduled job '{job_id}' not found.")
    d = dict(row)
    assert_project_access(d["project_id"], active_project_id, f"scheduled job '{job_id}'")
    d["enabled"] = bool(d["enabled"])
    d["config"] = json.loads(d.pop("config_json") or "{}")
    return d


def list_scheduled_jobs(project_id: str, active_project_id: str | None = None) -> list[dict[str, Any]]:
    assert_project_access(project_id, active_project_id, f"project '{project_id}'")
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM scheduled_jobs WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["enabled"] = bool(d["enabled"])
        d["config"] = json.loads(d.pop("config_json") or "{}")
        out.append(d)
    return out


def set_scheduled_job_enabled(job_id: str, enabled: bool, active_project_id: str | None = None) -> dict[str, Any]:
    job = get_scheduled_job(job_id, active_project_id=active_project_id)
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            "UPDATE scheduled_jobs SET enabled = ?, updated_at = ? WHERE id = ?",
            (1 if enabled else 0, now, job_id),
        )
    return get_scheduled_job(job_id, active_project_id=job["project_id"])


def delete_scheduled_job(job_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    job = get_scheduled_job(job_id, active_project_id=active_project_id)
    with db.connect() as conn:
        conn.execute("DELETE FROM scheduled_jobs WHERE id = ?", (job_id,))
    return {"deleted": True, "job_id": job_id, "project_id": job["project_id"]}


def list_scheduled_runs(project_id: str, active_project_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    assert_project_access(project_id, active_project_id, f"project '{project_id}'")
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM scheduled_job_runs WHERE project_id = ? ORDER BY started_at DESC LIMIT ?",
            (project_id, limit),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["alerts"] = json.loads(d.pop("alerts_json") or "[]")
        out.append(d)
    return out


def trigger_scheduled_job(job_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    """Re-verify live L2-L5 permission grant at execution time (revocation immediately blocks execution!)."""
    job = get_scheduled_job(job_id, active_project_id=active_project_id)
    if not job["enabled"]:
        raise HTTPException(status_code=400, detail=f"Scheduled job '{job_id}' is currently paused.")

    req_level = AgencyLevel(job["agency_level"])
    # Live re-check of active, non-revoked, non-expired grant!
    permissions.check_permission(
        agency_level=req_level,
        capability=job["job_type"],
        project_id=job["project_id"],
        dataset_id=job["dataset_id"],
        enforce=True,
    )

    started_at = utc_now_iso()
    run_id = db.new_id("srun")
    alerts: list[dict[str, Any]] = []
    analysis_id: str | None = None
    summary = ""

    if job["job_type"] == "autonomous_discovery":
        disc = run_discovery_engine(
            job["dataset_id"],
            categories=job["config"].get("categories"),
            autonomous=True,
        )
        top_findings = disc.get("discoveries", [])[:5]
        summary = f"L2 Autonomous Discovery scanned dataset and ranked {len(disc.get('discoveries', []))} findings."
        for f in top_findings:
            if float(f.get("score", 0)) >= float(job["config"].get("min_score", 60)):
                alerts.append({
                    "severity": "info",
                    "category": f.get("category"),
                    "title": f.get("title"),
                    "score": f.get("score"),
                })
    elif job["job_type"] == "kpi_anomaly_monitor":
        res = execute_registered_method(job["dataset_id"], "anomaly_detection", job["config"])
        analysis_id = res.analysis_id
        anom_cnt = int(res.evidence_facts["anomaly_count"].value) if "anomaly_count" in res.evidence_facts else 0
        summary = f"L3 Continuous Monitor scanned for anomalies: {anom_cnt} anomalous periods detected."
        if anom_cnt > 0:
            alerts.append({
                "severity": "warning",
                "category": "kpi_anomaly",
                "title": f"{anom_cnt} statistically significant anomalies detected in {res.methodology.dataset_name}",
                "analysis_id": analysis_id,
            })
    elif job["job_type"] == "intervention_advisor":
        res = execute_registered_method(job["dataset_id"], "kpi_driver_decomposition", job["config"])
        analysis_id = res.analysis_id
        summary = f"L4 Autonomous Intervention Advisor completed: {res.executive_summary[:220]}"
        for act in res.recommended_actions[:3]:
            alerts.append({
                "severity": "action",
                "category": "intervention_recommendation",
                "title": act.get("action", "Review KPI driver shift"),
                "priority": act.get("priority", "Medium"),
            })
    else:
        summary = "L5 Authorized External Action dry-run audit recorded (no external ad spend mutated without webhook target)."
        alerts.append({"severity": "info", "category": "l5_audit", "title": "L5 authorization verified and audited."})

    completed_at = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO scheduled_job_runs (
                id, job_id, project_id, agency_level, status, analysis_id,
                summary, alerts_json, started_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                job_id,
                job["project_id"],
                job["agency_level"],
                "completed",
                analysis_id,
                summary,
                json.dumps(alerts),
                started_at,
                completed_at,
            ),
        )
        conn.execute(
            "UPDATE scheduled_jobs SET last_run_at = ?, last_status = 'completed', updated_at = ? WHERE id = ?",
            (completed_at, completed_at, job_id),
        )

    return {
        "run_id": run_id,
        "job_id": job_id,
        "agency_level": job["agency_level"],
        "status": "completed",
        "analysis_id": analysis_id,
        "summary": summary,
        "alerts": alerts,
        "completed_at": completed_at,
    }
