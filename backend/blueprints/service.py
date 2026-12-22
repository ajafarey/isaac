"""§12 Blueprints Engine: loads system blueprints, supports Save Analysis, Save as Blueprint, versioning, and re-execution."""
from __future__ import annotations

import json
from typing import Any
import yaml
from fastapi import HTTPException

from backend.analytics.dispatcher import execute_registered_method
from backend.core.config import settings
from backend.core.models import AnalysisResult, utc_now_iso
from backend.storage.database import db


def seed_system_blueprints() -> None:
    lib_path = settings.blueprints_dir / "library.yaml"
    if not lib_path.exists():
        return
    with open(lib_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    now = utc_now_iso()
    with db.connect() as conn:
        for bp in data.get("blueprints", []):
            existing = conn.execute("SELECT id FROM blueprints WHERE id = ?", (bp["id"],)).fetchone()
            if not existing:
                conn.execute(
                    """
                    INSERT INTO blueprints (id, project_id, name, version, category, description, is_system, spec_json, created_at, updated_at)
                    VALUES (?, NULL, ?, 1, ?, ?, 1, ?, ?, ?)
                    """,
                    (bp["id"], bp["name"], bp["category"], bp["description"], json.dumps(bp), now, now),
                )


def list_blueprints(project_id: str | None = None) -> list[dict[str, Any]]:
    seed_system_blueprints()
    with db.connect() as conn:
        if project_id:
            rows = conn.execute(
                "SELECT * FROM blueprints WHERE is_system = 1 OR project_id = ? ORDER BY is_system DESC, updated_at DESC",
                (project_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM blueprints ORDER BY is_system DESC, updated_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["spec"] = json.loads(d.pop("spec_json"))
        out.append(d)
    return out


def save_analysis_as_blueprint(
    analysis_id: str,
    name: str,
    description: str = "",
    parameter_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        result = json.loads(row["result_json"])
        meth = result["methodology"]
        merged_params = {**meth.get("parameters", {}), **(parameter_overrides or {})}
        spec = {
            "method_id": meth["method_id"],
            "default_params": merged_params,
            "source_analysis_id": analysis_id,
            "source_question": result.get("question", ""),
            "required_concepts": [],
        }
        bp_id = db.new_id("bp")
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO blueprints (id, project_id, name, version, category, description, is_system, spec_json, created_at, updated_at)
            VALUES (?, ?, ?, 1, ?, ?, 0, ?, ?, ?)
            """,
            (
                bp_id,
                row["project_id"],
                name,
                row["category"],
                description or f"Saved workflow from '{row['title']}'",
                json.dumps(spec),
                now,
                now,
            ),
        )
        created = conn.execute("SELECT * FROM blueprints WHERE id = ?", (bp_id,)).fetchone()
    d = dict(created)
    d["spec"] = json.loads(d.pop("spec_json"))
    return d


def update_blueprint(blueprint_id: str, name: str | None = None, description: str | None = None, default_params: dict[str, Any] | None = None) -> dict[str, Any]:
    now = utc_now_iso()
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM blueprints WHERE id = ?", (blueprint_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Blueprint not found.")
        spec = json.loads(row["spec_json"])
        if default_params is not None:
            spec["default_params"] = default_params
        new_version = int(row["version"]) + 1
        conn.execute(
            """
            UPDATE blueprints SET name = ?, description = ?, version = ?, spec_json = ?, updated_at = ?
            WHERE id = ?
            """,
            (name or row["name"], description if description is not None else row["description"], new_version, json.dumps(spec), now, blueprint_id),
        )
        updated = conn.execute("SELECT * FROM blueprints WHERE id = ?", (blueprint_id,)).fetchone()
    d = dict(updated)
    d["spec"] = json.loads(d.pop("spec_json"))
    return d


def run_blueprint(blueprint_id: str, dataset_id: str, param_overrides: dict[str, Any] | None = None) -> AnalysisResult:
    seed_system_blueprints()
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM blueprints WHERE id = ?", (blueprint_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Blueprint not found.")
        spec = json.loads(row["spec_json"])
    params = {**spec.get("default_params", {}), **(param_overrides or {})}
    params.setdefault("question", f"Blueprint '{row['name']}': {row['description']}")
    result = execute_registered_method(dataset_id=dataset_id, method_id=spec["method_id"], params=params)
    result.title = f"[{row['name']}] {result.title}"
    return result
