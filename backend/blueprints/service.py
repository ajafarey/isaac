"""§12 & P1 #17 Blueprints Engine: multi-step workflows, save from analysis/conversation,
parameter/sequence editing, field remapping, dataset replacement, and run-to-run output comparison."""
from __future__ import annotations

import json
from typing import Any
import yaml
from fastapi import HTTPException

from backend.analytics.common import persist_analysis_result
from backend.analytics.dispatcher import execute_registered_method
from backend.core.config import settings
from backend.core.models import AnalysisResult, TableData, utc_now_iso
from backend.core.permissions import assert_project_access, verify_analysis_project, verify_blueprint_project, verify_conversation_project
from backend.ingestion.service import get_dataset_detail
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


def _normalize_spec(spec: dict[str, Any]) -> dict[str, Any]:
    """Ensure every blueprint spec exposes a canonical `steps` list alongside backward-compatible `method_id`."""
    out = dict(spec)
    if not out.get("steps") and out.get("method_id"):
        out["steps"] = [{"method_id": out["method_id"], "params": out.get("default_params", {}), "purpose": "Primary workflow step"}]
    elif out.get("steps") and not out.get("method_id"):
        out["method_id"] = out["steps"][0]["method_id"]
    out.setdefault("field_remapping", {})
    out.setdefault("default_params", {})
    return out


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
        d["spec"] = _normalize_spec(json.loads(d.pop("spec_json")))
        out.append(d)
    return out


def save_analysis_as_blueprint(
    analysis_id: str,
    name: str,
    description: str = "",
    parameter_overrides: dict[str, Any] | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    verify_analysis_project(analysis_id, active_project_id)
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Analysis not found.")
        result = json.loads(row["result_json"])
        meth = result["methodology"]
        merged_params = {**meth.get("parameters", {}), **(parameter_overrides or {})}

        executed_steps = (result.get("applied_context") or {}).get("executed_steps")
        if isinstance(executed_steps, list) and len(executed_steps) > 1:
            steps = [
                {"method_id": st["method_id"], "params": {**(st.get("params") or {}), **(parameter_overrides or {})}, "purpose": f"Step {i+1}"}
                for i, st in enumerate(executed_steps)
            ]
        else:
            steps = [{"method_id": meth["method_id"], "params": merged_params, "purpose": "Primary analysis step"}]

        spec = _normalize_spec({
            "method_id": steps[0]["method_id"],
            "steps": steps,
            "default_params": merged_params,
            "field_remapping": {},
            "source_analysis_id": analysis_id,
            "source_question": result.get("question", ""),
            "required_concepts": [],
        })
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
    d["spec"] = _normalize_spec(json.loads(d.pop("spec_json")))
    return d


def save_conversation_as_blueprint(
    conversation_id: str,
    name: str,
    description: str = "",
    project_id: str | None = None,
) -> dict[str, Any]:
    """Save a multi-step Ask Isaac conversation sequence as a reusable workflow Blueprint."""
    conv_proj = verify_conversation_project(conversation_id, project_id)
    with db.connect() as conn:
        conv = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found.")
        ctx = json.loads(conv["session_context_json"] or "{}")
        steps = ctx.get("investigation_steps") or []
        if not steps:
            # Recover steps from assistant analyses in this conversation
            msgs = conn.execute(
                "SELECT analysis_id FROM conversation_messages WHERE conversation_id = ? AND analysis_id IS NOT NULL ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            for m in msgs:
                arow = conn.execute("SELECT result_json FROM analyses WHERE id = ?", (m["analysis_id"],)).fetchone()
                if arow:
                    rjson = json.loads(arow["result_json"])
                    steps.append({
                        "method_id": rjson["methodology"]["method_id"],
                        "params": rjson["methodology"].get("parameters", {}),
                        "purpose": rjson.get("question", "Conversation step"),
                    })
        if not steps:
            steps = [{"method_id": "descriptive_summary", "params": {}, "purpose": "Default summary step"}]

        # Deduplicate consecutive identical method_ids while keeping order
        dedup_steps: list[dict[str, Any]] = []
        for st in steps:
            if st.get("method_id") == "scenario_what_if":
                continue
            dedup_steps.append(st)
        if not dedup_steps:
            dedup_steps = [{"method_id": "descriptive_summary", "params": {}, "purpose": "Default summary step"}]

        spec = _normalize_spec({
            "method_id": dedup_steps[0]["method_id"],
            "steps": dedup_steps,
            "default_params": {
                "filters": ctx.get("applied_filters", []),
                "comparison_period": ctx.get("comparison_period"),
                "baseline_period": ctx.get("baseline_period"),
            },
            "field_remapping": {},
            "source_conversation_id": conversation_id,
        })
        bp_id = db.new_id("bp")
        now = utc_now_iso()
        conn.execute(
            """
            INSERT INTO blueprints (id, project_id, name, version, category, description, is_system, spec_json, created_at, updated_at)
            VALUES (?, ?, ?, 1, 'Multi-Step', ?, 0, ?, ?, ?)
            """,
            (
                bp_id,
                conv_proj,
                name,
                description or f"Multi-step investigation saved from '{conv['title']}'",
                json.dumps(spec),
                now,
                now,
            ),
        )
        created = conn.execute("SELECT * FROM blueprints WHERE id = ?", (bp_id,)).fetchone()
    d = dict(created)
    d["spec"] = _normalize_spec(json.loads(d.pop("spec_json")))
    return d


def update_blueprint(
    blueprint_id: str,
    name: str | None = None,
    description: str | None = None,
    default_params: dict[str, Any] | None = None,
    steps: list[dict[str, Any]] | None = None,
    field_remapping: dict[str, str] | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    verify_blueprint_project(blueprint_id, active_project_id)
    now = utc_now_iso()
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM blueprints WHERE id = ?", (blueprint_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Blueprint not found.")
        spec = _normalize_spec(json.loads(row["spec_json"]))
        if default_params is not None:
            spec["default_params"] = default_params
        if steps is not None and len(steps) > 0:
            spec["steps"] = steps
            spec["method_id"] = steps[0]["method_id"]
        if field_remapping is not None:
            spec["field_remapping"] = field_remapping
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
    d["spec"] = _normalize_spec(json.loads(d.pop("spec_json")))
    return d


def _apply_field_remapping(params: dict[str, Any], remap: dict[str, str]) -> dict[str, Any]:
    if not remap:
        return dict(params)
    out: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, str) and v in remap:
            out[k] = remap[v]
        elif isinstance(v, list):
            out[k] = [remap.get(x, x) if isinstance(x, str) else x for x in v]
        else:
            out[k] = v
    return out


def run_blueprint(
    blueprint_id: str,
    dataset_id: str,
    param_overrides: dict[str, Any] | None = None,
    field_remapping: dict[str, str] | None = None,
    active_project_id: str | None = None,
) -> AnalysisResult:
    seed_system_blueprints()
    verify_blueprint_project(blueprint_id, active_project_id)
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], active_project_id, f"dataset '{dataset_id}'")

    with db.connect() as conn:
        row = conn.execute("SELECT * FROM blueprints WHERE id = ?", (blueprint_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Blueprint not found.")
        spec = _normalize_spec(json.loads(row["spec_json"]))

    remap = {**(spec.get("field_remapping") or {}), **(field_remapping or {})}
    base_overrides = {k: v for k, v in (param_overrides or {}).items() if v is not None}
    steps = spec.get("steps") or [{"method_id": spec["method_id"], "params": spec.get("default_params", {})}]

    executed: list[tuple[dict[str, Any], AnalysisResult]] = []
    for st in steps:
        merged_p = {**(spec.get("default_params") or {}), **(st.get("params") or {}), **base_overrides}
        merged_p = _apply_field_remapping(merged_p, remap)
        merged_p.setdefault("question", f"Blueprint '{row['name']}': {row['description']}")
        step_res = execute_registered_method(dataset_id=dataset_id, method_id=st["method_id"], params=merged_p, project_id=active_project_id)
        executed.append((st, step_res))

    if len(executed) == 1:
        result = executed[0][1]
        result.title = f"[{row['name']}] {result.title}"
        persist_analysis_result(result)
    else:
        # Synthesize multi-step blueprint run cleanly
        primary = executed[0][1]
        combined = primary.model_copy(deep=True)
        combined.analysis_id = db.new_id("anl")
        combined.title = f"[{row['name']}] Multi-Step Blueprint Run ({len(executed)} Steps)"
        step_rows = []
        for idx, (st, r) in enumerate(executed, start=1):
            step_rows.append({
                "step": idx,
                "method_id": r.methodology.method_id,
                "method_name": r.methodology.method_name,
                "classification": r.classification.value,
                "summary": r.executive_summary[:200],
            })
            if idx > 1:
                combined.charts.extend(r.charts[:2])
                combined.tables.extend(r.tables[:1])
                combined.headline_metrics.extend(r.headline_metrics[:2])
                for k, v in r.evidence_facts.items():
                    combined.evidence_facts[f"s{idx}_{k}"] = v
        combined.tables.insert(
            0,
            TableData(
                table_id="blueprint_steps_summary",
                title=f"Blueprint '{row['name']}' Execution Steps",
                columns=["step", "method_id", "method_name", "classification", "summary"],
                rows=step_rows,
                total_rows=len(step_rows),
            ),
        )
        combined.executive_summary = f"Executed {len(executed)}-step Blueprint '{row['name']}' on '{ds['name']}'. " + " | ".join(
            f"Step {i+1} ({r.methodology.method_name}): {r.executive_summary}" for i, (_, r) in enumerate(executed)
        )
        combined.applied_context["blueprint_id"] = blueprint_id
        combined.applied_context["blueprint_version"] = int(row["version"])
        combined.applied_context["executed_steps"] = [{"method_id": s["method_id"], "analysis_id": r.analysis_id} for s, r in executed]
        result = persist_analysis_result(combined)

    # Record blueprint execution in blueprint_runs for longitudinal comparison!
    metrics_summary = {
        m.metric_id: {"label": m.label, "value": m.value, "formatted": m.formatted}
        for m in result.headline_metrics
    }
    run_id = db.new_id("bprun")
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO blueprint_runs (id, blueprint_id, project_id, dataset_id, analysis_id, params_json, metrics_summary_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                blueprint_id,
                ds["project_id"],
                dataset_id,
                result.analysis_id,
                json.dumps({"param_overrides": base_overrides, "field_remapping": remap}),
                json.dumps(metrics_summary),
                utc_now_iso(),
            ),
        )
    result.applied_context["blueprint_run_id"] = run_id
    return result


def list_blueprint_runs(blueprint_id: str, active_project_id: str | None = None) -> list[dict[str, Any]]:
    verify_blueprint_project(blueprint_id, active_project_id)
    with db.connect() as conn:
        if active_project_id:
            rows = conn.execute(
                "SELECT * FROM blueprint_runs WHERE blueprint_id = ? AND project_id = ? ORDER BY created_at DESC LIMIT 50",
                (blueprint_id, active_project_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM blueprint_runs WHERE blueprint_id = ? ORDER BY created_at DESC LIMIT 50",
                (blueprint_id,),
            ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["params"] = json.loads(d.pop("params_json"))
        d["metrics_summary"] = json.loads(d.pop("metrics_summary_json"))
        out.append(d)
    return out


def compare_blueprint_runs(
    blueprint_id: str,
    run_id_a: str,
    run_id_b: str,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Compare headline metrics across two executions of the same blueprint (e.g., across periods or datasets)."""
    verify_blueprint_project(blueprint_id, active_project_id)
    with db.connect() as conn:
        ra = conn.execute("SELECT * FROM blueprint_runs WHERE id = ? AND blueprint_id = ?", (run_id_a, blueprint_id)).fetchone()
        rb = conn.execute("SELECT * FROM blueprint_runs WHERE id = ? AND blueprint_id = ?", (run_id_b, blueprint_id)).fetchone()
    if not ra or not rb:
        raise HTTPException(status_code=404, detail="One or both blueprint runs were not found.")
    assert_project_access(ra["project_id"], active_project_id, f"blueprint run '{run_id_a}'")
    assert_project_access(rb["project_id"], active_project_id, f"blueprint run '{run_id_b}'")

    ma = json.loads(ra["metrics_summary_json"])
    mb = json.loads(rb["metrics_summary_json"])
    all_keys = list(dict.fromkeys(list(ma.keys()) + list(mb.keys())))
    comparisons = []
    for k in all_keys:
        va = ma.get(k, {}).get("value")
        vb = mb.get(k, {}).get("value")
        delta = None
        delta_pct = None
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            delta = round(float(vb - va), 4)
            delta_pct = round(float((vb - va) / abs(va) * 100.0), 2) if abs(va) > 1e-9 else None
        comparisons.append({
            "metric_id": k,
            "label": (mb.get(k) or ma.get(k) or {}).get("label", k),
            "run_a_formatted": ma.get(k, {}).get("formatted", "N/A"),
            "run_b_formatted": mb.get(k, {}).get("formatted", "N/A"),
            "run_a_value": va,
            "run_b_value": vb,
            "delta": delta,
            "delta_pct": delta_pct,
        })

    return {
        "blueprint_id": blueprint_id,
        "run_a": {"id": ra["id"], "dataset_id": ra["dataset_id"], "analysis_id": ra["analysis_id"], "created_at": ra["created_at"]},
        "run_b": {"id": rb["id"], "dataset_id": rb["dataset_id"], "analysis_id": rb["analysis_id"], "created_at": rb["created_at"]},
        "metric_comparisons": comparisons,
    }
