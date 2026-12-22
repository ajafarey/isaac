"""§15 Ecosystem Interoperability Adapters & Versioned Contracts.
Zero mandatory dependencies—provides ready-to-use data exchange contracts for Common Ground,
Synthetic USA, Media Planner, Creative Intelligence, Measurement, Newton Research, and Enterprise Warehouses."""
from __future__ import annotations

import json
from typing import Any

from backend.core.models import utc_now_iso
from backend.reporting.exporter import build_validation_package, get_analysis_by_id
from backend.storage.database import db


ECOSYSTEM_CATALOG = [
    {
        "adapter_id": "common_ground",
        "name": "Common Ground",
        "direction": "bidirectional",
        "contract_version": "v1",
        "exchange": "Business context ingestion & client intelligence brief publishing",
        "status": "contract_ready",
        "optional": True,
    },
    {
        "adapter_id": "synthetic_usa",
        "name": "Synthetic USA",
        "direction": "bidirectional",
        "contract_version": "v1",
        "exchange": "Census ACS PUMS population denominators, micro-segments & audience penetration indices",
        "status": "contract_ready",
        "optional": True,
    },
    {
        "adapter_id": "media_planner",
        "name": "Media Planner",
        "direction": "outbound",
        "contract_version": "v1",
        "exchange": "Investment scenarios, Hill saturation response functions & optimal channel allocations",
        "status": "contract_ready",
        "optional": True,
    },
    {
        "adapter_id": "creative_intelligence",
        "name": "Creative Intelligence",
        "direction": "bidirectional",
        "contract_version": "v1",
        "exchange": "Asset metadata attributes & creative fatigue / CTR decay scorecards",
        "status": "contract_ready",
        "optional": True,
    },
    {
        "adapter_id": "measurement",
        "name": "Measurement Platforms",
        "direction": "bidirectional",
        "contract_version": "v1",
        "exchange": "Experiment lift calibration priors, geo-lift outcomes & incrementality results",
        "status": "contract_ready",
        "optional": True,
    },
    {
        "adapter_id": "newton_research",
        "name": "Newton Research Validation Service",
        "direction": "outbound",
        "contract_version": "v1",
        "exchange": "Self-contained §14.3 Analytical Validation Packages for independent audit",
        "status": "export_operational",
        "optional": True,
    },
    {
        "adapter_id": "enterprise_warehouses",
        "name": "Enterprise Warehouses (Snowflake / Databricks / BigQuery)",
        "direction": "inbound",
        "contract_version": "v1",
        "exchange": "Governed read-only SQL pushdown (install optional '[warehouses]' extra)",
        "status": "optional_plugin",
        "optional": True,
    },
]


def export_for_common_ground(project_id: str, analysis_id: str) -> dict[str, Any]:
    res = get_analysis_by_id(analysis_id)
    with db.connect() as conn:
        proj = conn.execute("SELECT name, business_context_json FROM projects WHERE id = ?", (project_id,)).fetchone()
    ctx = json.loads(proj["business_context_json"]) if proj else {}
    return {
        "schema": "isaac.common_ground.brief.v1",
        "exported_at": utc_now_iso(),
        "client": ctx.get("client_name", proj["name"] if proj else "Unknown"),
        "industry": ctx.get("industry", ""),
        "title": res["title"],
        "classification": res["classification"],
        "executive_summary": res["executive_summary"],
        "headline_metrics": res.get("headline_metrics", []),
        "implications": res.get("business_implications", []),
        "actions": res.get("recommended_actions", []),
        "provenance_hash": res["methodology"].get("provenance_hash", ""),
    }


def export_for_newton_validation(analysis_id: str) -> dict[str, Any]:
    return build_validation_package(analysis_id)


def ingest_common_ground_context(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Import structured client/brand/objectives context into an Isaac project's Business Context."""
    now = utc_now_iso()
    with db.connect() as conn:
        row = conn.execute("SELECT business_context_json FROM projects WHERE id = ?", (project_id,)).fetchone()
        existing = json.loads(row["business_context_json"]) if row else {}
        merged = {**existing, **payload, "common_ground_ref": payload.get("common_ground_ref") or f"cg_sync_{now[:10]}"}
        conn.execute("UPDATE projects SET business_context_json = ?, updated_at = ? WHERE id = ?", (json.dumps(merged), now, project_id))
    return merged
