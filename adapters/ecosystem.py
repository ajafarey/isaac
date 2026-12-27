"""§15 & Priority 2 Ecosystem Interoperability Adapters — API-First + File/GCS Handoff Fallback.
Grounded directly in the live schemas of:
  - SyntheticUSA (MediaOS/CensusBasedSyntheticResearch: SHARED_SPINE_COLUMNS v1.0.0, /api/score, /api/matrix, /api/export)
  - Common Ground (commonground/types/commonground.ts: ClientCompany, OpportunityPlay, FeedContribution)
  - Newton Research Validation Packages (§14.3)
Zero mandatory dependencies—works both live over HTTP (SYNTHETIC_USA_URL / COMMON_GROUND_URL) and offline via file/JSON handoff."""
from __future__ import annotations

import io
import json
import os
from typing import Any

import httpx
import pandas as pd
from fastapi import HTTPException

from backend.core.models import utc_now_iso
from backend.core.permissions import assert_project_access
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict, ingest_dataframe
from backend.reporting.exporter import build_validation_package, get_analysis_by_id
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


# Exact canonical schema constants mirrored from MediaOS/CensusBasedSyntheticResearch/src/schema.py (v1.0.0)
SYNTHETIC_USA_SPINE_VERSION = "1.0.0"
SYNTHETIC_USA_SPINE_COLUMNS = [
    "state_fips", "puma", "age_tier", "hh_income_tier", "hh_size",
    "marital_status", "has_children", "homeownership", "dwelling_type",
    "education", "commute_minutes",
]

STATE_ABBR_TO_FIPS: dict[str, str] = {
    "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06", "CO": "08",
    "CT": "09", "DE": "10", "DC": "11", "FL": "12", "GA": "13", "HI": "15",
    "ID": "16", "IL": "17", "IN": "18", "IA": "19", "KS": "20", "KY": "21",
    "LA": "22", "ME": "23", "MD": "24", "MA": "25", "MI": "26", "MN": "27",
    "MS": "28", "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33",
    "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38", "OH": "39",
    "OK": "40", "OR": "41", "PA": "42", "RI": "44", "SC": "45", "SD": "46",
    "TN": "47", "TX": "48", "UT": "49", "VT": "50", "VA": "51", "WA": "53",
    "WV": "54", "WI": "55", "WY": "56",
}
STATE_NAME_TO_FIPS: dict[str, str] = {
    "alabama": "01", "alaska": "02", "arizona": "04", "arkansas": "05",
    "california": "06", "colorado": "08", "connecticut": "09", "delaware": "10",
    "district of columbia": "11", "florida": "12", "georgia": "13", "hawaii": "15",
    "idaho": "16", "illinois": "17", "indiana": "18", "iowa": "19",
    "kansas": "20", "kentucky": "21", "louisiana": "22", "maine": "23",
    "maryland": "24", "massachusetts": "25", "michigan": "26", "minnesota": "27",
    "mississippi": "28", "missouri": "29", "montana": "30", "nebraska": "31",
    "nevada": "32", "new hampshire": "33", "new jersey": "34", "new mexico": "35",
    "new york": "36", "north carolina": "37", "north dakota": "38", "ohio": "39",
    "oklahoma": "40", "oregon": "41", "pennsylvania": "42", "rhode island": "44",
    "south carolina": "45", "south dakota": "46", "tennessee": "47", "texas": "48",
    "utah": "49", "vermont": "50", "virginia": "51", "washington": "53",
    "west virginia": "54", "wisconsin": "55", "wyoming": "56",
}


ECOSYSTEM_CATALOG = [
    {
        "adapter_id": "synthetic_usa",
        "name": "Synthetic USA (Census PUMS Taxonomy)",
        "direction": "bidirectional",
        "contract_version": "v1.0.0",
        "exchange": "Bidirectional bridge: Isaac Clusters/PCA/Lookalikes + 1PD Spine → SyntheticUSA /api/score; SyntheticUSA Census TAM denominators & Growth Matrix → Isaac Reach/Frequency & Scenario Lab",
        "status": "bidirectional_live_and_file",
        "env_var": "SYNTHETIC_USA_URL",
        "optional": True,
    },
    {
        "adapter_id": "common_ground",
        "name": "Common Ground",
        "direction": "bidirectional",
        "contract_version": "v1",
        "exchange": "ClientCompany strategic priorities & opportunities ingestion + FeedContribution brief publishing",
        "status": "bidirectional_live_and_file",
        "env_var": "COMMON_GROUND_URL",
        "optional": True,
    },
    {
        "adapter_id": "newton_research",
        "name": "Newton Research Validation Service",
        "direction": "outbound",
        "contract_version": "v2",
        "exchange": "Self-contained §14.3 Analytical Validation Packages for independent audit",
        "status": "export_operational",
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
        "adapter_id": "enterprise_warehouses",
        "name": "Enterprise Warehouses (BigQuery / Snowflake / Databricks)",
        "direction": "inbound",
        "contract_version": "v1",
        "exchange": "Governed read-only SQL pushdown (Priority 3 roadmap)",
        "status": "optional_plugin",
        "optional": True,
    },
]


# =====================================================================
# SyntheticUSA (MediaOS/CensusBasedSyntheticResearch) Bidirectional Bridge
# =====================================================================
def _bucket_age(val: Any) -> str | None:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s in ("18-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"):
        return s
    try:
        a = float(s)
    except ValueError:
        return None
    if a < 25:
        return "18-24"
    if a < 35:
        return "25-34"
    if a < 45:
        return "35-44"
    if a < 55:
        return "45-54"
    if a < 65:
        return "55-64"
    if a < 75:
        return "65-74"
    return "75+"


def _bucket_income(val: Any) -> str | None:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if s in ("<25k", "25k-50k", "50k-75k", "75k-100k", "100k-150k", "150k-250k", "250k+"):
        return s
    try:
        inc = float(s.replace("$", "").replace(",", ""))
    except ValueError:
        return None
    if inc < 25_000:
        return "<25k"
    if inc < 50_000:
        return "25k-50k"
    if inc < 75_000:
        return "50k-75k"
    if inc < 100_000:
        return "75k-100k"
    if inc < 150_000:
        return "100k-150k"
    if inc < 250_000:
        return "150k-250k"
    return "250k+"


def _to_state_fips(val: Any) -> str | None:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.isdigit() and 1 <= len(s) <= 2:
        return s.zfill(2)
    up = s.upper()
    if up in STATE_ABBR_TO_FIPS:
        return STATE_ABBR_TO_FIPS[up]
    low = s.lower()
    if low in STATE_NAME_TO_FIPS:
        return STATE_NAME_TO_FIPS[low]
    if "," in s:
        tail = s.split(",")[-1].strip().upper()
        if tail in STATE_ABBR_TO_FIPS:
            return STATE_ABBR_TO_FIPS[tail]
    return None


def harmonize_to_synthetic_usa_spine(df: pd.DataFrame, mappings: dict[str, str] | None = None) -> tuple[pd.DataFrame, dict[str, str]]:
    """Map an Isaac dataset onto SyntheticUSA's canonical SHARED_SPINE_COLUMNS (v1.0.0) for POST /api/score."""
    mappings = mappings or {}
    out = pd.DataFrame(index=df.index)
    mapped_fields: dict[str, str] = {}
    lower_cols = {c.lower(): c for c in df.columns}

    def _find_col(hints: list[str], concept: str | None = None) -> str | None:
        for h in hints:
            if h in lower_cols:
                return lower_cols[h]
        if concept:
            for col, std in mappings.items():
                if std == concept and col in df.columns:
                    return col
        for col in df.columns:
            cl = col.lower()
            if any(h in cl for h in hints):
                return col
        return None

    # State FIPS
    st_col = _find_col(["state_fips", "state", "state_abbr", "state_name", "region"], "geography")
    if st_col:
        out["state_fips"] = df[st_col].apply(_to_state_fips)
        mapped_fields["state_fips"] = st_col

    # ZIP or PUMA
    zip_col = _find_col(["zip", "zipcode", "zip_code", "postal_code"])
    puma_col = _find_col(["puma", "puma_code"])
    if puma_col:
        out["puma"] = df[puma_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(5)
        mapped_fields["puma"] = puma_col
    elif zip_col:
        out["zip"] = df[zip_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(5)
        mapped_fields["zip"] = zip_col

    # Age tier
    age_col = _find_col(["age_tier", "age_group", "age_bracket", "age"])
    if age_col:
        out["age_tier"] = df[age_col].apply(_bucket_age)
        mapped_fields["age_tier"] = age_col

    # Household income tier
    inc_col = _find_col(["hh_income_tier", "income_tier", "household_income", "median_income", "hh_income", "income"])
    if inc_col:
        out["hh_income_tier"] = df[inc_col].apply(_bucket_income)
        mapped_fields["hh_income_tier"] = inc_col

    # Direct demographic spine pass-through columns
    for target_c, hints in [
        ("hh_size", ["hh_size", "household_size"]),
        ("marital_status", ["marital_status", "marital"]),
        ("has_children", ["has_children", "children", "kids"]),
        ("homeownership", ["homeownership", "home_owner", "tenure"]),
        ("dwelling_type", ["dwelling_type", "dwelling", "housing_type"]),
        ("education", ["education", "education_level", "edu"]),
        ("commute_minutes", ["commute_minutes", "commute"]),
        ("revenue", ["revenue", "ltv", "sales", "spend", "value"]),
    ]:
        src_c = _find_col(hints, "revenue" if target_c == "revenue" else None)
        if src_c:
            out[target_c] = df[src_c]
            mapped_fields[target_c] = src_c

    return out, mapped_fields


def export_for_synthetic_usa(
    dataset_id: str,
    analysis_id: str | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Build a complete SyntheticUSA Audience Bridge package (clusters/PCA/lookalike weights + harmonized 1PD spine stats)."""
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], active_project_id, f"dataset '{dataset_id}'")
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)

    spine_df, spine_map = harmonize_to_synthetic_usa_spine(df, mappings)
    analysis_profiles: dict[str, Any] = {}
    if analysis_id:
        res = get_analysis_by_id(analysis_id, active_project_id=active_project_id)
        ac = res.get("applied_context") or {}
        for key in ("synthetic_usa_audience_profile", "synthetic_usa_pca_profile", "synthetic_usa_lookalike_profile"):
            if key in ac:
                analysis_profiles[key] = ac[key]
        analysis_profiles["source_analysis"] = {
            "analysis_id": res["analysis_id"],
            "method_id": res["methodology"]["method_id"],
            "title": res["title"],
            "classification": res["classification"],
            "provenance_hash": res["methodology"].get("provenance_hash", ""),
        }

    spine_coverage = {
        c: round(float(spine_df[c].notna().mean() * 100.0), 1)
        for c in spine_df.columns
    }
    return {
        "schema": "isaac.synthetic_usa.audience_bridge.v1",
        "synthetic_usa_spine_version": SYNTHETIC_USA_SPINE_VERSION,
        "exported_at": utc_now_iso(),
        "dataset_id": dataset_id,
        "dataset_name": ds["name"],
        "row_count": int(len(df)),
        "mapped_spine_fields": spine_map,
        "spine_non_null_pct": spine_coverage,
        "missing_spine_columns": [c for c in SYNTHETIC_USA_SPINE_COLUMNS if c not in spine_df.columns],
        "analytical_profiles": analysis_profiles,
        "target_endpoint": f"{os.getenv('SYNTHETIC_USA_URL', 'http://127.0.0.1:8000').rstrip('/')}/api/score",
    }


def export_synthetic_usa_1pd_csv(dataset_id: str, active_project_id: str | None = None) -> bytes:
    """Export harmonized CSV formatted directly for SyntheticUSA POST /api/score."""
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], active_project_id, f"dataset '{dataset_id}'")
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    spine_df, _ = harmonize_to_synthetic_usa_spine(df, mappings)
    if spine_df.empty:
        spine_df = df.head(5000)
    return spine_df.to_csv(index=False).encode("utf-8")


def push_to_synthetic_usa(
    dataset_id: str,
    analysis_id: str | None = None,
    target_url: str | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """API-first live push to SyntheticUSA /api/score with graceful offline file-handoff fallback."""
    pkg = export_for_synthetic_usa(dataset_id, analysis_id=analysis_id, active_project_id=active_project_id)
    csv_bytes = export_synthetic_usa_1pd_csv(dataset_id, active_project_id=active_project_id)
    base_url = (target_url or os.getenv("SYNTHETIC_USA_URL") or "").strip().rstrip("/")

    if not base_url:
        return {
            "mode": "file_handoff_fallback",
            "pushed_live": False,
            "message": "SYNTHETIC_USA_URL is not configured. Download the harmonized 1PD CSV or Audience Bridge JSON to upload directly into SyntheticUSA.",
            "package": pkg,
        }

    try:
        with httpx.Client(timeout=20.0) as client:
            r = client.post(
                f"{base_url}/api/score",
                files={"file": (f"isaac_{dataset_id}_1pd.csv", csv_bytes, "text/csv")},
            )
            r.raise_for_status()
            score_resp = r.json()
        return {
            "mode": "live_api",
            "pushed_live": True,
            "target_url": base_url,
            "synthetic_usa_response": score_resp,
            "package": pkg,
        }
    except Exception as exc:
        return {
            "mode": "file_handoff_fallback",
            "pushed_live": False,
            "target_url": base_url,
            "message": f"SyntheticUSA live endpoint unreachable ({type(exc).__name__}); returning ready-to-upload package for offline handoff.",
            "package": pkg,
        }


def ingest_synthetic_usa_denominators(
    project_id: str,
    payload: dict[str, Any] | None = None,
    source_url: str | None = None,
    file_bytes: bytes | None = None,
    filename: str | None = None,
    materialize_dataset: bool = True,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Inbound SyntheticUSA → Isaac bridge:
    Accepts live GET /api/matrix, JSON payload, or uploaded SyntheticUSA Parquet/CSV export.
    1) Stores Census TAM denominators (total_tam_pop, by_state, macro_personas) on the project for Reach & Frequency.
    2) Optionally materializes SyntheticUSA macro-personas / segments as a queryable Isaac dataset."""
    assert_project_access(project_id, active_project_id, f"project '{project_id}'")

    transport = "payload_json"
    segments_df: pd.DataFrame | None = None
    macro_personas: list[dict[str, Any]] = []
    by_state: dict[str, float] = {}
    total_tam_pop: float = 0.0
    total_headroom_pop: float = 0.0

    # Source A: Live SyntheticUSA HTTP API (/api/matrix)
    url = (source_url or (os.getenv("SYNTHETIC_USA_URL") if (payload is None and file_bytes is None) else "") or "").strip().rstrip("/")
    if url and payload is None and file_bytes is None:
        try:
            with httpx.Client(timeout=20.0) as client:
                r = client.get(f"{url}/api/matrix?limit=2000")
                r.raise_for_status()
                payload = r.json()
                transport = "live_api"
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Could not reach SyntheticUSA at '{url}/api/matrix' ({type(exc).__name__}). Upload a SyntheticUSA JSON/CSV/Parquet export instead.",
            )

    # Source B: Uploaded SyntheticUSA /api/export Parquet or CSV file
    if file_bytes is not None:
        fname = (filename or "synthetic_usa_export.parquet").lower()
        buf = io.BytesIO(file_bytes)
        if fname.endswith(".parquet"):
            segments_df = pd.read_parquet(buf)
        elif fname.endswith(".json"):
            payload = json.loads(file_bytes.decode("utf-8"))
        else:
            segments_df = pd.read_csv(buf)
        transport = "file_upload"

    # Parse JSON matrix payload (matches SyntheticUSA GET /api/matrix)
    if payload is not None:
        macro_personas = payload.get("macro_personas") or []
        segs = payload.get("segments") or payload.get("points") or payload.get("person_types") or []
        if segs:
            segments_df = pd.DataFrame(segs)
        elif macro_personas:
            segments_df = pd.DataFrame(macro_personas)
        kpis = payload.get("kpis") or {}
        if kpis.get("total_tam_pop"):
            total_tam_pop = float(kpis["total_tam_pop"])
        if kpis.get("headroom_pop"):
            total_headroom_pop = float(kpis["headroom_pop"])

    if segments_df is not None and not segments_df.empty:
        pop_col = next((c for c in ("denominator_pop", "tam_pop", "population", "census_pop") if c in segments_df.columns), None)
        hr_col = next((c for c in ("headroom_pop", "headroom") if c in segments_df.columns), None)
        st_col = next((c for c in ("modal_state_name", "state_name", "state", "dma") if c in segments_df.columns), None)
        if pop_col and total_tam_pop <= 0:
            total_tam_pop = float(pd.to_numeric(segments_df[pop_col], errors="coerce").sum(skipna=True))
        if hr_col and total_headroom_pop <= 0:
            total_headroom_pop = float(pd.to_numeric(segments_df[hr_col], errors="coerce").sum(skipna=True))
        if pop_col and st_col:
            grp_st = segments_df.groupby(st_col)[pop_col].sum()
            by_state = {str(k): round(float(v), 0) for k, v in grp_st.items() if pd.notna(v)}

    if total_tam_pop <= 0 and payload and payload.get("total_tam_pop"):
        total_tam_pop = float(payload["total_tam_pop"])
    if total_tam_pop <= 0:
        raise HTTPException(status_code=400, detail="Could not extract Census population denominators (expected denominator_pop, tam_pop, or kpis.total_tam_pop).")

    now = utc_now_iso()
    denom_record = {
        "schema": "isaac.synthetic_usa.denominators.v1",
        "synced_at": now,
        "transport": transport,
        "source": url or filename or "json_payload",
        "total_tam_pop": round(total_tam_pop, 0),
        "total_headroom_pop": round(total_headroom_pop, 0),
        "states_count": len(by_state),
        "by_state": by_state,
        "macro_persona_count": len(macro_personas),
        "macro_personas": macro_personas[:15],
    }

    # Persist denominators inside project business_context_json so Reach & Frequency picks them up automatically!
    with db.connect() as conn:
        row = conn.execute("SELECT business_context_json FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        ctx = json.loads(row["business_context_json"] or "{}")
        ctx["synthetic_usa_denominators"] = denom_record
        conn.execute(
            "UPDATE projects SET business_context_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(ctx), now, project_id),
        )

    materialized = None
    if materialize_dataset and segments_df is not None and not segments_df.empty:
        materialized = ingest_dataframe(
            project_id=project_id,
            name="SyntheticUSA Growth Matrix & Census Segments",
            source_filename=filename or "synthetic_usa_matrix.parquet",
            file_format="parquet",
            df=segments_df,
            lineage={"source": "synthetic_usa_bridge", "transport": transport, "total_tam_pop": round(total_tam_pop, 0)},
        )

    return {
        "project_id": project_id,
        "denominators": denom_record,
        "materialized_dataset": materialized,
    }


def get_project_synthetic_usa_denominators(project_id: str) -> dict[str, Any] | None:
    with db.connect() as conn:
        row = conn.execute("SELECT business_context_json FROM projects WHERE id = ?", (project_id,)).fetchone()
    if not row:
        return None
    ctx = json.loads(row["business_context_json"] or "{}")
    return ctx.get("synthetic_usa_denominators")


# =====================================================================
# Common Ground Bidirectional Adapter (matches commonground/types/commonground.ts)
# =====================================================================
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
        # Also provide Common Ground FeedContribution-ready structure
        "feed_contribution": {
            "type": "Solution",
            "vertical": ctx.get("industry", "Marketing & Commerce"),
            "title": res["title"],
            "summary": res["executive_summary"],
            "sourceSummary": f"Isaac ({res['methodology']['method_name']} | {res['classification']})",
            "topics": ["Measurement", "Media planning", "Audience strategy"],
            "clientRelevance": [ctx.get("client_name", proj["name"] if proj else "")],
        },
    }


def export_for_newton_validation(analysis_id: str) -> dict[str, Any]:
    return build_validation_package(analysis_id)


def ingest_common_ground_context(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Import structured Common Ground ClientCompany OR flat business context into an Isaac project."""
    now = utc_now_iso()
    normalized = dict(payload)
    # Auto-map Common Ground ClientCompany fields (from commonground/types/commonground.ts)
    if "quarterly" in payload and isinstance(payload["quarterly"], dict):
        q = payload["quarterly"]
        normalized.setdefault("client_name", payload.get("name", ""))
        normalized.setdefault("industry", payload.get("vertical", ""))
        priorities = list(q.get("strategicPriorities") or [])
        pressures = list(q.get("pressurePoints") or [])
        if priorities or pressures:
            normalized.setdefault("business_objectives", priorities + [f"Address pressure: {p}" for p in pressures])
    if "opportunities" in payload and isinstance(payload["opportunities"], list):
        normalized["common_ground_opportunities"] = [
            {"title": o.get("title"), "posture": o.get("posture"), "recommended_play": o.get("recommendedPlay")}
            for o in payload["opportunities"][:10]
            if isinstance(o, dict)
        ]

    with db.connect() as conn:
        row = conn.execute("SELECT business_context_json FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        existing = json.loads(row["business_context_json"] or "{}")
        merged = {**existing, **normalized, "common_ground_ref": normalized.get("common_ground_ref") or f"cg_sync_{now[:10]}"}
        conn.execute("UPDATE projects SET business_context_json = ?, updated_at = ? WHERE id = ?", (json.dumps(merged), now, project_id))
    return merged
