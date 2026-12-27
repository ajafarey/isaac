"""Priority 1 — Engineer: Multi-Dataset Unification, Grain Alignment, Key Discovery & Audited Pipelines.
Supports joining 2-6 disparate uploaded datasets (e.g., paid media + owned email/SMS + CRM/POS + geo reference)
with multi-key composite joins, automatic date/geo grain alignment, key normalization, schema harmonization,
zero-inflation pre-aggregation, per-step audits, and saved reusable join recipes."""
from __future__ import annotations

import json
import re
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException

from backend.core.models import utc_now_iso
from backend.core.permissions import assert_project_access
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict, ingest_dataframe
from backend.orchestration.llm_provider import llm_client
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store, sanitize_column_name


US_STATE_ABBR_TO_NAME: dict[str, str] = {
    "al": "alabama", "ak": "alaska", "az": "arizona", "ar": "arkansas", "ca": "california",
    "co": "colorado", "ct": "connecticut", "de": "delaware", "fl": "florida", "ga": "georgia",
    "hi": "hawaii", "id": "idaho", "il": "illinois", "in": "indiana", "ia": "iowa",
    "ks": "kansas", "ky": "kentucky", "la": "louisiana", "me": "maine", "md": "maryland",
    "ma": "massachusetts", "mi": "michigan", "mn": "minnesota", "ms": "mississippi", "mo": "missouri",
    "mt": "montana", "ne": "nebraska", "nv": "nevada", "nh": "new hampshire", "nj": "new jersey",
    "nm": "new mexico", "ny": "new york", "nc": "north carolina", "nd": "north dakota", "oh": "ohio",
    "ok": "oklahoma", "or": "oregon", "pa": "pennsylvania", "ri": "rhode island", "sc": "south carolina",
    "sd": "south dakota", "tn": "tennessee", "tx": "texas", "ut": "utah", "vt": "vermont",
    "va": "virginia", "wa": "washington", "wv": "west virginia", "wi": "wisconsin", "wy": "wyoming",
    "dc": "district of columbia",
}

NON_ADDITIVE_HINTS = (
    "rate", "pct", "ratio", "roas", "ctr", "cvr", "cpm", "cpc", "cpa", "cac", "aov",
    "index", "score", "avg", "mean", "median", "frequency", "price", "income", "population",
    "share", "margin", "latitude", "longitude", "age", "density",
)

GRAIN_RANK = {"day": 1, "daily": 1, "week": 2, "weekly": 2, "month": 3, "monthly": 3, "quarter": 4, "quarterly": 4}
CANONICAL_GRAIN = {"day": "day", "daily": "day", "week": "week", "weekly": "week", "month": "month", "monthly": "month", "quarter": "quarter", "quarterly": "quarter"}

ENGINEER_SUGGEST_PROMPT = """You are Isaac's Data Engineer planner.
Given metadata (schema, semantic concepts, date frequencies, never raw rows) for 2 to 6 datasets and an optional user goal,
confirm or refine a multi-step join sequence. Return strictly valid JSON:
{
  "base_dataset_id": "<dataset_id>",
  "target_date_grain": "day" | "week" | "month" | "quarter" | null,
  "steps": [
    {
      "right_dataset_id": "<dataset_id>",
      "join_type": "left" | "inner" | "outer",
      "left_keys": ["<col>"],
      "right_keys": ["<col>"],
      "date_rollup_grain": "day" | "week" | "month" | "quarter" | null,
      "normalize_keys": "lower_strip" | "state_to_name" | "alphanumeric" | "none",
      "aggregate_before_join": true,
      "column_prefix": "<short_prefix_or_empty>",
      "rationale": "<1 sentence>"
    }
  ],
  "notes": "<1 sentence overall unification strategy>"
}"""


def _normalize_key_series(series: pd.Series, mode: str, is_date: bool = False, date_grain: str | None = None) -> pd.Series:
    """Normalize join key values consistently across disparate sources."""
    if is_date or date_grain:
        dt = pd.to_datetime(series, errors="coerce")
        g = CANONICAL_GRAIN.get((date_grain or "day").lower(), "day")
        if g == "week":
            # Monday-anchored ISO week start (YYYY-MM-DD)
            return dt.dt.to_period("W-SUN").apply(lambda p: p.start_time.strftime("%Y-%m-%d") if pd.notna(p) else "")
        if g == "month":
            return dt.dt.strftime("%Y-%m")
        if g == "quarter":
            return dt.dt.to_period("Q").astype(str)
        return dt.dt.strftime("%Y-%m-%d").fillna("")

    s = series.astype(str).str.strip()
    m = (mode or "lower_strip").lower()
    if m == "none":
        return s
    if m == "alphanumeric":
        return s.str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    if m == "state_to_name":
        low = s.str.lower().str.replace(r"\.", "", regex=True).str.strip()
        # Handle "New York, NY" or "NY" -> "new york"
        def _map_state(val: str) -> str:
            if val in US_STATE_ABBR_TO_NAME:
                return US_STATE_ABBR_TO_NAME[val]
            if "," in val:
                part = val.split(",")[-1].strip()
                if part in US_STATE_ABBR_TO_NAME:
                    return US_STATE_ABBR_TO_NAME[part]
            return val
        return low.apply(_map_state)
    return s.str.lower()


def _is_date_col(df: pd.DataFrame, col: str, profile: dict[str, Any] | None = None, mappings: dict[str, str] | None = None) -> bool:
    if profile and col in (profile.get("date_columns") or []):
        return True
    if mappings and mappings.get(col) == "date":
        return True
    cl = col.lower()
    if any(tok in cl for tok in ("date", "week", "month", "day", "period", "dt")):
        sample = pd.to_datetime(df[col].dropna().head(40), errors="coerce")
        if len(sample) > 0 and sample.notna().mean() >= 0.8:
            return True
    return False


def _smart_agg_for_column(col: str, series: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return "first"
    cl = col.lower()
    if any(h in cl for h in NON_ADDITIVE_HINTS):
        return "mean"
    return "sum"


def _rollup_dataframe_by_keys(
    df: pd.DataFrame,
    key_cols: list[str],
    date_keys: set[str],
    date_grain: str | None,
    norm_mode: str,
) -> pd.DataFrame:
    """Align date grain & aggregate numeric metrics safely before joining."""
    work = df.copy()
    temp_keys: list[str] = []
    for k in key_cols:
        tk = f"__jk_{k}"
        is_d = k in date_keys
        work[tk] = _normalize_key_series(work[k], norm_mode, is_date=is_d, date_grain=date_grain if is_d else None)
        if is_d:
            work[k] = work[tk]
        temp_keys.append(tk)

    agg_dict: dict[str, str] = {}
    for col in work.columns:
        if col in temp_keys:
            continue
        if col in key_cols:
            agg_dict[col] = "first"
        else:
            agg_dict[col] = _smart_agg_for_column(col, work[col])

    grouped = work.groupby(temp_keys, as_index=False, dropna=False).agg(agg_dict)
    grouped = grouped.drop(columns=temp_keys, errors="ignore")
    return grouped


def _short_prefix_from_name(name: str) -> str:
    tokens = [t for t in re.split(r"[^a-zA-Z0-9]+", name.lower()) if t and t not in ("data", "dataset", "file", "csv", "parquet", "performance", "daily", "weekly", "3yr", "50k", "rows")]
    base = tokens[0] if tokens else "src"
    return sanitize_column_name(base[:12])


def _pair_key_candidates(
    left_ds: dict[str, Any],
    left_df: pd.DataFrame,
    left_maps: dict[str, str],
    right_ds: dict[str, Any],
    right_df: pd.DataFrame,
    right_maps: dict[str, str],
) -> tuple[list[str], list[str], str, str | None, str]:
    """Discover best composite join keys (e.g., [date, dma]), normalization mode, and date rollup grain."""
    l_prof = left_ds["profile"]
    r_prof = right_ds["profile"]
    l_cols = list(left_df.columns)
    r_cols = list(right_df.columns)

    l_date = l_prof.get("date_column")
    r_date = r_prof.get("date_column")
    l_freq = (l_prof.get("time_profile") or {}).get("inferred_frequency")
    r_freq = (r_prof.get("time_profile") or {}).get("inferred_frequency")

    left_keys: list[str] = []
    right_keys: list[str] = []
    reasons: list[str] = []
    date_grain: str | None = None
    norm_mode = "lower_strip"

    # 1. Temporal key matching & grain alignment
    if l_date and r_date and l_date in l_cols and r_date in r_cols:
        left_keys.append(l_date)
        right_keys.append(r_date)
        lr = GRAIN_RANK.get((l_freq or "").lower(), 0)
        rr = GRAIN_RANK.get((r_freq or "").lower(), 0)
        if lr > 0 and rr > 0 and lr != rr:
            # Coarsest grain wins (e.g. daily + weekly -> weekly!)
            coarsest = l_freq if lr >= rr else r_freq
            date_grain = CANONICAL_GRAIN.get(coarsest.lower(), "week")
            reasons.append(f"aligned date keys '{l_date}' ↔ '{r_date}' to {date_grain} grain ({l_freq} vs {r_freq})")
        else:
            date_grain = CANONICAL_GRAIN.get((l_freq or "day").lower(), "day")
            reasons.append(f"matched date keys '{l_date}' ↔ '{r_date}'")

    # 2. Semantic / exact / value-overlap dimension keys (geography, customer_id, channel, campaign, product)
    key_concepts = ["customer_id", "geography", "campaign", "product", "channel", "creative"]
    l_by_concept: dict[str, str] = {}
    r_by_concept: dict[str, str] = {}
    for c, std in left_maps.items():
        if std in key_concepts and c in l_cols and std not in l_by_concept:
            l_by_concept[std] = c
    for c, std in right_maps.items():
        if std in key_concepts and c in r_cols and std not in r_by_concept:
            r_by_concept[std] = c

    for concept in key_concepts:
        lc = l_by_concept.get(concept)
        rc = r_by_concept.get(concept)
        if lc and rc and lc not in left_keys and rc not in right_keys:
            # Verify value overlap under lower_strip vs state_to_name
            lv_low = set(_normalize_key_series(left_df[lc].dropna().head(500), "lower_strip"))
            rv_low = set(_normalize_key_series(right_df[rc].dropna().head(500), "lower_strip"))
            ov_low = len(lv_low & rv_low) / max(min(len(lv_low), len(rv_low)), 1)

            lv_st = set(_normalize_key_series(left_df[lc].dropna().head(500), "state_to_name"))
            rv_st = set(_normalize_key_series(right_df[rc].dropna().head(500), "state_to_name"))
            ov_st = len(lv_st & rv_st) / max(min(len(lv_st), len(rv_st)), 1)

            if max(ov_low, ov_st) >= 0.15:
                left_keys.append(lc)
                right_keys.append(rc)
                if ov_st > ov_low + 0.05:
                    norm_mode = "state_to_name"
                    reasons.append(f"matched {concept} '{lc}' ↔ '{rc}' via state normalization ({ov_st*100:.0f}% overlap)")
                else:
                    reasons.append(f"matched {concept} '{lc}' ↔ '{rc}' ({ov_low*100:.0f}% overlap)")
                if len(left_keys) >= 2:
                    break

    # 3. Fallback: scan categorical/ID column pairs by exact name or value overlap
    if not left_keys:
        l_cats = [c for c in (l_prof.get("categorical_columns") or []) if c in l_cols][:8]
        r_cats = [c for c in (r_prof.get("categorical_columns") or []) if c in r_cols][:8]
        best_pair: tuple[float, str, str, str] | None = None
        for lc in l_cats:
            lv_low = set(_normalize_key_series(left_df[lc].dropna().head(500), "lower_strip"))
            lv_st = set(_normalize_key_series(left_df[lc].dropna().head(500), "state_to_name"))
            for rc in r_cats:
                rv_low = set(_normalize_key_series(right_df[rc].dropna().head(500), "lower_strip"))
                rv_st = set(_normalize_key_series(right_df[rc].dropna().head(500), "state_to_name"))
                ov_low = len(lv_low & rv_low) / max(min(len(lv_low), len(rv_low)), 1)
                ov_st = len(lv_st & rv_st) / max(min(len(lv_st), len(rv_st)), 1)
                name_bonus = 0.25 if lc.lower() == rc.lower() else 0.0
                score = max(ov_low, ov_st) + name_bonus
                mode_pick = "state_to_name" if ov_st > ov_low + 0.05 else "lower_strip"
                if max(ov_low, ov_st) >= 0.15 and (best_pair is None or score > best_pair[0]):
                    best_pair = (score, lc, rc, mode_pick)
        if best_pair:
            _, lc, rc, mode_pick = best_pair
            left_keys.append(lc)
            right_keys.append(rc)
            norm_mode = mode_pick
            reasons.append(f"discovered matching key '{lc}' ↔ '{rc}' by value overlap")

    # Last resort: shared column name
    if not left_keys:
        shared = [c for c in l_cols if c in r_cols]
        if shared:
            left_keys.append(shared[0])
            right_keys.append(shared[0])
            reasons.append(f"matched shared column '{shared[0]}'")

    return left_keys, right_keys, norm_mode, date_grain, "; ".join(reasons) or "manual key confirmation recommended"


def suggest_join_plan(
    dataset_ids: list[str],
    base_dataset_id: str | None = None,
    goal_hint: str | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Auto-discover join keys, date/geo grain alignment, and pre-aggregation rules for 2-6 datasets."""
    unique_ids = list(dict.fromkeys(dataset_ids))
    if len(unique_ids) < 2:
        raise HTTPException(status_code=400, detail="Engineer requires at least 2 distinct datasets to build a join plan.")
    if len(unique_ids) > 6:
        raise HTTPException(status_code=400, detail="Engineer supports up to 6 datasets per unification pipeline.")

    details: dict[str, dict[str, Any]] = {}
    dfs: dict[str, pd.DataFrame] = {}
    maps: dict[str, dict[str, str]] = {}
    project_ids: set[str] = set()

    for did in unique_ids:
        ds = get_dataset_detail(did)
        assert_project_access(ds["project_id"], active_project_id, f"dataset '{did}'")
        project_ids.add(ds["project_id"])
        details[did] = ds
        dfs[did] = parquet_store.read_dataframe(ds["parquet_path"])
        maps[did] = get_dataset_mappings_dict(did)

    if len(project_ids) > 1:
        raise HTTPException(status_code=403, detail="Project isolation violation: all datasets in a join pipeline must belong to the same project.")

    # Select base dataset: explicit > dataset with revenue + date > largest row count
    if base_dataset_id and base_dataset_id in unique_ids:
        base_id = base_dataset_id
    else:
        def _base_score(did: str) -> tuple[int, int, int]:
            m_vals = set(maps[did].values())
            has_rev = 1 if "revenue" in m_vals else 0
            has_dt = 1 if details[did]["profile"].get("date_column") else 0
            return (has_rev, has_dt, int(details[did]["row_count"]))
        base_id = max(unique_ids, key=_base_score)

    right_ids = [did for did in unique_ids if did != base_id]
    base_ds = details[base_id]
    base_df = dfs[base_id]
    base_maps = maps[base_id]

    # Determine coarsest date grain across all temporal datasets in the pipeline
    grains_present: list[tuple[int, str]] = []
    for did in unique_ids:
        f = (details[did]["profile"].get("time_profile") or {}).get("inferred_frequency")
        if f and f.lower() in GRAIN_RANK:
            grains_present.append((GRAIN_RANK[f.lower()], CANONICAL_GRAIN[f.lower()]))
    target_date_grain = max(grains_present, key=lambda x: x[0])[1] if len({g for _, g in grains_present}) > 1 else None

    steps: list[dict[str, Any]] = []
    warnings: list[str] = []
    used_prefixes: set[str] = set()

    for idx, rid in enumerate(right_ids, start=1):
        rds = details[rid]
        rdf = dfs[rid]
        rmaps = maps[rid]
        l_keys, r_keys, norm_mode, step_grain, rationale = _pair_key_candidates(base_ds, base_df, base_maps, rds, rdf, rmaps)

        # Prefix right-side overlapping numeric columns cleanly so disparate channel metrics never collide
        overlap_non_keys = [c for c in rdf.columns if c in base_df.columns and c not in r_keys]
        prefix = ""
        if overlap_non_keys:
            cand = _short_prefix_from_name(rds["name"])
            if cand in used_prefixes:
                cand = f"{cand}_{idx}"
            used_prefixes.add(cand)
            prefix = f"{cand}_"

        effective_grain = target_date_grain or step_grain
        if not l_keys:
            warnings.append(f"Could not auto-detect join keys between '{base_ds['name']}' and '{rds['name']}'; select keys manually.")

        steps.append({
            "step_index": idx,
            "right_dataset_id": rid,
            "right_dataset_name": rds["name"],
            "join_type": "left",
            "left_keys": l_keys,
            "right_keys": r_keys,
            "date_rollup_grain": effective_grain if (l_keys and _is_date_col(base_df, l_keys[0], base_ds["profile"], base_maps)) else None,
            "normalize_keys": norm_mode,
            "aggregate_before_join": True,
            "column_prefix": prefix,
            "selected_columns": [],
            "rationale": rationale,
        })

    # Optional Gemini metadata-only refinement (strictly privacy-filtered, never sends raw rows!)
    reasoning_mode = "deterministic_fallback"
    notes = f"Unified {len(unique_ids)} datasets onto '{base_ds['name']}'" + (f" aligned to {target_date_grain} grain." if target_date_grain else ".")
    schema_summary = [
        {
            "dataset_id": did,
            "name": details[did]["name"],
            "rows": details[did]["row_count"],
            "date_column": details[did]["profile"].get("date_column"),
            "frequency": (details[did]["profile"].get("time_profile") or {}).get("inferred_frequency"),
            "columns": list(dfs[did].columns)[:20],
            "mappings": maps[did],
        }
        for did in unique_ids
    ]
    llm_plan, _, mode = llm_client.generate_json_with_manifest(
        ENGINEER_SUGGEST_PROMPT,
        {
            "goal_hint": goal_hint or "Unify disparate marketing, owned-channel, and sales datasets without metric inflation.",
            "datasets": schema_summary,
            "heuristic_plan": {"base_dataset_id": base_id, "target_date_grain": target_date_grain, "steps": steps},
        },
    )
    if llm_plan and isinstance(llm_plan, dict):
        reasoning_mode = mode
        if isinstance(llm_plan.get("notes"), str) and llm_plan["notes"].strip():
            notes = llm_plan["notes"].strip()
        # Accept valid LLM-suggested step refinements only if all dataset_ids & columns exist!
        llm_steps = llm_plan.get("steps")
        if isinstance(llm_steps, list) and len(llm_steps) == len(steps):
            validated = []
            valid_all = True
            for s_idx, ls in enumerate(llm_steps, start=1):
                rid = ls.get("right_dataset_id")
                if rid not in details or rid == base_id:
                    valid_all = False
                    break
                lk = [c for c in (ls.get("left_keys") or []) if c in base_df.columns]
                rk = [c for c in (ls.get("right_keys") or []) if c in dfs[rid].columns]
                if not lk or len(lk) != len(rk):
                    valid_all = False
                    break
                validated.append({
                    "step_index": s_idx,
                    "right_dataset_id": rid,
                    "right_dataset_name": details[rid]["name"],
                    "join_type": ls.get("join_type", "left") if ls.get("join_type") in ("left", "inner", "outer", "right") else "left",
                    "left_keys": lk,
                    "right_keys": rk,
                    "date_rollup_grain": ls.get("date_rollup_grain") or steps[s_idx - 1]["date_rollup_grain"],
                    "normalize_keys": ls.get("normalize_keys") or steps[s_idx - 1]["normalize_keys"],
                    "aggregate_before_join": bool(ls.get("aggregate_before_join", True)),
                    "column_prefix": str(ls.get("column_prefix") if ls.get("column_prefix") is not None else steps[s_idx - 1]["column_prefix"]),
                    "selected_columns": [],
                    "rationale": ls.get("rationale") or steps[s_idx - 1]["rationale"],
                })
            if valid_all:
                steps = validated

    return {
        "base_dataset_id": base_id,
        "base_dataset_name": base_ds["name"],
        "target_date_grain": target_date_grain,
        "steps": steps,
        "reasoning_mode": reasoning_mode,
        "notes": notes,
        "warnings": warnings,
    }


def execute_engineer_pipeline(
    spec: dict[str, Any],
    materialize: bool = False,
    output_name: str | None = None,
    save_recipe: bool = False,
    recipe_name: str | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Execute a multi-step Engineer unification pipeline with full grain alignment, key normalization & inflation auditing."""
    base_id = spec.get("base_dataset_id")
    steps = spec.get("steps") or []
    if not base_id or not steps:
        raise HTTPException(status_code=400, detail="Pipeline requires 'base_dataset_id' and at least one join step.")

    base_ds = get_dataset_detail(base_id)
    assert_project_access(base_ds["project_id"], active_project_id, f"base dataset '{base_id}'")
    project_id = base_ds["project_id"]
    base_maps = get_dataset_mappings_dict(base_id)
    current_df = parquet_store.read_dataframe(base_ds["parquet_path"])
    base_original_rows = int(len(current_df))

    # Capture original base numeric totals BEFORE any rollup/join for end-to-end inflation audit!
    base_num_cols = [c for c in current_df.columns if pd.api.types.is_numeric_dtype(current_df[c]) and not pd.api.types.is_bool_dtype(current_df[c])][:15]
    orig_base_totals = {c: float(current_df[c].sum(skipna=True)) for c in base_num_cols}

    # Optional initial base date grain rollup if target_date_grain is coarser than base frequency
    target_grain = spec.get("target_date_grain")
    base_date_col = base_ds["profile"].get("date_column")
    base_rolled_up = False
    if target_grain and base_date_col and base_date_col in current_df.columns:
        # Preserve all left_keys used across steps so downstream joins succeed!
        preserve_keys: list[str] = [base_date_col]
        for st in steps:
            for lk in (st.get("left_keys") or []):
                if lk in current_df.columns and lk not in preserve_keys:
                    preserve_keys.append(lk)
        current_df = _rollup_dataframe_by_keys(
            current_df,
            key_cols=preserve_keys,
            date_keys={base_date_col},
            date_grain=target_grain,
            norm_mode="none",
        )
        base_rolled_up = True

    step_audits: list[dict[str, Any]] = []
    all_warnings: list[str] = []
    joined_source_ids: list[str] = [base_id]

    for idx, st in enumerate(steps, start=1):
        rid = st.get("right_dataset_id")
        if not rid:
            raise HTTPException(status_code=400, detail=f"Step {idx} missing 'right_dataset_id'.")
        rds = get_dataset_detail(rid)
        assert_project_access(rds["project_id"], active_project_id, f"step {idx} dataset '{rid}'")
        if rds["project_id"] != project_id:
            raise HTTPException(status_code=403, detail="Project isolation violation: cannot join datasets across different projects.")

        joined_source_ids.append(rid)
        rmaps = get_dataset_mappings_dict(rid)
        rdf = parquet_store.read_dataframe(rds["parquet_path"])

        l_keys = [k for k in (st.get("left_keys") or []) if k in current_df.columns]
        r_keys = [k for k in (st.get("right_keys") or []) if k in rdf.columns]
        if not l_keys or len(l_keys) != len(r_keys):
            raise HTTPException(
                status_code=400,
                detail=f"Step {idx} ('{rds['name']}'): left_keys ({st.get('left_keys')}) and right_keys ({st.get('right_keys')}) must be valid and equal length.",
            )

        selected_cols = st.get("selected_columns") or []
        if selected_cols:
            keep = list(dict.fromkeys(r_keys + [c for c in selected_cols if c in rdf.columns]))
            rdf = rdf[keep].copy()

        norm_mode = st.get("normalize_keys") or "lower_strip"
        step_grain = st.get("date_rollup_grain") or target_grain
        agg_right = bool(st.get("aggregate_before_join", True))
        join_type = (st.get("join_type") or "left").lower()
        if join_type not in ("left", "inner", "outer", "right"):
            join_type = "left"

        # Identify which key pairs are dates
        date_pairs = [
            (lk, rk)
            for lk, rk in zip(l_keys, r_keys)
            if _is_date_col(current_df, lk, base_ds["profile"], base_maps) or _is_date_col(rdf, rk, rds["profile"], rmaps)
        ]
        left_date_keys = {lk for lk, _ in date_pairs}
        right_date_keys = {rk for _, rk in date_pairs}

        # Pre-aggregate right dataset by normalized join keys when enabled (prevents 1:N / N:M inflation!)
        right_rows_raw = int(len(rdf))
        if agg_right:
            rdf = _rollup_dataframe_by_keys(rdf, r_keys, right_date_keys, step_grain, norm_mode)

        # Prefix right-side non-key columns to prevent schema collisions across disparate channels
        raw_prefix = (st.get("column_prefix") or "").strip()
        prefix = sanitize_column_name(raw_prefix).rstrip("_") if raw_prefix else ""
        rename_map: dict[str, str] = {}
        for c in rdf.columns:
            if c in r_keys:
                continue
            if prefix:
                target_c = f"{prefix}_{c}" if not c.startswith(f"{prefix}_") else c
            elif c in current_df.columns:
                auto_p = _short_prefix_from_name(rds["name"])
                target_c = f"{auto_p}_{c}"
            else:
                target_c = c
            if target_c != c:
                rename_map[c] = target_c
        if rename_map:
            rdf = rdf.rename(columns=rename_map)

        # Create aligned normalized join helper columns
        l_work = current_df.copy()
        r_work = rdf.copy()
        helper_keys: list[str] = []
        for k_i, (lk, rk) in enumerate(zip(l_keys, r_keys)):
            hk = f"__eng_key_{idx}_{k_i}"
            is_d = lk in left_date_keys or rk in right_date_keys
            l_work[hk] = _normalize_key_series(l_work[lk], norm_mode, is_date=is_d, date_grain=step_grain if is_d else None)
            r_work[hk] = _normalize_key_series(r_work[rk], norm_mode, is_date=is_d, date_grain=step_grain if is_d else None)
            helper_keys.append(hk)

        l_has_dups = int(l_work.duplicated(subset=helper_keys).sum()) > 0
        r_has_dups = int(r_work.duplicated(subset=helper_keys).sum()) > 0
        cardinality = "1:1" if (not l_has_dups and not r_has_dups) else ("N:1" if (l_has_dups and not r_has_dups) else ("1:N" if (not l_has_dups and r_has_dups) else "N:M"))

        # Drop redundant right key columns that collide with left columns
        r_drop_keys = [rk for rk in r_keys if rk in l_work.columns]
        r_for_merge = r_work.drop(columns=r_drop_keys, errors="ignore")

        rows_before_step = int(len(l_work))
        merged = pd.merge(
            l_work,
            r_for_merge,
            on=helper_keys,
            how=join_type,
            suffixes=("", f"_s{idx}"),
            indicator="_eng_ind",
        )
        matched = int((merged["_eng_ind"] == "both").sum())
        unmatched_l = int((merged["_eng_ind"] == "left_only").sum())
        unmatched_r = int((merged["_eng_ind"] == "right_only").sum())
        merged = merged.drop(columns=["_eng_ind"] + helper_keys, errors="ignore")

        step_warnings: list[str] = []
        if len(merged) > rows_before_step and join_type == "left":
            step_warnings.append(
                f"Step {idx} ('{rds['name']}'): row count expanded from {rows_before_step:,} to {len(merged):,} ({cardinality} cardinality). Enable 'Aggregate before join' to prevent double-counting."
            )
        if matched == 0:
            step_warnings.append(f"Step {idx} ('{rds['name']}'): 0 matched rows! Check key columns, date ranges, or key normalization.")

        # Check metric inflation on base numeric columns after this step
        step_metric_deltas: list[dict[str, Any]] = []
        for col in base_num_cols:
            if col not in merged.columns:
                continue
            before_tot = float(current_df[col].sum(skipna=True))
            after_tot = float(merged[col].sum(skipna=True))
            pct = ((after_tot - before_tot) / abs(before_tot) * 100.0) if abs(before_tot) > 1e-9 else 0.0
            inflated = pct > 0.5
            step_metric_deltas.append({"column": col, "before_total": round(before_tot, 2), "after_total": round(after_tot, 2), "pct_change": round(pct, 2), "inflated": inflated})
            if inflated:
                step_warnings.append(f"Step {idx} metric inflation: '{col}' increased by {pct:+.2f}% ({before_tot:,.2f} -> {after_tot:,.2f}).")

        all_warnings.extend(step_warnings)
        step_audits.append({
            "step_index": idx,
            "right_dataset_id": rid,
            "right_dataset_name": rds["name"],
            "join_type": join_type,
            "left_keys": l_keys,
            "right_keys": r_keys,
            "date_rollup_grain": step_grain if date_pairs else None,
            "normalize_keys": norm_mode,
            "aggregate_before_join": agg_right,
            "right_rows_raw": right_rows_raw,
            "right_rows_after_agg": int(len(rdf)),
            "left_rows_before": rows_before_step,
            "result_rows": int(len(merged)),
            "row_delta": int(len(merged) - rows_before_step),
            "cardinality": cardinality,
            "matched_rows": matched,
            "match_rate_pct": round(matched / max(len(merged), 1) * 100.0, 2),
            "unmatched_left": unmatched_l,
            "unmatched_right": unmatched_r,
            "warnings": step_warnings,
            "metric_audit": step_metric_deltas[:8],
        })
        current_df = merged

    # End-to-end base metric preservation check
    final_metric_audit = []
    for col, orig_tot in orig_base_totals.items():
        if col in current_df.columns:
            final_tot = float(current_df[col].sum(skipna=True))
            pct = ((final_tot - orig_tot) / abs(orig_tot) * 100.0) if abs(orig_tot) > 1e-9 else 0.0
            final_metric_audit.append({
                "column": col,
                "original_base_total": round(orig_tot, 2),
                "final_unified_total": round(final_tot, 2),
                "pct_change": round(pct, 2),
                "inflated": pct > 0.5,
            })

    preview_rows = json.loads(current_df.head(30).to_json(orient="records", date_format="iso"))

    materialized = None
    if materialize:
        ds_name = (output_name or f"Unified: {base_ds['name']} + {len(steps)} source(s)").strip()
        materialized = ingest_dataframe(
            project_id=project_id,
            name=ds_name,
            source_filename=f"unified_{base_id}_{len(steps)}steps.parquet",
            file_format="parquet",
            df=current_df,
            lineage={
                "source": "engineer_pipeline",
                "base_dataset_id": base_id,
                "source_dataset_ids": joined_source_ids,
                "target_date_grain": target_grain,
                "base_rolled_up": base_rolled_up,
                "steps": steps,
            },
        )

    saved_recipe = None
    if save_recipe:
        saved_recipe = save_join_recipe(
            project_id=project_id,
            name=recipe_name or output_name or f"Join Recipe: {base_ds['name']} (+{len(steps)})",
            description=f"Multi-dataset Engineer pipeline unifying {len(joined_source_ids)} datasets",
            spec=spec,
            last_materialized_dataset_id=materialized["id"] if materialized else None,
        )

    return {
        "base_dataset_id": base_id,
        "base_dataset_name": base_ds["name"],
        "base_original_rows": base_original_rows,
        "base_rolled_up": base_rolled_up,
        "target_date_grain": target_grain,
        "final_rows": int(len(current_df)),
        "final_columns": int(len(current_df.columns)),
        "has_inflation_risk": any(m["inflated"] for m in final_metric_audit) or len(all_warnings) > 0,
        "warnings": all_warnings,
        "step_audits": step_audits,
        "final_metric_audit": final_metric_audit,
        "preview_columns": list(current_df.columns),
        "preview_rows": preview_rows,
        "materialized_dataset": materialized,
        "saved_recipe": saved_recipe,
    }


def save_join_recipe(
    project_id: str,
    name: str,
    description: str,
    spec: dict[str, Any],
    last_materialized_dataset_id: str | None = None,
) -> dict[str, Any]:
    rid = db.new_id("jrec")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO join_recipes (id, project_id, name, description, spec_json, last_materialized_dataset_id, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (rid, project_id, name, description, json.dumps(spec), last_materialized_dataset_id, now, now),
        )
        row = conn.execute("SELECT * FROM join_recipes WHERE id = ?", (rid,)).fetchone()
    d = dict(row)
    d["spec"] = json.loads(d.pop("spec_json"))
    return d


def list_join_recipes(project_id: str | None = None) -> list[dict[str, Any]]:
    with db.connect() as conn:
        if project_id:
            rows = conn.execute("SELECT * FROM join_recipes WHERE project_id = ? ORDER BY updated_at DESC", (project_id,)).fetchall()
        else:
            rows = conn.execute("SELECT * FROM join_recipes ORDER BY updated_at DESC").fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["spec"] = json.loads(d.pop("spec_json"))
        out.append(d)
    return out


def run_join_recipe(
    recipe_id: str,
    dataset_overrides: dict[str, str] | None = None,
    materialize: bool = True,
    output_name: str | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM join_recipes WHERE id = ?", (recipe_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Join recipe '{recipe_id}' not found.")
    assert_project_access(row["project_id"], active_project_id, f"join recipe '{recipe_id}'")
    spec = json.loads(row["spec_json"])
    overrides = dataset_overrides or {}
    if spec.get("base_dataset_id") in overrides:
        spec["base_dataset_id"] = overrides[spec["base_dataset_id"]]
    for st in spec.get("steps", []):
        if st.get("right_dataset_id") in overrides:
            st["right_dataset_id"] = overrides[st["right_dataset_id"]]
    res = execute_engineer_pipeline(
        spec,
        materialize=materialize,
        output_name=output_name or f"{row['name']} (Re-run)",
        save_recipe=False,
        active_project_id=active_project_id,
    )
    if res.get("materialized_dataset"):
        with db.connect() as conn:
            conn.execute(
                "UPDATE join_recipes SET last_materialized_dataset_id = ?, updated_at = ? WHERE id = ?",
                (res["materialized_dataset"]["id"], utc_now_iso(), recipe_id),
            )
    return res
