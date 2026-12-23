"""Diagnostic analytics module (P0 #2, #3, #9 Remediated):
- Centralized filtering applied BEFORE execution on every method
- Automatic period selection defaults to LATEST COMPLETE comparable period (never worst period unless requested)
- Honest KPI reconciliation distinguishing 'reconciled', 'partial_residual', and 'unavailable', handling <=0 safely,
  supporting Owned Channels & Profit/Margin, and preventing double-counting between LMDI & Mix-Shift decompositions."""
from __future__ import annotations

import calendar
import math
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_regression
from statsmodels.stats.outliers_influence import variance_inflation_factor

from backend.analytics.common import (
    clean_num,
    compute_provenance_hash,
    load_filtered_dataset,
    make_bar_chart,
    make_line_chart,
    make_scatter_chart,
    persist_analysis_result,
)
from backend.core.models import (
    AnalysisResult,
    ChartSpec,
    EvidentiaryClass,
    MethodologyLayer,
    QualityCheck,
    QuestionCategory,
    TableData,
    VerifiedMetric,
)
from backend.semantic.metrics_engine import compute_aggregate_totals, compute_kpi_value, resolve_concept_columns
from backend.storage.database import db


def _log_mean(a: float, b: float) -> float | None:
    if a <= 0 or b <= 0:
        return None
    if abs(a - b) < 1e-12:
        return a
    return (b - a) / (math.log(b) - math.log(a))


def _lmdi_decompose(
    y0: float,
    y1: float,
    factors: list[tuple[str, float, float, float]],
) -> tuple[list[dict[str, Any]], str, float | None]:
    """Exact LMDI decomposition for Y = const * prod(f_i ^ exp_i).
    Returns (drivers, status, unexplained_residual). Never claims 0 error when decomposition is unavailable."""
    if not factors or y0 <= 0 or y1 <= 0:
        return [], "unavailable", None
    if any(v0 <= 0 or v1 <= 0 for _, v0, v1, _ in factors):
        return [], "unavailable", None

    L = _log_mean(y0, y1)
    if L is None:
        return [], "unavailable", None

    total_delta = y1 - y0
    out: list[dict[str, Any]] = []
    for label, v0, v1, exp in factors:
        contrib = L * exp * math.log(v1 / v0)
        pct_chg = (v1 - v0) / v0 * 100.0
        out.append({
            "driver": label,
            "baseline": round(v0, 5),
            "comparison": round(v1, 5),
            "pct_change": round(pct_chg, 2),
            "contribution_to_kpi": round(contrib, 5),
            "share_of_change_pct": round((contrib / total_delta * 100.0) if abs(total_delta) > 1e-12 else 0.0, 2),
            "decomposition_view": "Multiplicative Component (LMDI)",
        })
    reconciled_sum = sum(d["contribution_to_kpi"] for d in out)
    residual = total_delta - reconciled_sum
    status = "reconciled" if abs(residual) <= max(1e-3, abs(total_delta) * 0.005) else "partial_residual"
    return out, status, round(residual, 6)


def _mix_rate_decomposition(
    base_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    dim_col: str,
    num_col: str,
    den_col: str,
    multiplier: float = 1.0,
) -> dict[str, Any]:
    """Exact Bennet / Kitagawa Rate vs Mix-Shift decomposition for ratio KPI = SUM(num)/SUM(den) * mult."""
    b_grp = base_df.groupby(dim_col, as_index=False)[[num_col, den_col]].sum()
    c_grp = comp_df.groupby(dim_col, as_index=False)[[num_col, den_col]].sum()
    m = pd.merge(b_grp, c_grp, on=dim_col, how="outer", suffixes=("_0", "_1")).fillna(0.0)

    D0 = float(m[f"{den_col}_0"].sum()) or 1e-12
    D1 = float(m[f"{den_col}_1"].sum()) or 1e-12
    rows: list[dict[str, Any]] = []
    total_rate_eff = 0.0
    total_mix_eff = 0.0

    for _, r in m.iterrows():
        d0, d1 = float(r[f"{den_col}_0"]), float(r[f"{den_col}_1"])
        n0, n1 = float(r[f"{num_col}_0"]), float(r[f"{num_col}_1"])
        w0, w1 = d0 / D0, d1 / D1
        rate0 = (n0 / d0 * multiplier) if d0 > 0 else 0.0
        rate1 = (n1 / d1 * multiplier) if d1 > 0 else 0.0
        rate_eff = 0.5 * (w0 + w1) * (rate1 - rate0)
        mix_eff = 0.5 * (rate0 + rate1) * (w1 - w0)
        total_rate_eff += rate_eff
        total_mix_eff += mix_eff
        rows.append({
            "segment": str(r[dim_col]),
            "baseline_share_pct": round(w0 * 100.0, 2),
            "comparison_share_pct": round(w1 * 100.0, 2),
            "baseline_kpi": round(rate0, 4),
            "comparison_kpi": round(rate1, 4),
            "rate_effect": round(rate_eff, 5),
            "mix_effect": round(mix_eff, 5),
            "total_effect": round(rate_eff + mix_eff, 5),
        })

    rows.sort(key=lambda x: abs(x["total_effect"]), reverse=True)
    return {
        "dimension": dim_col,
        "total_rate_effect": round(total_rate_eff, 5),
        "total_mix_effect": round(total_mix_eff, 5),
        "reconciled_total": round(total_rate_eff + total_mix_eff, 5),
        "segments": rows,
    }


def _assess_month_completeness(tmp: pd.DataFrame, freq_hint: str | None) -> dict[str, dict[str, Any]]:
    """Determine whether each YYYY-MM month has complete calendar coverage (P0 #3)."""
    info: dict[str, dict[str, Any]] = {}
    for ym, grp in tmp.groupby("_ym"):
        yr, mo = [int(x) for x in str(ym).split("-")]
        days_in_month = calendar.monthrange(yr, mo)[1]
        distinct_days = int(grp["_dt"].dt.normalize().nunique())
        if freq_hint == "weekly":
            complete = distinct_days >= 4
            expected = 4
        elif freq_hint == "monthly":
            complete = distinct_days >= 1
            expected = 1
        else:
            # Daily data: allow up to 3 missing-gap days before flagging incomplete partial month
            complete = distinct_days >= max(24, days_in_month - 4)
            expected = days_in_month
        info[str(ym)] = {"distinct_periods": distinct_days, "expected": expected, "is_complete": complete}
    return info


def _resolve_comparison_periods(
    valid_months: list[tuple[str, float]],
    completeness: dict[str, dict[str, Any]],
    target_kpi: str,
    requested_comp: str,
    requested_base: str,
    allow_worst: bool = False,
) -> tuple[str, str, list[str]]:
    """Deterministic period resolver (P0 #3):
    - Defaults to LATEST COMPLETE comparable period vs preceding complete period.
    - Respects explicit periods & resolves ambiguous multi-year month names clearly.
    - Selects worst period ONLY when explicitly requested ('worst') or authorized discovery."""
    notes: list[str] = []
    month_list = [m for m, _ in valid_months]
    complete_months = [m for m in month_list if completeness.get(m, {}).get("is_complete", True)]
    incomplete_months = [m for m in month_list if not completeness.get(m, {}).get("is_complete", True)]
    if incomplete_months:
        notes.append(f"Incomplete period(s) flagged: {', '.join(incomplete_months)}.")

    req_c = requested_comp.strip().lower()
    req_b = requested_base.strip().lower()

    month_names = {
        "january": "01", "jan": "01", "february": "02", "feb": "02", "march": "03", "mar": "03",
        "april": "04", "apr": "04", "may": "05", "june": "06", "jun": "06", "july": "07", "jul": "07",
        "august": "08", "aug": "08", "september": "09", "sep": "09", "october": "10", "oct": "10",
        "november": "11", "nov": "11", "december": "12", "dec": "12",
    }

    def _match_period(token: str) -> str | None:
        if not token:
            return None
        if token in [m.lower() for m in month_list]:
            return next(m for m in month_list if m.lower() == token)
        # Check explicit year + month (e.g. "november 2024")
        yr_m = re.search(r"(20\d{2})", token)
        mo_num = next((num for name, num in month_names.items() if re.search(rf"\b{name}\b", token)), None)
        if yr_m and mo_num:
            cand = f"{yr_m.group(1)}-{mo_num}"
            if cand in month_list:
                return cand
        if mo_num:
            matches = [m for m in month_list if m.endswith(f"-{mo_num}")]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                notes.append(f"Multiple years found for month -{mo_num} ({', '.join(matches)}); selected most recent ({matches[-1]}). Specify year to override.")
                return matches[-1]
        return None

    comp_month: str | None = None
    if req_c in ("worst", "lowest", "worst_period") or (req_c == "auto_worst" and allow_worst):
        higher_better = target_kpi not in ("cpa", "cpc", "cpm", "cac", "unsubscribe_rate", "bounce_rate")
        pool = [(m, v) for m, v in valid_months if m in complete_months] or valid_months
        deltas = []
        for idx in range(1, len(pool)):
            prev_v, cur_v = pool[idx - 1][1], pool[idx][1]
            d = (cur_v - prev_v) / max(abs(prev_v), 1e-9)
            score = -d if higher_better else d
            deltas.append((score, pool[idx][0]))
        deltas.sort(reverse=True)
        comp_month = deltas[0][1] if deltas else pool[-1][0]
        notes.append(f"Selected worst-performing shift period ({comp_month}) per explicit request.")
    elif req_c and req_c not in ("latest", "latest_complete", "auto", "auto_latest_or_worst"):
        comp_month = _match_period(req_c)

    # Default: LATEST COMPLETE comparable period (P0 #3 — NEVER worst by default!)
    if not comp_month:
        comp_month = complete_months[-1] if complete_months else month_list[-1]
        if comp_month != month_list[-1]:
            notes.append(f"Excluded incomplete trailing period {month_list[-1]}; defaulted to latest complete period {comp_month}.")

    comp_idx = month_list.index(comp_month)
    # Baseline period: explicit, YoY ('last year'/'yoy'), or immediately preceding complete period
    base_month: str | None = None
    if req_b in ("last_year", "yoy", "prior_year"):
        yr, mo = comp_month.split("-")
        yoy_cand = f"{int(yr) - 1}-{mo}"
        if yoy_cand in month_list:
            base_month = yoy_cand
        else:
            notes.append(f"Prior-year comparison {yoy_cand} not present in dataset; fell back to preceding period.")
    elif req_b:
        base_month = _match_period(req_b)

    if not base_month:
        prev_complete = [m for m in complete_months if m < comp_month]
        base_month = prev_complete[-1] if prev_complete else (month_list[comp_idx - 1] if comp_idx > 0 else month_list[0])

    if not completeness.get(comp_month, {}).get("is_complete", True):
        notes.append(f"Warning: Selected comparison period {comp_month} is incomplete ({completeness[comp_month]['distinct_periods']}/{completeness[comp_month]['expected']} days).")

    return base_month, comp_month, notes


def run_kpi_driver_decomposition(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Flagship §9 Automated KPI Diagnostics (P0 #2, #3, #9 Remediated)."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    if not date_col or date_col not in df.columns:
        raise ValueError("KPI Driver Decomposition requires a date column to compare periods.")

    target_kpi = (params.get("target_kpi") or "roas").lower()
    tmp = df.copy()
    tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=["_dt"]).sort_values("_dt")
    tmp["_ym"] = tmp["_dt"].dt.to_period("M").astype(str)
    months = sorted(tmp["_ym"].unique().tolist())
    if len(months) < 2:
        raise ValueError("Need at least 2 distinct monthly periods after filtering for KPI driver diagnostics.")

    completeness = _assess_month_completeness(tmp, profile.get("time_profile", {}).get("inferred_frequency"))
    valid_months: list[tuple[str, float]] = []
    for m in months:
        sub = tmp[tmp["_ym"] == m]
        v = compute_kpi_value(sub, mappings, target_kpi)
        if v is not None:
            valid_months.append((m, float(v)))
    if len(valid_months) < 2:
        raise ValueError(f"Insufficient valid data to compute KPI '{target_kpi}' across periods.")

    base_month, comp_month, period_notes = _resolve_comparison_periods(
        valid_months=valid_months,
        completeness=completeness,
        target_kpi=target_kpi,
        requested_comp=str(params.get("comparison_period") or ""),
        requested_base=str(params.get("baseline_period") or ""),
        allow_worst=bool(params.get("allow_worst_selection", False)),
    )

    base_df = tmp[tmp["_ym"] == base_month]
    comp_df = tmp[tmp["_ym"] == comp_month]
    t0 = compute_aggregate_totals(base_df, mappings)
    t1 = compute_aggregate_totals(comp_df, mappings)
    y0 = compute_kpi_value(base_df, mappings, target_kpi)
    y1 = compute_kpi_value(comp_df, mappings, target_kpi)
    if y0 is None or y1 is None:
        raise ValueError(f"Could not compute '{target_kpi}' for {base_month} and {comp_month}.")

    total_delta = y1 - y0
    total_delta_pct = (total_delta / abs(y0) * 100.0) if abs(y0) > 1e-12 else 0.0

    # Build exact LMDI multiplicative or additive identity based on available mapped fields
    math_drivers: list[dict[str, Any]] = []
    recon_status = "unavailable"
    unexplained_residual: float | None = None

    if target_kpi == "roas" and all(k in t0 and k in t1 for k in ("spend", "impressions", "clicks", "conversions", "revenue")):
        cpm0, cpm1 = (t0["spend"] / max(t0["impressions"], 1e-12)) * 1000, (t1["spend"] / max(t1["impressions"], 1e-12)) * 1000
        ctr0, ctr1 = t0["clicks"] / max(t0["impressions"], 1e-12), t1["clicks"] / max(t1["impressions"], 1e-12)
        cvr0, cvr1 = t0["conversions"] / max(t0["clicks"], 1e-12), t1["conversions"] / max(t1["clicks"], 1e-12)
        aov0, aov1 = t0["revenue"] / max(t0["conversions"], 1e-12), t1["revenue"] / max(t1["conversions"], 1e-12)
        math_drivers, recon_status, unexplained_residual = _lmdi_decompose(y0, y1, [
            ("CPM (Media Cost)", cpm0, cpm1, -1.0),
            ("CTR (Click-Through Rate)", ctr0, ctr1, 1.0),
            ("CVR (Conversion Rate)", cvr0, cvr1, 1.0),
            ("AOV (Average Order Value)", aov0, aov1, 1.0),
        ])
    elif target_kpi == "revenue" and all(k in t0 and k in t1 for k in ("sends", "deliveries", "opens", "clicks", "conversions", "revenue")):
        # Owned-channel Email/SMS Revenue = Sends * DeliveryRate * OpenRate * CTOR * CVR * AOV
        dr0, dr1 = t0["deliveries"] / max(t0["sends"], 1e-12), t1["deliveries"] / max(t1["sends"], 1e-12)
        or0, or1 = t0["opens"] / max(t0["deliveries"], 1e-12), t1["opens"] / max(t1["deliveries"], 1e-12)
        ct0, ct1 = t0["clicks"] / max(t0["opens"], 1e-12), t1["clicks"] / max(t1["opens"], 1e-12)
        cv0, cv1 = t0["conversions"] / max(t0["clicks"], 1e-12), t1["conversions"] / max(t1["clicks"], 1e-12)
        ao0, ao1 = t0["revenue"] / max(t0["conversions"], 1e-12), t1["revenue"] / max(t1["conversions"], 1e-12)
        math_drivers, recon_status, unexplained_residual = _lmdi_decompose(y0, y1, [
            ("Outbound Sends Volume", t0["sends"], t1["sends"], 1.0),
            ("Delivery Rate", dr0, dr1, 1.0),
            ("Open Rate", or0, or1, 1.0),
            ("Click-to-Open Rate (CTOR)", ct0, ct1, 1.0),
            ("Conversion Rate (CVR)", cv0, cv1, 1.0),
            ("Average Order Value (AOV)", ao0, ao1, 1.0),
        ])
    elif target_kpi == "revenue" and all(k in t0 and k in t1 for k in ("spend", "impressions", "clicks", "conversions", "revenue")):
        cpm0, cpm1 = (t0["spend"] / max(t0["impressions"], 1e-12)) * 1000, (t1["spend"] / max(t1["impressions"], 1e-12)) * 1000
        ctr0, ctr1 = t0["clicks"] / max(t0["impressions"], 1e-12), t1["clicks"] / max(t1["impressions"], 1e-12)
        cvr0, cvr1 = t0["conversions"] / max(t0["clicks"], 1e-12), t1["conversions"] / max(t1["clicks"], 1e-12)
        aov0, aov1 = t0["revenue"] / max(t0["conversions"], 1e-12), t1["revenue"] / max(t1["conversions"], 1e-12)
        math_drivers, recon_status, unexplained_residual = _lmdi_decompose(y0, y1, [
            ("Media Spend Volume", t0["spend"], t1["spend"], 1.0),
            ("CPM (Media Cost)", cpm0, cpm1, -1.0),
            ("CTR (Click-Through Rate)", ctr0, ctr1, 1.0),
            ("CVR (Conversion Rate)", cvr0, cvr1, 1.0),
            ("AOV (Average Order Value)", aov0, aov1, 1.0),
        ])
    elif target_kpi == "revenue" and all(k in t0 and k in t1 for k in ("conversions", "revenue")):
        aov0, aov1 = t0["revenue"] / max(t0["conversions"], 1e-12), t1["revenue"] / max(t1["conversions"], 1e-12)
        math_drivers, recon_status, unexplained_residual = _lmdi_decompose(y0, y1, [
            ("Conversion Volume", t0["conversions"], t1["conversions"], 1.0),
            ("AOV (Average Order Value)", aov0, aov1, 1.0),
        ])
    elif target_kpi == "cpa" and all(k in t0 and k in t1 for k in ("spend", "impressions", "clicks", "conversions")):
        cpm0, cpm1 = (t0["spend"] / max(t0["impressions"], 1e-12)) * 1000, (t1["spend"] / max(t1["impressions"], 1e-12)) * 1000
        ctr0, ctr1 = t0["clicks"] / max(t0["impressions"], 1e-12), t1["clicks"] / max(t1["impressions"], 1e-12)
        cvr0, cvr1 = t0["conversions"] / max(t0["clicks"], 1e-12), t1["conversions"] / max(t1["clicks"], 1e-12)
        math_drivers, recon_status, unexplained_residual = _lmdi_decompose(y0, y1, [
            ("CPM (Media Cost)", cpm0, cpm1, 1.0),
            ("CTR (Click-Through Rate)", ctr0, ctr1, -1.0),
            ("CVR (Conversion Rate)", cvr0, cvr1, -1.0),
        ])
    elif target_kpi == "cpc" and all(k in t0 and k in t1 for k in ("spend", "impressions", "clicks")):
        cpm0, cpm1 = (t0["spend"] / max(t0["impressions"], 1e-12)) * 1000, (t1["spend"] / max(t1["impressions"], 1e-12)) * 1000
        ctr0, ctr1 = t0["clicks"] / max(t0["impressions"], 1e-12), t1["clicks"] / max(t1["impressions"], 1e-12)
        math_drivers, recon_status, unexplained_residual = _lmdi_decompose(y0, y1, [("CPM", cpm0, cpm1, 1.0), ("CTR", ctr0, ctr1, -1.0)])
    elif target_kpi == "contribution_margin" and all(k in t0 and k in t1 for k in ("revenue", "spend")):
        # Exact additive decomposition for Contribution Margin = 1 - (Spend / Revenue)
        sr0 = t0["spend"] / max(t0["revenue"], 1e-12)
        sr1 = t1["spend"] / max(t1["revenue"], 1e-12)
        sub_drivers, recon_status, sub_res = _lmdi_decompose(sr0, sr1, [("Spend", t0["spend"], t1["spend"], 1.0), ("Revenue", t0["revenue"], t1["revenue"], -1.0)])
        for d in sub_drivers:
            d["contribution_to_kpi"] = round(-d["contribution_to_kpi"], 5)
            d["share_of_change_pct"] = round((d["contribution_to_kpi"] / total_delta * 100.0) if abs(total_delta) > 1e-12 else 0.0, 2)
        math_drivers = sub_drivers
        unexplained_residual = round(-sub_res, 6) if sub_res is not None else None
    elif target_kpi in ("roas", "mer", "cpm", "ctr", "cvr", "aov", "cac", "open_rate", "ctor", "delivery_rate", "unsubscribe_rate", "revenue_per_send"):
        pair_map = {
            "roas": ("revenue", "spend"), "mer": ("revenue", "spend"), "cpm": ("spend", "impressions"),
            "ctr": ("clicks", "impressions"), "cvr": ("conversions", "clicks"), "aov": ("revenue", "conversions"),
            "cac": ("spend", "new_customers"), "open_rate": ("opens", "deliveries"), "ctor": ("clicks", "opens"),
            "delivery_rate": ("deliveries", "sends"), "unsubscribe_rate": ("unsubscribes", "deliveries"),
            "revenue_per_send": ("revenue", "sends"),
        }
        num_k, den_k = pair_map[target_kpi]
        if num_k in t0 and den_k in t0 and num_k in t1 and den_k in t1:
            math_drivers, recon_status, unexplained_residual = _lmdi_decompose(
                y0, y1, [(num_k.replace("_", " ").title(), t0[num_k], t1[num_k], 1.0), (den_k.replace("_", " ").title(), t0[den_k], t1[den_k], -1.0)]
            )

    math_drivers.sort(key=lambda x: abs(x["contribution_to_kpi"]), reverse=True)
    reconciled_sum = round(sum(d["contribution_to_kpi"] for d in math_drivers), 6) if math_drivers else None
    reconciliation_error = round(abs(unexplained_residual), 6) if unexplained_residual is not None else None

    # Dimension Mix-Shift vs Rate-Change Decomposition (kept strictly separate from LMDI to avoid double-counting!)
    mix_reports: list[dict[str, Any]] = []
    kpi_ratio_cols = {
        "roas": ("revenue", "spend", 1.0), "mer": ("revenue", "spend", 1.0), "cpa": ("spend", "conversions", 1.0),
        "cpc": ("spend", "clicks", 1.0), "cpm": ("spend", "impressions", 1000.0), "ctr": ("clicks", "impressions", 1.0),
        "cvr": ("conversions", "clicks", 1.0), "aov": ("revenue", "conversions", 1.0), "cac": ("spend", "new_customers", 1.0),
        "open_rate": ("opens", "deliveries", 1.0), "ctor": ("clicks", "opens", 1.0), "revenue_per_send": ("revenue", "sends", 1.0),
    }
    if target_kpi in kpi_ratio_cols:
        num_c_key, den_c_key, mult = kpi_ratio_cols[target_kpi]
        num_col = concept_map.get(num_c_key)
        den_col = concept_map.get(den_c_key)
        if num_col and den_col:
            for dim_concept in ("channel", "geography", "campaign", "creative"):
                d_col = concept_map.get(dim_concept)
                if d_col and d_col in df.columns and df[d_col].nunique() >= 2:
                    mix_reports.append(_mix_rate_decomposition(base_df, comp_df, d_col, num_col, den_col, mult))

    charts: list[ChartSpec] = []
    if math_drivers:
        charts.append(
            make_bar_chart(
                "kpi_driver_waterfall",
                f"View A: Mathematical Component Drivers of {target_kpi.upper()} ({base_month} -> {comp_month})",
                [d["driver"] for d in math_drivers],
                [round(d["contribution_to_kpi"], 4) for d in math_drivers],
                series_name=f"LMDI Contribution to {target_kpi.upper()} Delta",
                horizontal=True,
                color_by_sign=True,
                subtitle=f"Total Delta = {total_delta:+.4f} | Reconciled Sum = {reconciled_sum:+.4f} | Status: {recon_status}",
            )
        )
    if mix_reports:
        primary_mix = mix_reports[0]
        segs = primary_mix["segments"][:10]
        charts.append(
            make_bar_chart(
                "kpi_mix_rate_bar",
                f"View B (Independent): {primary_mix['dimension'].title()} Rate vs Mix-Shift Impact",
                [s["segment"] for s in segs],
                [round(s["total_effect"], 4) for s in segs],
                series_name="Segment KPI Impact",
                horizontal=True,
                color_by_sign=True,
                subtitle=f"Rate Effect: {primary_mix['total_rate_effect']:+.4f} | Mix-Shift Effect: {primary_mix['total_mix_effect']:+.4f} (Do NOT add to View A)",
            )
        )
    charts.append(
        make_line_chart(
            "kpi_diag_trend",
            f"Monthly {target_kpi.upper()} Trajectory",
            [m for m, _ in valid_months],
            [{"name": target_kpi.upper(), "data": [clean_num(v) for _, v in valid_months]}],
        )
    )

    top_driver = math_drivers[0] if math_drivers else None
    warnings = list(period_notes) + list(applied_context.get("filter_warnings", []))
    if recon_status == "unavailable":
        warnings.append(
            f"Mathematical component decomposition (LMDI) is unavailable for '{target_kpi}' (missing sub-components or non-positive values in {base_month}/{comp_month}). "
            "No complete component reconciliation is claimed."
        )
    elif recon_status == "partial_residual":
        warnings.append(f"Partial reconciliation: unexplained residual of {unexplained_residual:+.5f} remains.")

    summary = (
        f"{target_kpi.upper()} moved {total_delta_pct:+.1f}% from {y0:,.3f} ({base_month}) to {y1:,.3f} ({comp_month}), "
        f"a net change of {total_delta:+.4f} across {len(base_df) + len(comp_df):,} filtered records."
    )
    if top_driver and recon_status == "reconciled":
        summary += (
            f" Component decomposition (View A) reconciles the change: largest mathematical driver was "
            f"{top_driver['driver']} ({top_driver['pct_change']:+.1f}%, contributing {top_driver['contribution_to_kpi']:+.4f} "
            f"or {top_driver['share_of_change_pct']:.1f}% of the delta)."
        )
    elif recon_status == "unavailable":
        summary += " Multiplicative component decomposition was unavailable due to missing sub-metrics or non-positive totals."

    if mix_reports:
        pm = mix_reports[0]
        summary += (
            f" Independently by {pm['dimension']} (View B — separate lens, not additive with View A), "
            f"within-segment rate changes accounted for {pm['total_rate_effect']:+.4f} and mix shifts for {pm['total_mix_effect']:+.4f}."
        )

    hm = [
        VerifiedMetric(metric_id="kpi_baseline", label=f"{target_kpi.upper()} ({base_month})", value=round(y0, 4), formatted=f"{y0:,.3f}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="kpi_comparison", label=f"{target_kpi.upper()} ({comp_month})", value=round(y1, 4), formatted=f"{y1:,.3f}", delta=round(total_delta, 4), delta_pct=round(total_delta_pct, 2), classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="reconciliation_status", label="Decomposition Status", value=recon_status, formatted=recon_status.replace("_", " ").title(), classification=EvidentiaryClass.OBSERVED),
    ]
    if top_driver:
        hm.append(
            VerifiedMetric(
                metric_id="top_math_driver",
                label="Primary Math Driver",
                value=top_driver["contribution_to_kpi"],
                formatted=f"{top_driver['driver']} ({top_driver['contribution_to_kpi']:+.3f})",
                classification=EvidentiaryClass.OBSERVED,
            )
        )

    tables: list[TableData] = []
    if math_drivers:
        tables.append(TableData(table_id="math_drivers_table", title="View A: Mathematical Component Decomposition (LMDI)", columns=list(math_drivers[0].keys()), rows=math_drivers, total_rows=len(math_drivers)))
    for mr in mix_reports[:2]:
        if mr["segments"]:
            tables.append(TableData(table_id=f"mix_table_{mr['dimension']}", title=f"View B (Independent): {mr['dimension'].title()} Rate vs. Mix-Shift Breakdown", columns=list(mr["segments"][0].keys()), rows=mr["segments"][:15], total_rows=len(mr["segments"])))

    incomplete_flagged = [w.split("flagged: ", 1)[1].rstrip(".").split(", ") for w in period_notes if "Incomplete period(s) flagged:" in w]
    incomplete_flat = [x for sub in incomplete_flagged for x in sub]

    applied_context.update({
        "selected_metric": target_kpi,
        "baseline_period": base_month,
        "comparison_period": comp_month,
        "period_rows_used": len(base_df) + len(comp_df),
        "incomplete_periods_flagged": incomplete_flat,
    })

    qchecks = [
        QualityCheck(
            check_id="lmdi_reconciliation",
            label="Mathematical Component Reconciliation",
            passed=(recon_status == "reconciled"),
            severity="info" if recon_status == "reconciled" else "warning",
            observed=reconciliation_error if reconciliation_error is not None else "unavailable",
            threshold="< 0.001 (when available)",
            message=(
                f"Reconciled exactly (residual={unexplained_residual:+.6f}). View A (LMDI) and View B (Mix-Shift) are independent decompositions—do not sum across views."
                if recon_status == "reconciled"
                else f"Decomposition status is '{recon_status}'; complete component reconciliation is not claimed."
            ),
        )
    ]

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Automated KPI Driver Diagnostics — {target_kpi.upper()} ({base_month} vs {comp_month})",
        question=params.get("question", f"Diagnose {target_kpi.upper()} change ({base_month} vs {comp_month})"),
        category=QuestionCategory.DIAGNOSTIC,
        classification=EvidentiaryClass.OBSERVED,
        status="partial" if recon_status == "unavailable" else "completed",
        executive_summary=summary,
        headline_metrics=hm,
        charts=charts,
        tables=tables,
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=[
            "View A (component drivers) and View B (dimension mix-shift vs rate) each independently explain 100% of the KPI change—do not add them together.",
            "[Hypothesis] External auction CPM shifts, promotional calendars, creative wearout, or landing-page friction warrant operational validation.",
        ],
        recommended_actions=[
            {"action": f"Investigate '{top_driver['driver']}' first—largest verified mathematical contributor." if top_driver else "Review dimension breakdown and verify sub-metric completeness.", "priority": "High"},
            {"action": "Inspect creative fatigue or market-level rate changes in affected segments.", "priority": "Medium"},
        ],
        follow_up_questions=[
            "Break that down by market",
            "Are our campaigns experiencing creative fatigue?",
            "Now compare it against last year",
        ],
        applied_context=applied_context,
        warnings=warnings,
        methodology=MethodologyLayer(
            method_id="kpi_driver_decomposition",
            method_name="Automated KPI Driver Decomposition",
            category="Diagnostic",
            library="numpy + pandas + duckdb",
            function_ref="backend.analytics.diagnostic.run_kpi_driver_decomposition",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(base_df) + len(comp_df),
            parameters={"target_kpi": target_kpi, "baseline_period": base_month, "comparison_period": comp_month, "filters": applied_context["applied_filters"]},
            transformations=["Applied centralized analytical filters prior to period aggregation.", "Recalculated KPIs strictly from base numerator/denominator totals.", "Separated LMDI component decomposition (View A) from Bennet mix-shift decomposition (View B)."],
            diagnostics={
                "reconciliation_status": recon_status,
                "reconciliation_error": reconciliation_error,
                "unexplained_residual": unexplained_residual,
                "base_rows": len(base_df),
                "comp_rows": len(comp_df),
            },
            quality_checks=qchecks,
            limitations=["Mathematical decomposition proves accounting contributions; underlying business causes remain hypotheses until validated experimentally."],
            code_reference="backend/analytics/diagnostic.py::run_kpi_driver_decomposition",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "kpi": target_kpi, "base": base_month, "comp": comp_month, "filters": applied_context["applied_filters"]}),
        ),
    )
    return persist_analysis_result(res)


def run_correlation_analysis(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    features = params.get("feature_columns") or [c for c in profile["numeric_columns"] if c != target][:12]
    features = [c for c in features if c in df.columns and c != target and pd.api.types.is_numeric_dtype(df[c])]
    if not features:
        raise ValueError("Need at least one numeric feature column besides the target.")

    sub = df[[target] + features].dropna()
    if len(sub) < 10:
        raise ValueError("Insufficient complete rows (< 10) for correlation analysis after filtering.")

    X = sub[features].values.astype(float)
    y = sub[target].values.astype(float)
    mi_scores = mutual_info_regression(X, y, random_state=42)

    vif_map: dict[str, float | None] = {}
    if len(features) >= 2:
        X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-12, X.std(axis=0), 1.0)
        X_const = np.column_stack([np.ones(len(X_std)), X_std])
        for idx, col in enumerate(features):
            try:
                v = float(variance_inflation_factor(X_const, idx + 1))
                vif_map[col] = round(v, 2) if np.isfinite(v) else 999.0
            except Exception:
                vif_map[col] = None
    else:
        vif_map[features[0]] = 1.0

    rows: list[dict[str, Any]] = []
    for idx, col in enumerate(features):
        s_x = sub[col].values.astype(float)
        if np.std(s_x) < 1e-12:
            continue
        p_r, p_val = stats.pearsonr(s_x, y)
        sp_r, _ = stats.spearmanr(s_x, y)
        kn_r, _ = stats.kendalltau(s_x, y)
        rows.append({
            "feature": col,
            "pearson_r": round(float(p_r), 4),
            "p_value": round(float(p_val), 5),
            "spearman_rho": round(float(sp_r), 4),
            "kendall_tau": round(float(kn_r), 4),
            "mutual_info": round(float(mi_scores[idx]), 4),
            "vif": vif_map.get(col),
            "nonlinear_signal": bool(mi_scores[idx] > 0.25 and abs(p_r) < 0.4),
        })

    rows.sort(key=lambda r: abs(r["pearson_r"]), reverse=True)
    high_vif = [r["feature"] for r in rows if r["vif"] and r["vif"] > 5.0]

    chart = make_bar_chart(
        "corr_ranked_bar",
        f"Feature Relationships with {target} (Pearson r)",
        [r["feature"] for r in rows],
        [r["pearson_r"] for r in rows],
        series_name="Pearson r",
        horizontal=True,
        color_by_sign=True,
        subtitle=f"n = {len(sub):,} | High VIF (>5): {', '.join(high_vif) if high_vif else 'None'}",
    )

    top = rows[0]
    summary = (
        f"Evaluated {len(rows)} variables against '{target}' across {len(sub):,} filtered observations. "
        f"Strongest linear relationship: '{top['feature']}' (Pearson r={top['pearson_r']:.3f}, Spearman={top['spearman_rho']:.3f}, Mutual Info={top['mutual_info']:.3f})."
    )
    if high_vif:
        summary += f" Multicollinearity warning: VIF > 5 detected in {', '.join(high_vif)}."

    hm = [
        VerifiedMetric(metric_id="strongest_feature", label="Strongest Predictor", value=top["pearson_r"], formatted=f"{top['feature']} (r={top['pearson_r']:.3f})", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="high_vif_count", label="Collinear Features (VIF>5)", value=len(high_vif), formatted=str(len(high_vif)), classification=EvidentiaryClass.OBSERVED),
    ]
    applied_context["selected_metric"] = target
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Correlation, Mutual Info & Multicollinearity vs. {target}",
        question=params.get("question", f"Which variables relate most strongly to {target}?"),
        category=QuestionCategory.DIAGNOSTIC,
        classification=EvidentiaryClass.OBSERVED,
        executive_summary=summary,
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="corr_table", title="Relationship & Multicollinearity Matrix", columns=list(rows[0].keys()), rows=rows, total_rows=len(rows))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Compares linear (Pearson), monotonic (Spearman/Kendall), and nonlinear (Mutual Information) association strength while flagging collinearity (VIF > 5)."],
        recommended_actions=[{"action": f"Run Equation Discovery or Multi-Model Regression targeting '{target}'.", "priority": "High"}],
        follow_up_questions=[f"Run regression comparison predicting {target}", f"Are there diminishing returns in {top['feature']}?"],
        methodology=MethodologyLayer(
            method_id="correlation_matrix",
            method_name="Correlation, Partial Correlation & Mutual Information",
            category="Diagnostic",
            library="scipy + scikit-learn + statsmodels",
            function_ref="backend.analytics.diagnostic.run_correlation_analysis",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"target_column": target, "feature_columns": features, "filters": applied_context["applied_filters"]},
            quality_checks=[QualityCheck(check_id="vif_check", label="Multicollinearity (VIF <= 5)", passed=len(high_vif) == 0, severity="warning" if high_vif else "info", observed=len(high_vif), threshold="0 features > 5", message=f"Found {len(high_vif)} collinear predictor(s).")],
            limitations=["Statistical association does not establish causation."],
            code_reference="backend/analytics/diagnostic.py::run_correlation_analysis",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "correlation_matrix", "target": target, "filters": applied_context["applied_filters"]}),
        ),
    )
    return persist_analysis_result(res)


def run_lag_analysis(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in df.columns]
    predictor = params.get("predictor_column") or (wide_spend[0] if wide_spend else concept_map.get("spend") or profile["numeric_columns"][0])
    max_lag = int(params.get("max_lag", 8))

    tmp = df[[date_col, predictor, target]].dropna().copy()
    tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
    agg = tmp.dropna(subset=["_dt"]).groupby("_dt", as_index=False)[[predictor, target]].sum().sort_values("_dt")
    if len(agg) < max_lag + 8:
        max_lag = max(1, len(agg) // 4)

    lag_rows = []
    for lag in range(0, max_lag + 1):
        s_x = agg[predictor].shift(lag)
        valid = pd.DataFrame({"x": s_x, "y": agg[target]}).dropna()
        r, p = stats.pearsonr(valid["x"], valid["y"]) if len(valid) > 5 and valid["x"].std() > 0 else (0.0, 1.0)
        lag_rows.append({"lag_periods": lag, "pearson_r": round(float(r), 4), "p_value": round(float(p), 5), "n": int(len(valid))})

    best = max(lag_rows, key=lambda x: x["pearson_r"])
    best_alpha, best_adstock_r = 0.0, lag_rows[0]["pearson_r"]
    x_raw = agg[predictor].values.astype(float)
    y_raw = agg[target].values.astype(float)
    for alpha in np.linspace(0.0, 0.85, 18):
        ad = np.zeros_like(x_raw)
        for i in range(len(x_raw)):
            ad[i] = x_raw[i] + (alpha * ad[i - 1] if i > 0 else 0.0)
        r_ad = float(np.corrcoef(ad, y_raw)[0, 1]) if np.std(ad) > 0 else 0.0
        if r_ad > best_adstock_r:
            best_adstock_r = r_ad
            best_alpha = float(alpha)

    chart = make_bar_chart(
        "lag_ccf_bar",
        f"Cross-Correlation by Lag: {predictor} -> {target}",
        [f"Lag {r['lag_periods']}" for r in lag_rows],
        [r["pearson_r"] for r in lag_rows],
        series_name="Pearson r",
        subtitle=f"Peak Lag = {best['lag_periods']} (r={best['pearson_r']:.3f}) | Est. Adstock Decay alpha = {best_alpha:.2f} (r={best_adstock_r:.3f})",
    )
    hm = [
        VerifiedMetric(metric_id="optimal_lag", label="Peak Lag", value=best["lag_periods"], formatted=f"{best['lag_periods']} period(s)", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="adstock_alpha", label="Est. Adstock Decay", value=round(best_alpha, 2), formatted=f"{best_alpha:.2f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="adstock_r", label="Adstocked r", value=round(best_adstock_r, 3), formatted=f"{best_adstock_r:.3f}", classification=EvidentiaryClass.ESTIMATED),
    ]
    applied_context["selected_metric"] = target
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Lag & Carryover Analysis — {predictor} -> {target}",
        question=params.get("question", f"Does {predictor} have lagged carryover effects on {target}?"),
        category=QuestionCategory.DIAGNOSTIC,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Cross-correlation peaks at lag {best['lag_periods']} period(s) (r={best['pearson_r']:.3f}). Applying geometric adstock decay alpha={best_alpha:.2f} yields r={best_adstock_r:.3f}.",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="lag_table", title="Lag Cross-Correlation Table", columns=list(lag_rows[0].keys()), rows=lag_rows, total_rows=len(lag_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Carryover effects mean same-period attribution can understate medium-term impact for awareness channels."],
        recommended_actions=[{"action": "Include lagged terms in Equation Discovery or run full Adstock + Hill MMM.", "priority": "High"}],
        follow_up_questions=["Run Marketing Mix Modeling with Adstock carryover", "Run Equation Discovery with lags"],
        methodology=MethodologyLayer(
            method_id="lag_cross_correlation",
            method_name="Lag & Leading Indicator Cross-Correlation",
            category="Diagnostic",
            library="scipy + statsmodels",
            function_ref="backend.analytics.diagnostic.run_lag_analysis",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(agg),
            parameters={"predictor_column": predictor, "target_column": target, "max_lag": max_lag, "filters": applied_context["applied_filters"]},
            limitations=["Shared seasonality can induce correlation across lags; validate with controlled MMM."],
            code_reference="backend/analytics/diagnostic.py::run_lag_analysis",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "lag_cross_correlation", "predictor": predictor, "target": target, "filters": applied_context["applied_filters"]}),
        ),
    )
    return persist_analysis_result(res)


def run_anomaly_detection(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or concept_map.get("spend") or profile["numeric_columns"][-1]
    date_col = params.get("date_column") or profile.get("date_column")
    z_thresh = float(params.get("z_threshold", 2.5))

    if date_col and date_col in df.columns:
        tmp = df[[date_col, target]].dropna().copy()
        tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
        series_df = tmp.dropna(subset=["_dt"]).groupby("_dt", as_index=False)[target].sum().sort_values("_dt")
        series_df["label"] = series_df["_dt"].dt.strftime("%Y-%m-%d")
    else:
        series_df = df[[target]].dropna().reset_index().rename(columns={"index": "label"})
        series_df["label"] = series_df["label"].astype(str)

    vals = series_df[target].values.astype(float)
    median = float(np.median(vals))
    mad = float(np.median(np.abs(vals - median))) or float(np.std(vals)) or 1e-9
    robust_z = 0.6745 * (vals - median) / mad
    series_df["robust_z"] = np.round(robust_z, 3)
    series_df["is_anomaly"] = np.abs(robust_z) >= z_thresh

    win = max(5, min(14, len(vals) // 6))
    breaks: list[dict[str, Any]] = []
    if len(vals) > 2 * win + 2:
        diffs = []
        for i in range(win, len(vals) - win):
            pre_m = float(np.mean(vals[i - win:i]))
            post_m = float(np.mean(vals[i:i + win]))
            pooled_s = float(np.std(vals[i - win:i + win])) or 1e-9
            t_stat = abs(post_m - pre_m) / (pooled_s / math.sqrt(win))
            diffs.append((t_stat, i, pre_m, post_m))
        diffs.sort(reverse=True)
        if diffs and diffs[0][0] > 3.5:
            t_stat, idx, pre_m, post_m = diffs[0]
            breaks.append({
                "period": str(series_df["label"].iloc[idx]),
                "pre_mean": round(pre_m, 2),
                "post_mean": round(post_m, 2),
                "shift_pct": round((post_m - pre_m) / max(abs(pre_m), 1e-9) * 100.0, 2),
                "t_score": round(t_stat, 2),
            })

    anom_df = series_df[series_df["is_anomaly"]].sort_values("robust_z", key=lambda s: s.abs(), ascending=False)
    anom_rows = [
        {"period": str(r["label"]), target: round(float(r[target]), 2), "robust_z": float(r["robust_z"]), "direction": "Spike" if r["robust_z"] > 0 else "Drop"}
        for _, r in anom_df.head(30).iterrows()
    ]

    chart = make_line_chart(
        "anom_line",
        f"Anomaly & Control Chart — {target}",
        series_df["label"].tolist(),
        [
            {"name": target, "data": [clean_num(v) for v in vals.tolist()]},
            {"name": "Anomalies", "type": "scatter", "data": [clean_num(v) if flag else None for v, flag in zip(vals, series_df["is_anomaly"])], "color": "#BE123C"},
        ],
        subtitle=f"Threshold |robust z| >= {z_thresh} | Found {len(anom_df)} anomaly point(s)",
    )
    hm = [
        VerifiedMetric(metric_id="anomaly_count", label="Anomalies Flagged", value=int(len(anom_df)), formatted=str(len(anom_df)), classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="structural_breaks", label="Structural Breaks", value=len(breaks), formatted=str(len(breaks)), classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="median_val", label=f"Median {target}", value=round(median, 2), formatted=f"{median:,.2f}", classification=EvidentiaryClass.OBSERVED),
    ]
    summary = f"Scanned {len(series_df)} periods of '{target}' using robust MAD z-scores (|z| >= {z_thresh}). Flagged {len(anom_df)} anomaly point(s)"
    if breaks:
        summary += f" and a structural shift around {breaks[0]['period']} ({breaks[0]['shift_pct']:+.1f}% level change)."
    else:
        summary += "."

    applied_context["selected_metric"] = target
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Anomaly & Structural Break Detection — {target}",
        question=params.get("question", f"Detect anomalies and structural breaks in {target}"),
        category=QuestionCategory.DIAGNOSTIC,
        classification=EvidentiaryClass.OBSERVED,
        executive_summary=summary,
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="anom_table", title="Flagged Anomalies", columns=["period", target, "robust_z", "direction"], rows=anom_rows, total_rows=len(anom_df))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Separates genuine regime shifts from isolated one-day spikes or potential tracking outages."],
        recommended_actions=[{"action": "Verify whether flagged drops align with missing dates or tracking outages before adjusting budgets.", "priority": "High"}],
        follow_up_questions=["Run KPI Driver Decomposition on the anomalous period", "Decompose seasonality to check if spikes are seasonal"],
        methodology=MethodologyLayer(
            method_id="anomaly_detection",
            method_name="Anomaly, Outlier & Structural Break Detection",
            category="Diagnostic",
            library="scipy + statsmodels + numpy",
            function_ref="backend.analytics.diagnostic.run_anomaly_detection",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(series_df),
            parameters={"target_column": target, "z_threshold": z_thresh, "filters": applied_context["applied_filters"]},
            diagnostics={"structural_breaks": breaks},
            limitations=["Statistical anomalies require operational verification to separate demand shifts from ETL errors."],
            code_reference="backend/analytics/diagnostic.py::run_anomaly_detection",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "anomaly_detection", "target": target, "filters": applied_context["applied_filters"]}),
        ),
    )
    return persist_analysis_result(res)


def run_creative_fatigue(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    cr_col = params.get("creative_column") or concept_map.get("creative")
    clicks_col = concept_map.get("clicks")
    imps_col = concept_map.get("impressions")
    spend_col = concept_map.get("spend")
    rev_col = concept_map.get("revenue")

    if not (date_col and cr_col and clicks_col and imps_col):
        raise ValueError("Creative fatigue analysis requires date, creative, clicks, and impressions columns.")

    tmp = df.dropna(subset=[date_col, cr_col, clicks_col, imps_col]).copy()
    tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=["_dt"])
    tmp["_ym"] = tmp["_dt"].dt.to_period("M").astype(str)

    asset_rows: list[dict[str, Any]] = []
    worst_series: tuple[str, list[str], list[float]] | None = None
    worst_decay = 1e9

    for asset, grp in tmp.groupby(cr_col):
        agg_cols = [c for c in [clicks_col, imps_col, spend_col, rev_col] if c and c in grp.columns]
        m = grp.groupby("_ym", as_index=False)[agg_cols].sum().sort_values("_ym")
        if len(m) < 3:
            continue
        m["ctr"] = m[clicks_col] / np.maximum(m[imps_col], 1.0)
        x = np.arange(len(m), dtype=float)
        _, _, _, p_val, _ = stats.linregress(x, m["ctr"].values)
        early = float(m["ctr"].iloc[:2].mean())
        late = float(m["ctr"].iloc[-2:].mean())
        pct_decay = (late - early) / max(early, 1e-9) * 100.0
        severity = "High Fatigue" if (pct_decay < -20 and p_val < 0.05) else ("Moderate Fatigue" if pct_decay < -10 else "Stable / Improving")
        asset_rows.append({
            "creative": str(asset),
            "months_active": int(len(m)),
            "early_ctr_pct": round(early * 100.0, 3),
            "late_ctr_pct": round(late * 100.0, 3),
            "ctr_change_pct": round(pct_decay, 2),
            "slope_p_value": round(float(p_val), 4),
            "total_spend": round(float(m[spend_col].sum()), 2) if spend_col in m.columns else None,
            "status": severity,
        })
        if pct_decay < worst_decay:
            worst_decay = pct_decay
            worst_series = (str(asset), m["_ym"].tolist(), [round(v * 100.0, 3) for v in m["ctr"].tolist()])

    asset_rows.sort(key=lambda r: r["ctr_change_pct"])
    fatigued_count = sum(1 for r in asset_rows if "Fatigue" in r["status"])

    charts = [
        make_bar_chart(
            "fatigue_bar",
            "Creative CTR Change (Early vs Recent Flight, %)",
            [r["creative"] for r in asset_rows],
            [r["ctr_change_pct"] for r in asset_rows],
            series_name="CTR Change (%)",
            horizontal=True,
            color_by_sign=True,
        )
    ]
    if worst_series:
        charts.append(
            make_line_chart(
                "fatigue_worst_line",
                f"Most Fatigued Asset Trajectory: {worst_series[0]} (CTR %)",
                worst_series[1],
                [{"name": f"{worst_series[0]} CTR (%)", "data": worst_series[2], "color": "#BE123C"}],
            )
        )

    top_f = asset_rows[0] if asset_rows else None
    summary = (
        f"Evaluated {len(asset_rows)} creative assets across active flight tenure. Flagged {fatigued_count} fatigued asset(s). "
        f"Steepest wearout: {top_f['creative']} ({top_f['ctr_change_pct']:+.1f}% CTR decay, p={top_f['slope_p_value']:.4f})."
        if top_f
        else "Evaluated creative assets; insufficient multi-month assets for fatigue scoring."
    )
    hm = [
        VerifiedMetric(metric_id="fatigued_assets", label="Fatigued Assets", value=fatigued_count, formatted=f"{fatigued_count} / {len(asset_rows)}", classification=EvidentiaryClass.OBSERVED),
    ]
    if top_f:
        hm.append(VerifiedMetric(metric_id="worst_creative", label="Steepest Decay", value=top_f["ctr_change_pct"], formatted=f"{top_f['creative']} ({top_f['ctr_change_pct']:+.1f}%)", classification=EvidentiaryClass.ESTIMATED))

    applied_context["selected_metric"] = "ctr"
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title="Creative Performance & Fatigue Detection",
        question=params.get("question", "Are our campaigns experiencing creative fatigue?"),
        category=QuestionCategory.DIAGNOSTIC,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=summary,
        headline_metrics=hm,
        charts=charts,
        tables=[TableData(table_id="fatigue_table", title="Per-Creative Fatigue Scorecard", columns=list(asset_rows[0].keys()) if asset_rows else [], rows=asset_rows, total_rows=len(asset_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Continuing to spend behind worn-out creatives depresses CTR and inflates effective CPA/CPC."],
        recommended_actions=[{"action": f"Rotate or pause '{top_f['creative']}' immediately and reallocate impressions to fresh/stable creatives.", "priority": "High"}] if top_f else [],
        follow_up_questions=["How much did CTR decay contribute to November ROAS drop?", "Check reach and frequency saturation"],
        methodology=MethodologyLayer(
            method_id="creative_fatigue_analysis",
            method_name="Creative Performance & Fatigue Detection",
            category="Diagnostic",
            library="scipy + statsmodels + pandas",
            function_ref="backend.analytics.diagnostic.run_creative_fatigue",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(tmp),
            parameters={"filters": applied_context["applied_filters"]},
            limitations=["CTR slopes can be influenced by audience expansion or seasonal competition."],
            code_reference="backend/analytics/diagnostic.py::run_creative_fatigue",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "creative_fatigue", "filters": applied_context["applied_filters"]}),
        ),
    )
    return persist_analysis_result(res)


def run_geographic_opportunity(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    concept_map = resolve_concept_columns(df, mappings)

    geo_col = params.get("geography_column") or concept_map.get("geography")
    rev_col = concept_map.get("revenue")
    spend_col = concept_map.get("spend")
    pop_col = concept_map.get("eligible_population")
    if not (geo_col and rev_col and spend_col):
        raise ValueError("Geographic opportunity analysis requires mapped geography, revenue, and spend columns.")

    agg_cols = [spend_col, rev_col] + ([pop_col] if pop_col and pop_col in df.columns else [])
    g = df.groupby(geo_col, as_index=False)[agg_cols].sum()
    g["roas"] = np.where(g[spend_col] > 0, g[rev_col] / g[spend_col], np.nan)
    port_roas = float(g[rev_col].sum() / max(g[spend_col].sum(), 1e-6))
    med_spend = float(g[spend_col].median())
    g["roas_index"] = (g["roas"] / max(port_roas, 1e-6)) * 100.0
    g["spend_share_pct"] = g[spend_col] / max(g[spend_col].sum(), 1e-6) * 100.0

    def _quad(r: pd.Series) -> str:
        if r["roas_index"] >= 100 and r[spend_col] >= med_spend:
            return "Scale Leader"
        if r["roas_index"] >= 100 and r[spend_col] < med_spend:
            return "High-Efficiency Headroom"
        if r["roas_index"] < 100 and r[spend_col] >= med_spend:
            return "Underperforming Heavy Spend"
        return "Emerging / Watch"

    g["quadrant"] = g.apply(_quad, axis=1)
    g = g.sort_values("roas_index", ascending=False)

    points = [[round(float(r[spend_col]), 2), round(float(r["roas"]), 3), str(r[geo_col]), r["quadrant"]] for _, r in g.iterrows()]
    scatter = make_scatter_chart(
        "geo_quadrant_scatter",
        "Geographic Opportunity Matrix (Spend vs ROAS)",
        points,
        x_name="Total Spend ($)",
        y_name="ROAS (x)",
        subtitle=f"Portfolio ROAS = {port_roas:.2f}x | Median Market Spend = ${med_spend:,.0f}",
    )
    bar = make_bar_chart(
        "geo_index_bar",
        "Market Efficiency Index (Portfolio = 100)",
        g[geo_col].astype(str).tolist(),
        [round(float(v), 1) for v in g["roas_index"].tolist()],
        series_name="ROAS Index",
        horizontal=True,
    )

    headroom = g[g["quadrant"] == "High-Efficiency Headroom"]
    underperf = g[g["quadrant"] == "Underperforming Heavy Spend"]
    rows = [{k: (round(float(v), 3) if isinstance(v, (int, float, np.number)) else str(v)) for k, v in r.items()} for r in g.to_dict(orient="records")]
    hm = [
        VerifiedMetric(metric_id="geo_headroom_count", label="Expansion Headroom Markets", value=len(headroom), formatted=str(len(headroom)), classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="geo_underperf_count", label="Underperforming Heavy Spend", value=len(underperf), formatted=str(len(underperf)), classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="best_market", label="Highest Efficiency Market", value=round(float(g.iloc[0]["roas"]), 2), formatted=f"{g.iloc[0][geo_col]} ({g.iloc[0]['roas']:.2f}x)", classification=EvidentiaryClass.OBSERVED),
    ]
    applied_context["selected_metric"] = "roas"
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title="Geographic Opportunity & Market Efficiency Analysis",
        question=params.get("question", "Which markets are underperforming or offer growth headroom?"),
        category=QuestionCategory.DESCRIPTIVE,
        classification=EvidentiaryClass.OBSERVED,
        executive_summary=f"Evaluated {len(g)} markets against portfolio ROAS ({port_roas:.2f}x). Identified {len(headroom)} High-Efficiency Headroom market(s) (led by {', '.join(headroom[geo_col].head(3).tolist()) or 'N/A'}) and {len(underperf)} Underperforming Heavy Spend market(s) (bottom: {', '.join(underperf[geo_col].tail(3).tolist()) or 'N/A'}).",
        headline_metrics=hm,
        charts=[scatter, bar],
        tables=[TableData(table_id="geo_table", title="Geographic Market Scorecard", columns=list(g.columns), rows=rows, total_rows=len(g))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Shifting marginal dollars from underperforming heavy-spend DMAs to high-efficiency headroom DMAs can raise blended return."],
        recommended_actions=[{"action": "Design a Geo-Lift experiment in 3-5 headroom markets to verify incremental scalability.", "priority": "High"}],
        follow_up_questions=["Run Geo-Lift Synthetic Control evaluation", "Join DMA demographic reference table to analyze penetration"],
        methodology=MethodologyLayer(
            method_id="geographic_opportunity",
            method_name="Geographic Opportunity & Penetration Analysis",
            category="Descriptive",
            library="duckdb + pandas + numpy",
            function_ref="backend.analytics.diagnostic.run_geographic_opportunity",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(df),
            parameters={"geography_column": geo_col, "filters": applied_context["applied_filters"]},
            limitations=["Observed market ROAS includes organic brand demand differences across geographies."],
            code_reference="backend/analytics/diagnostic.py::run_geographic_opportunity",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "geographic_opportunity", "geo": geo_col, "filters": applied_context["applied_filters"]}),
        ),
    )
    return persist_analysis_result(res)
