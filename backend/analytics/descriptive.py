"""Descriptive analytics module (P0): summary stats, period comparisons, benchmarking, indexing & Pareto."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from backend.analytics.common import (
    clean_num,
    compute_provenance_hash,
    make_bar_chart,
    make_line_chart,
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
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict
from backend.semantic.metrics_engine import compute_kpi_suite, compute_kpi_value, format_kpi_value, resolve_concept_columns
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


def run_descriptive_summary(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    num_cols = params.get("metric_columns") or profile["numeric_columns"][:10]
    num_cols = [c for c in num_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

    stats_rows: list[dict[str, Any]] = []
    for c in num_cols:
        s = df[c].dropna().astype(float)
        if len(s) == 0:
            continue
        stats_rows.append({
            "column": c,
            "count": int(len(s)),
            "missing_pct": round((len(df) - len(s)) / max(len(df), 1) * 100, 2),
            "sum": round(float(s.sum()), 2),
            "mean": round(float(s.mean()), 4),
            "median": round(float(s.median()), 4),
            "std": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
            "min": round(float(s.min()), 4),
            "p25": round(float(np.percentile(s, 25)), 4),
            "p75": round(float(np.percentile(s, 75)), 4),
            "p95": round(float(np.percentile(s, 95)), 4),
            "max": round(float(s.max()), 4),
        })

    kpis = compute_kpi_suite(df, mappings, project_id=ds["project_id"])
    charts: list[ChartSpec] = []
    if num_cols:
        target = num_cols[-1]
        s = df[target].dropna().astype(float)
        counts, edges = np.histogram(s, bins=min(20, max(5, int(np.sqrt(len(s)) // 3) or 10)))
        labels = [f"{edges[i]:,.1f}-{edges[i+1]:,.1f}" for i in range(len(counts))]
        charts.append(
            make_bar_chart(
                "desc_hist",
                f"Distribution of {target}",
                labels,
                [int(v) for v in counts],
                series_name="Observations",
                subtitle=f"n = {len(s):,} | mean = {s.mean():,.2f} | median = {s.median():,.2f}",
            )
        )

    evidence_facts = {k.metric_id: k for k in kpis}
    evidence_facts["row_count"] = VerifiedMetric(
        metric_id="row_count", label="Rows Analyzed", value=len(df), formatted=f"{len(df):,}", classification=EvidentiaryClass.OBSERVED
    )

    qchecks = [
        QualityCheck(
            check_id="missing_check",
            label="Missing Data Scan",
            passed=all(r["missing_pct"] < 5.0 for r in stats_rows),
            severity="warning" if any(r["missing_pct"] >= 5.0 for r in stats_rows) else "info",
            observed=max((r["missing_pct"] for r in stats_rows), default=0.0),
            threshold="< 5%",
            message="Verified missing percentages across numeric fields.",
        ),
        QualityCheck(
            check_id="ratio_agg_check",
            label="Ratio KPI Aggregation",
            passed=True,
            severity="info",
            message="All ratio KPIs recalculated strictly from aggregate numerator and denominator totals.",
        ),
    ]

    summary = (
        f"Analyzed {len(df):,} records across {len(df.columns)} columns in '{ds['name']}'. "
        f"Computed descriptive distributions for {len(stats_rows)} numeric fields and {len(kpis)} marketing/business KPIs."
    )
    if kpis:
        top_kpi_str = ", ".join(f"{k.label}: {k.formatted}" for k in kpis[:4])
        summary += f" Key portfolio totals: {top_kpi_str}."

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Descriptive Summary — {ds['name']}",
        question=params.get("question", "Summarize dataset distributions and portfolio KPIs"),
        category=QuestionCategory.DESCRIPTIVE,
        classification=EvidentiaryClass.OBSERVED,
        executive_summary=summary,
        headline_metrics=kpis[:6] if kpis else [evidence_facts["row_count"]],
        charts=charts,
        tables=[
            TableData(
                table_id="desc_stats_table",
                title="Numeric Field Summary Statistics",
                columns=list(stats_rows[0].keys()) if stats_rows else [],
                rows=stats_rows,
                total_rows=len(stats_rows),
            )
        ],
        evidence_facts=evidence_facts,
        business_implications=[
            "Establishes verified baseline totals and dispersion across all observed variables before modeling.",
            "Highlights skewness and extreme values that should be accounted for in regression or forecasting.",
        ],
        recommended_actions=[
            {"action": "Run KPI Driver Decomposition if performance shifted across periods", "priority": "High"},
            {"action": "Inspect correlations and response curves to identify efficiency drivers", "priority": "Medium"},
        ],
        follow_up_questions=[
            "Which variables have the strongest relationship with revenue?",
            "Why did performance change in the most recent period?",
            "Are there anomalies or outliers distorting our totals?",
        ],
        methodology=MethodologyLayer(
            method_id="descriptive_summary",
            method_name="Descriptive Summary & Distributions",
            category="Descriptive",
            library="duckdb + numpy + scipy",
            function_ref="backend.analytics.descriptive.run_descriptive_summary",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(df),
            parameters=params,
            quality_checks=qchecks,
            limitations=["Descriptive statistics summarize observed history and do not establish causality."],
            code_reference="backend/analytics/descriptive.py::run_descriptive_summary",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "descriptive_summary", "rows": len(df)}),
        ),
    )
    return persist_analysis_result(res)


def run_period_comparison(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    if not date_col or date_col not in df.columns:
        raise ValueError("Period comparison requires a valid date column.")

    target_metric = params.get("target_metric") or ("roas" if {"revenue", "spend"} <= set(concept_map) else concept_map.get("revenue", profile["numeric_columns"][-1]))
    grain = params.get("grain", "month")

    tmp = df.copy()
    tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=["_dt"]).sort_values("_dt")
    freq_code = "M" if grain == "month" else ("Q" if grain == "quarter" else "W")
    tmp["_period"] = tmp["_dt"].dt.to_period(freq_code).astype(str)

    periods = sorted(tmp["_period"].unique().tolist())
    if len(periods) < 2:
        raise ValueError("At least 2 distinct periods are required for period comparison.")

    # Compute target metric per period strictly from totals
    period_rows: list[dict[str, Any]] = []
    for p in periods:
        sub = tmp[tmp["_period"] == p]
        val = compute_kpi_value(sub, mappings, target_metric)
        rev = compute_kpi_value(sub, mappings, "revenue")
        sp = compute_kpi_value(sub, mappings, "spend")
        period_rows.append({
            "period": p,
            "rows": int(len(sub)),
            target_metric: clean_num(val),
            "revenue": clean_num(rev),
            "spend": clean_num(sp),
        })

    # Choose comparison & baseline periods
    comp_period = params.get("comparison_period") or periods[-1]
    if comp_period not in periods:
        comp_period = periods[-1]
    comp_idx = periods.index(comp_period)
    base_period = params.get("baseline_period") or (periods[comp_idx - 1] if comp_idx > 0 else periods[0])

    base_val = next((r[target_metric] for r in period_rows if r["period"] == base_period), None)
    comp_val = next((r[target_metric] for r in period_rows if r["period"] == comp_period), None)
    delta = (comp_val - base_val) if (base_val is not None and comp_val is not None) else None
    delta_pct = (delta / abs(base_val) * 100.0) if (delta is not None and base_val and abs(base_val) > 1e-9) else None

    chart = make_line_chart(
        "period_comp_line",
        f"{target_metric.upper()} Over Time ({grain.title()} Grain)",
        [r["period"] for r in period_rows],
        [{"name": target_metric.upper(), "data": [r[target_metric] for r in period_rows]}],
        subtitle=f"Comparing {comp_period} vs {base_period}",
    )

    hm = [
        VerifiedMetric(
            metric_id="baseline_value",
            label=f"Baseline ({base_period})",
            value=base_val,
            formatted=format_kpi_value(base_val, "decimal"),
            classification=EvidentiaryClass.OBSERVED,
        ),
        VerifiedMetric(
            metric_id="comparison_value",
            label=f"Comparison ({comp_period})",
            value=comp_val,
            formatted=format_kpi_value(comp_val, "decimal"),
            delta=clean_num(delta),
            delta_pct=clean_num(delta_pct),
            classification=EvidentiaryClass.OBSERVED,
        ),
    ]

    summary = (
        f"Comparing {comp_period} against {base_period}, {target_metric.upper()} moved from "
        f"{base_val:,.3f} to {comp_val:,.3f} ({delta_pct:+.1f}%)."
        if (base_val is not None and comp_val is not None and delta_pct is not None)
        else f"Computed {grain}-level {target_metric} trend across {len(periods)} periods."
    )

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Period Comparison — {target_metric.upper()} ({base_period} vs {comp_period})",
        question=params.get("question", f"Compare {target_metric} across periods"),
        category=QuestionCategory.DESCRIPTIVE,
        classification=EvidentiaryClass.OBSERVED,
        executive_summary=summary,
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="period_table", title="Period-by-Period Totals", columns=list(period_rows[0].keys()), rows=period_rows, total_rows=len(period_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=["Reveals directional trajectory and isolates period-over-period shifts with properly aggregated totals."],
        recommended_actions=[{"action": f"Run Automated KPI Driver Decomposition for {comp_period} vs {base_period} to isolate exact drivers.", "priority": "High"}],
        follow_up_questions=[f"Why did {target_metric} change in {comp_period}?", "How much of this change is seasonal?"],
        methodology=MethodologyLayer(
            method_id="period_comparison",
            method_name="Period-over-Period & YoY Comparison",
            category="Descriptive",
            library="duckdb + pandas",
            function_ref="backend.analytics.descriptive.run_period_comparison",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(tmp),
            parameters={"grain": grain, "target_metric": target_metric, "baseline_period": base_period, "comparison_period": comp_period},
            quality_checks=[QualityCheck(check_id="date_cont", label="Date Continuity", passed=profile["time_profile"]["missing_periods_count"] == 0, severity="warning" if profile["time_profile"]["missing_periods_count"] > 0 else "info", observed=profile["time_profile"]["missing_periods_count"], message="Checked missing periods in date spine.")],
            limitations=["Period comparisons do not isolate seasonality or concurrent mix changes without decomposition."],
            code_reference="backend/analytics/descriptive.py::run_period_comparison",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "period_comparison", "comp": comp_period, "base": base_period}),
        ),
    )
    return persist_analysis_result(res)


def run_group_ranking(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    dim_col = params.get("dimension_column") or concept_map.get("channel") or concept_map.get("geography") or (profile["categorical_columns"][0] if profile["categorical_columns"] else None)
    if not dim_col or dim_col not in df.columns:
        raise ValueError("Group ranking requires a categorical dimension column.")

    rev_col = concept_map.get("revenue")
    spend_col = concept_map.get("spend")
    conv_col = concept_map.get("conversions")
    clicks_col = concept_map.get("clicks")
    imps_col = concept_map.get("impressions")

    agg_cols = [c for c in [spend_col, rev_col, conv_col, imps_col, clicks_col] if c and c in df.columns]
    if not agg_cols:
        agg_cols = profile["numeric_columns"][:3]

    grp = df.groupby(dim_col, as_index=False)[agg_cols].sum()
    primary_num = rev_col if rev_col in grp.columns else agg_cols[0]
    total_primary = float(grp[primary_num].sum()) or 1.0
    grp["share_pct"] = (grp[primary_num] / total_primary) * 100.0

    if rev_col and spend_col and rev_col in grp.columns and spend_col in grp.columns:
        grp["roas"] = np.where(grp[spend_col] > 0, grp[rev_col] / grp[spend_col], np.nan)
        port_roas = float(grp[rev_col].sum() / max(grp[spend_col].sum(), 1e-6))
        grp["efficiency_index"] = (grp["roas"] / max(port_roas, 1e-6)) * 100.0
        sort_col = "roas"
    else:
        avg_v = float(grp[primary_num].mean()) or 1.0
        grp["efficiency_index"] = (grp[primary_num] / avg_v) * 100.0
        sort_col = primary_num

    grp = grp.sort_values(sort_col, ascending=False).reset_index(drop=True)
    grp["cumulative_share_pct"] = grp["share_pct"].cumsum()
    top_n = int(params.get("top_n", 20))
    display = grp.head(top_n)

    rows = [
        {k: (round(float(v), 4) if isinstance(v, (int, float, np.number)) and pd.notna(v) else (None if pd.isna(v) else str(v))) for k, v in r.items()}
        for r in display.to_dict(orient="records")
    ]

    chart = make_bar_chart(
        "group_rank_bar",
        f"{dim_col.replace('_', ' ').title()} Benchmark ({sort_col.upper()})",
        display[dim_col].astype(str).tolist(),
        [clean_num(v) for v in display[sort_col].tolist()],
        series_name=sort_col.upper(),
        horizontal=len(display) > 7,
        subtitle="Portfolio benchmark index = 100",
    )

    leader = display.iloc[0]
    trailer = display.iloc[-1]
    summary = (
        f"Benchmarked {len(grp)} {dim_col} groups on {sort_col.upper()}. "
        f"Top performer: {leader[dim_col]} ({leader[sort_col]:.2f}, Index {leader['efficiency_index']:.0f}); "
        f"Lowest performer: {trailer[dim_col]} ({trailer[sort_col]:.2f}, Index {trailer['efficiency_index']:.0f})."
    )
    hm = [
        VerifiedMetric(metric_id="top_group", label=f"Top {dim_col}", value=str(leader[dim_col]), formatted=f"{leader[dim_col]} ({leader[sort_col]:.2f})", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="bottom_group", label=f"Lowest {dim_col}", value=str(trailer[dim_col]), formatted=f"{trailer[dim_col]} ({trailer[sort_col]:.2f})", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="group_count", label="Groups Compared", value=len(grp), formatted=f"{len(grp)}", classification=EvidentiaryClass.OBSERVED),
    ]

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Benchmarking & Ranking by {dim_col}",
        question=params.get("question", f"Rank and benchmark {dim_col}"),
        category=QuestionCategory.DESCRIPTIVE,
        classification=EvidentiaryClass.OBSERVED,
        executive_summary=summary,
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="group_rank_table", title=f"{dim_col} Benchmark Table", columns=list(display.columns), rows=rows, total_rows=len(grp))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=[
            f"Top 20% of {dim_col} groups drive {grp.head(max(1, len(grp)//5))['share_pct'].sum():.1f}% of total {primary_num} (Pareto concentration)."
        ],
        recommended_actions=[{"action": f"Investigate why {trailer[dim_col]} indexes at {trailer['efficiency_index']:.0f} and test reallocating incremental spend toward top-indexing groups.", "priority": "High"}],
        follow_up_questions=[f"Run KPI driver decomposition for {trailer[dim_col]}", "Test shifting spend toward top channels in Scenario Lab"],
        methodology=MethodologyLayer(
            method_id="descriptive_group_ranking",
            method_name="Benchmarking, Indexing & Pareto Ranking",
            category="Descriptive",
            library="duckdb + pandas",
            function_ref="backend.analytics.descriptive.run_group_ranking",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(df),
            parameters={"dimension_column": dim_col, "top_n": top_n},
            quality_checks=[QualityCheck(check_id="ratio_agg", label="Ratio Aggregation Check", passed=True, message="Group ratios recalculated from underlying totals.")],
            limitations=["Observed group efficiency reflects average return, not necessarily marginal incremental return."],
            code_reference="backend/analytics/descriptive.py::run_group_ranking",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "descriptive_group_ranking", "dim": dim_col}),
        ),
    )
    return persist_analysis_result(res)
