"""Shared analytical utilities, centralized filtered dataset loader, target leakage guard,
ECharts theme builders, provenance hashing, and AnalysisResult persistence."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

from backend.core.filtering import apply_analytical_filters, parse_filters_from_params
from backend.core.models import (
    AnalysisResult,
    ChartSpec,
    EvidentiaryClass,
    MethodologyLayer,
    QualityCheck,
    QuestionCategory,
    TableData,
    VerifiedMetric,
    utc_now_iso,
)
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


PALETTE = [
    "#0F2942",  # Deep Navy
    "#1D4ED8",  # Analytical Blue
    "#0284C7",  # Slate Cyan
    "#475569",  # Cool Slate
    "#0D9488",  # Teal Accent
    "#B45309",  # Muted Amber
    "#BE123C",  # Restrained Crimson
]


# Known target-derived algebraic leakage relationships (P0 #10)
DERIVED_FROM_TARGET = {
    "revenue": {"roas", "mer", "aov", "revenue_per_visitor", "revenue_per_send", "profit", "gross_profit", "contribution_margin", "net_sales", "sales"},
    "conversions": {"cpa", "cvr", "aov", "orders", "purchases"},
    "clicks": {"ctr", "cpc", "cvr"},
    "spend": {"roas", "mer", "cpa", "cpc", "cpm", "cac", "cost_per_reach", "budget_utilization"},
}


def detect_target_leakage(
    df: pd.DataFrame,
    target: str,
    candidate_features: list[str],
    mappings: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Filter out features that leak the target algebraically or via near-perfect deterministic identity (|r| >= 0.998)."""
    target_concept = mappings.get(target, target.lower())
    blocked_names = DERIVED_FROM_TARGET.get(target_concept, set()) | DERIVED_FROM_TARGET.get(target.lower(), set())

    clean_features: list[str] = []
    excluded_warnings: list[str] = []
    y_s = pd.to_numeric(df[target], errors="coerce")

    for f in candidate_features:
        if f == target or f not in df.columns:
            continue
        f_concept = mappings.get(f, f.lower())
        if f.lower() in blocked_names or f_concept in blocked_names:
            excluded_warnings.append(f"Excluded '{f}' to prevent target leakage (algebraically derived from '{target}').")
            continue
        x_s = pd.to_numeric(df[f], errors="coerce")
        valid = pd.DataFrame({"x": x_s, "y": y_s}).dropna()
        if len(valid) >= 15 and valid["x"].std() > 1e-12 and valid["y"].std() > 1e-12:
            r = abs(float(valid["x"].corr(valid["y"])))
            if r >= 0.9985:
                excluded_warnings.append(f"Excluded '{f}' to prevent deterministic target leakage (|r|={r:.4f} with '{target}').")
                continue
        clean_features.append(f)

    # Never leave 0 features if the user explicitly passed a single feature
    if not clean_features and candidate_features:
        return [f for f in candidate_features if f != target and f in df.columns], excluded_warnings
    return clean_features, excluded_warnings


def load_filtered_dataset(
    dataset_id: str,
    params: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, str], dict[str, Any]]:
    """Load dataset, mappings, and apply centralized analytical filters BEFORE execution (P0 #2)."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df_raw = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    filter_spec = parse_filters_from_params(params)
    date_col = params.get("date_column") or ds["profile"].get("date_column")
    df_filtered, filter_summary = apply_analytical_filters(df_raw, mappings, filter_spec, date_column=date_col)
    applied_list = filter_summary["applied_filters"]
    if applied_list:
        summary_parts = []
        for f in applied_list:
            if f.get("type") == "date_range":
                summary_parts.append(f"{f['field']} [{f.get('start') or '*'}..{f.get('end') or '*'}]")
            else:
                summary_parts.append(f"{f.get('field')} {f.get('operator', 'in')} {f.get('values')}")
        filter_summary_text = "; ".join(summary_parts)
    else:
        filter_summary_text = "All dataset rows (unfiltered)"

    applied_context = {
        "interpreted_question": params.get("question", ""),
        "dataset_id": dataset_id,
        "dataset_name": ds["name"],
        "rows_before_filters": filter_summary["rows_before"],
        "rows_total": filter_summary["rows_before"],
        "rows_included": filter_summary["rows_after"],
        "rows_excluded": filter_summary["rows_excluded"],
        "applied_filters": applied_list,
        "filters_applied": applied_list,
        "filter_summary": filter_summary_text,
        "filter_warnings": filter_summary["filter_warnings"],
    }
    return ds, df_filtered, mappings, applied_context


def compute_provenance_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def clean_num(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 6)
    except Exception:
        return None


def make_line_chart(
    chart_id: str,
    title: str,
    x_data: list[Any],
    series: list[dict[str, Any]],
    y_axis_name: str = "",
    subtitle: str = "",
) -> ChartSpec:
    styled_series = []
    for idx, s in enumerate(series):
        styled_series.append({
            "name": s["name"],
            "type": s.get("type", "line"),
            "data": s["data"],
            "smooth": s.get("smooth", False),
            "showSymbol": s.get("showSymbol", len(x_data) <= 30),
            "lineStyle": s.get("lineStyle", {"width": 2.2}),
            "itemStyle": {"color": s.get("color", PALETTE[idx % len(PALETTE)])},
            **({"areaStyle": s["areaStyle"]} if "areaStyle" in s else {}),
            **({"yAxisIndex": s["yAxisIndex"]} if "yAxisIndex" in s else {}),
        })
    option = {
        "color": PALETTE,
        "tooltip": {"trigger": "axis"},
        "legend": {"bottom": 0, "textStyle": {"color": "#334155", "fontSize": 11}},
        "grid": {"left": 56, "right": 28, "top": 28, "bottom": 42, "containLabel": True},
        "xAxis": {"type": "category", "data": x_data, "axisLabel": {"color": "#475569", "fontSize": 11}},
        "yAxis": {"type": "value", "name": y_axis_name, "axisLabel": {"color": "#475569", "fontSize": 11}, "splitLine": {"lineStyle": {"color": "#E2E8F0"}}},
        "series": styled_series,
    }
    return ChartSpec(chart_id=chart_id, title=title, subtitle=subtitle, chart_type="line", echarts_option=option)


def make_bar_chart(
    chart_id: str,
    title: str,
    categories: list[str],
    values: list[float | None],
    series_name: str = "Value",
    horizontal: bool = False,
    subtitle: str = "",
    color_by_sign: bool = False,
) -> ChartSpec:
    data_items: list[Any] = []
    for v in values:
        if color_by_sign and v is not None:
            data_items.append({"value": v, "itemStyle": {"color": "#0F766E" if v >= 0 else "#BE123C"}})
        else:
            data_items.append(v)

    cat_axis = {"type": "category", "data": categories, "axisLabel": {"color": "#334155", "fontSize": 11}}
    val_axis = {"type": "value", "axisLabel": {"color": "#475569", "fontSize": 11}, "splitLine": {"lineStyle": {"color": "#E2E8F0"}}}
    option = {
        "color": PALETTE,
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 56, "right": 28, "top": 24, "bottom": 36, "containLabel": True},
        "xAxis": val_axis if horizontal else cat_axis,
        "yAxis": cat_axis if horizontal else val_axis,
        "series": [{"name": series_name, "type": "bar", "data": data_items, "barMaxWidth": 36}],
    }
    return ChartSpec(chart_id=chart_id, title=title, subtitle=subtitle, chart_type="bar", echarts_option=option)


def make_scatter_chart(
    chart_id: str,
    title: str,
    points: list[list[Any]],
    x_name: str,
    y_name: str,
    curve_points: list[list[float]] | None = None,
    curve_name: str = "Fitted Curve",
    subtitle: str = "",
) -> ChartSpec:
    series: list[dict[str, Any]] = [
        {
            "name": "Observed",
            "type": "scatter",
            "data": points,
            "symbolSize": 7,
            "itemStyle": {"color": "#1D4ED8", "opacity": 0.68},
        }
    ]
    if curve_points:
        series.append({
            "name": curve_name,
            "type": "line",
            "data": curve_points,
            "showSymbol": False,
            "lineStyle": {"color": "#0F2942", "width": 2.6},
        })
    option = {
        "color": PALETTE,
        "tooltip": {"trigger": "item"},
        "legend": {"bottom": 0, "textStyle": {"color": "#334155", "fontSize": 11}},
        "grid": {"left": 58, "right": 28, "top": 24, "bottom": 44, "containLabel": True},
        "xAxis": {"type": "value", "name": x_name, "scale": True, "axisLabel": {"color": "#475569", "fontSize": 11}, "splitLine": {"lineStyle": {"color": "#E2E8F0"}}},
        "yAxis": {"type": "value", "name": y_name, "scale": True, "axisLabel": {"color": "#475569", "fontSize": 11}, "splitLine": {"lineStyle": {"color": "#E2E8F0"}}},
        "series": series,
    }
    return ChartSpec(chart_id=chart_id, title=title, subtitle=subtitle, chart_type="scatter", echarts_option=option)


def persist_analysis_result(result: AnalysisResult, saved: bool = False) -> AnalysisResult:
    result.saved = saved
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                id, project_id, dataset_id, title, question, category, method_id,
                classification, status, saved, result_json, provenance_hash, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                saved=excluded.saved,
                result_json=excluded.result_json
            """,
            (
                result.analysis_id,
                result.project_id,
                result.dataset_id,
                result.title,
                result.question,
                result.category.value,
                result.methodology.method_id,
                result.classification.value,
                result.status,
                1 if saved else 0,
                result.model_dump_json(),
                result.methodology.provenance_hash,
                result.created_at,
            ),
        )
    return result
