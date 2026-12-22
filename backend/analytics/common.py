"""Shared analytical utilities, ECharts theme builders, provenance hashing, and AnalysisResult persistence."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd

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
from backend.storage.database import db


# Restrained navy / analytical blue / slate palette per Isaac design system
PALETTE = [
    "#0F2942",  # Deep Navy
    "#1D4ED8",  # Analytical Blue
    "#0284C7",  # Slate Cyan
    "#475569",  # Cool Slate
    "#0D9488",  # Teal Accent
    "#B45309",  # Muted Amber (warning/highlight)
    "#BE123C",  # Restrained Crimson (negative delta)
]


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
