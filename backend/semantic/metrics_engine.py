"""Centralized Marketing Metrics Engine (§9) with strict ratio-from-totals aggregation and safe custom KPI DSL."""
from __future__ import annotations

import ast
import operator
from typing import Any

import numpy as np
import pandas as pd

from backend.core.models import EvidentiaryClass, VerifiedMetric, utc_now_iso
from backend.registry_engine import registry
from backend.storage.database import db


ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: a / b if abs(b) > 1e-12 else np.nan,
}
ALLOWED_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval_kpi_formula(formula: str, totals: dict[str, float]) -> float | None:
    """Safely evaluate arithmetic KPI formulas over aggregated totals without eval()."""
    expr = formula.strip()
    # Replace SUM(field) with field token for aggregate evaluation
    import re
    expr = re.sub(r"SUM\s*\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\)", r"\1", expr, flags=re.IGNORECASE)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            key = node.id.lower()
            if key not in totals:
                raise KeyError(key)
            return float(totals[key])
        if isinstance(node, ast.BinOp) and type(node.op) in ALLOWED_BINOPS:
            return float(ALLOWED_BINOPS[type(node.op)](_eval(node.left), _eval(node.right)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in ALLOWED_UNARYOPS:
            return float(ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand)))
        raise ValueError("Unsupported operation in KPI formula.")

    try:
        val = _eval(tree)
        return None if (np.isnan(val) or np.isinf(val)) else float(val)
    except Exception:
        return None


def format_kpi_value(value: float | None, fmt: str = "decimal", unit: str = "") -> str:
    if value is None or (isinstance(value, float) and (np.isnan(value) or np.isinf(value))):
        return "N/A"
    if fmt == "currency":
        if abs(value) >= 1_000_000:
            return f"${value / 1_000_000:,.2f}M"
        if abs(value) >= 10_000:
            return f"${value:,.0f}"
        return f"${value:,.2f}"
    if fmt == "percent":
        return f"{value * 100:.2f}%"
    if fmt == "ratio_x":
        return f"{value:.2f}x"
    if fmt == "integer":
        return f"{int(round(value)):,}"
    suffix = f" {unit}" if unit else ""
    return f"{value:,.2f}{suffix}"


def resolve_concept_columns(df: pd.DataFrame, mappings: dict[str, str]) -> dict[str, str]:
    """Return standard_field -> physical_column map, inferring total spend if needed."""
    concept_to_col: dict[str, str] = {}
    for col, concept in mappings.items():
        if col in df.columns and concept != "unmapped" and concept not in concept_to_col:
            concept_to_col[concept] = col
    # If dataset has multiple *_spend columns but no single mapped spend column, detect them
    if "spend" not in concept_to_col:
        for cand in ("total_spend", "spend", "cost", "media_spend"):
            if cand in df.columns:
                concept_to_col["spend"] = cand
                break
    return concept_to_col


def compute_aggregate_totals(df: pd.DataFrame, mappings: dict[str, str]) -> dict[str, float]:
    """Compute exact base totals for all mapped concepts (and numeric columns)."""
    concept_map = resolve_concept_columns(df, mappings)
    totals: dict[str, float] = {}
    for concept, col in concept_map.items():
        if pd.api.types.is_numeric_dtype(df[col]):
            totals[concept] = float(df[col].sum(skipna=True))

    # Also allow referencing raw numeric column names directly in custom KPIs
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            totals.setdefault(col.lower(), float(df[col].sum(skipna=True)))

    # If no explicit spend column, sum channel_spend columns
    if "spend" not in totals:
        ch_spend_cols = [c for c, std in mappings.items() if std == "channel_spend" and c in df.columns]
        if ch_spend_cols:
            totals["spend"] = float(df[ch_spend_cols].sum().sum())

    if "revenue" in totals and "spend" in totals:
        totals["revenue_minus_spend"] = totals["revenue"] - totals["spend"]
    return totals


def compute_kpi_suite(
    df: pd.DataFrame,
    mappings: dict[str, str],
    project_id: str | None = None,
) -> list[VerifiedMetric]:
    """Calculate all eligible registry + custom KPIs strictly from aggregate base totals."""
    totals = compute_aggregate_totals(df, mappings)
    results: list[VerifiedMetric] = []

    for mid, spec in registry.metrics.items():
        req = spec.get("required_fields", [])
        if not all(r in totals for r in req):
            continue
        num_key = spec.get("numerator")
        den_key = spec.get("denominator")
        mult = float(spec.get("multiplier", 1.0))

        val: float | None
        if den_key is None:
            val = totals.get(num_key)
        else:
            den_val = totals.get(den_key, 0.0)
            num_val = totals.get(num_key, 0.0)
            val = (num_val / den_val) * mult if abs(den_val) > 1e-12 else None

        if val is None:
            continue
        results.append(
            VerifiedMetric(
                metric_id=mid,
                label=spec["name"],
                value=round(float(val), 6),
                formatted=format_kpi_value(val, spec.get("format", "decimal"), spec.get("unit", "")),
                unit=spec.get("unit", ""),
                classification=EvidentiaryClass.OBSERVED,
                source_formula=spec.get("formula"),
            )
        )

    # Custom project KPIs
    if project_id:
        with db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM custom_kpis WHERE project_id = ? OR project_id IS NULL",
                (project_id,),
            ).fetchall()
        for r in rows:
            val = safe_eval_kpi_formula(r["formula"], totals)
            if val is not None:
                results.append(
                    VerifiedMetric(
                        metric_id=r["metric_id"],
                        label=r["name"],
                        value=round(float(val), 6),
                        formatted=format_kpi_value(val, "decimal", r["unit"]),
                        unit=r["unit"],
                        classification=EvidentiaryClass.OBSERVED,
                        source_formula=r["formula"],
                    )
                )
    return results


def compute_kpi_value(df: pd.DataFrame, mappings: dict[str, str], kpi_id: str) -> float | None:
    totals = compute_aggregate_totals(df, mappings)
    spec = registry.metrics.get(kpi_id)
    if spec:
        num_key = spec.get("numerator")
        den_key = spec.get("denominator")
        mult = float(spec.get("multiplier", 1.0))
        if den_key is None:
            return totals.get(num_key)
        den_val = totals.get(den_key, 0.0)
        return (totals.get(num_key, 0.0) / den_val) * mult if abs(den_val) > 1e-12 else None
    if kpi_id.lower() in totals:
        return totals[kpi_id.lower()]
    return None


def list_custom_kpis(project_id: str | None = None) -> list[dict[str, Any]]:
    with db.connect() as conn:
        if project_id:
            rows = conn.execute(
                "SELECT * FROM custom_kpis WHERE project_id = ? OR project_id IS NULL ORDER BY created_at DESC",
                (project_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM custom_kpis ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]


def create_custom_kpi(
    project_id: str | None,
    metric_id: str,
    name: str,
    formula: str,
    unit: str = "",
    description: str = "",
) -> dict[str, Any]:
    now = utc_now_iso()
    kpi_pk = db.new_id("kpi")
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO custom_kpis (id, project_id, metric_id, name, formula, unit, description, aggregation_rule, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'recalculate_ratio', ?)
            ON CONFLICT(project_id, metric_id) DO UPDATE SET
                name=excluded.name, formula=excluded.formula, unit=excluded.unit, description=excluded.description
            """,
            (kpi_pk, project_id, metric_id.strip().lower(), name, formula, unit, description, now),
        )
        row = conn.execute(
            "SELECT * FROM custom_kpis WHERE COALESCE(project_id,'') = COALESCE(?, '') AND metric_id = ?",
            (project_id, metric_id.strip().lower()),
        ).fetchone()
        return dict(row)
