"""P1 #18 Non-destructive Data Preparation & Transformation Pipeline.
Preserves the original uploaded dataset verbatim, records every step in transform_history,
and supports reverting to any prior state (or back to the original upload)."""
from __future__ import annotations

import ast
import json
import operator
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import HTTPException

from backend.core.models import utc_now_iso
from backend.core.permissions import assert_project_access
from backend.ingestion.service import get_dataset_detail, profile_dataframe, suggest_semantic_mappings
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store, sanitize_column_name


_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda a, b: np.where(np.abs(b) > 1e-12, a / b, np.nan),
    ast.Pow: operator.pow,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS = {
    "abs": np.abs,
    "log": lambda x: np.log(np.maximum(x, 1e-9)),
    "log1p": lambda x: np.log1p(np.maximum(x, 0.0)),
    "sqrt": lambda x: np.sqrt(np.maximum(x, 0.0)),
    "round": np.round,
    "clip": np.clip,
}


def _safe_eval_expression(df: pd.DataFrame, expr: str) -> pd.Series:
    """Safely evaluate arithmetic calculated-column formulas via AST (no eval/exec)."""
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid formula syntax: {exc}")

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name):
            col = node.id
            if col not in df.columns:
                raise HTTPException(status_code=400, detail=f"Unknown column '{col}' in formula.")
            return pd.to_numeric(df[col], errors="coerce").astype(float).values
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return _SAFE_FUNCS[node.func.id](*args)
        raise HTTPException(status_code=400, detail=f"Disallowed expression construct in formula: {ast.dump(node)}")

    result = _eval(tree)
    return pd.Series(result, index=df.index)


def _apply_single_step(df: pd.DataFrame, operation: str, params: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    out = df.copy()
    op = operation.strip().lower()

    if op == "remove_duplicates":
        subset = params.get("subset") or None
        if subset:
            subset = [c for c in subset if c in out.columns]
        keep = params.get("keep", "first")
        before = len(out)
        out = out.drop_duplicates(subset=subset or None, keep=keep).reset_index(drop=True)
        removed = before - len(out)
        return out, f"Removed {removed:,} duplicate row(s) (subset={subset or 'all columns'}, keep={keep})."

    if op == "handle_missing":
        col = params.get("column")
        strategy = (params.get("strategy") or "median").lower()
        if not col or col not in out.columns:
            raise HTTPException(status_code=400, detail="Valid 'column' required for handle_missing.")
        before_na = int(out[col].isna().sum())
        if strategy == "drop":
            out = out.dropna(subset=[col]).reset_index(drop=True)
        elif strategy == "zero":
            out[col] = out[col].fillna(0)
        elif strategy == "mean":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(pd.to_numeric(out[col], errors="coerce").mean())
        elif strategy == "median":
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(pd.to_numeric(out[col], errors="coerce").median())
        elif strategy == "mode":
            m = out[col].dropna().mode()
            if len(m) > 0:
                out[col] = out[col].fillna(m.iloc[0])
        elif strategy == "constant":
            out[col] = out[col].fillna(params.get("fill_value", ""))
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported missing-value strategy '{strategy}'.")
        return out, f"Handled {before_na:,} missing value(s) in '{col}' using strategy '{strategy}'."

    if op == "cast_type":
        col = params.get("column")
        target_type = (params.get("target_type") or "numeric").lower()
        if not col or col not in out.columns:
            raise HTTPException(status_code=400, detail="Valid 'column' required for cast_type.")
        if target_type == "numeric":
            cleaned = out[col].astype(str).str.replace(r"[\$\€\£,% ]", "", regex=True)
            out[col] = pd.to_numeric(cleaned, errors="coerce")
        elif target_type == "integer":
            out[col] = pd.to_numeric(out[col], errors="coerce").round().astype("Int64")
        elif target_type == "string":
            out[col] = out[col].astype(str)
        elif target_type == "date":
            out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported target_type '{target_type}'.")
        return out, f"Cast column '{col}' to {target_type}."

    if op == "rename_column":
        old_name = params.get("old_name")
        new_name = sanitize_column_name(str(params.get("new_name") or ""))
        if not old_name or old_name not in out.columns:
            raise HTTPException(status_code=400, detail=f"Column '{old_name}' not found.")
        if not new_name or (new_name in out.columns and new_name != old_name):
            raise HTTPException(status_code=400, detail=f"Invalid or duplicate target column name '{new_name}'.")
        out = out.rename(columns={old_name: new_name})
        return out, f"Renamed column '{old_name}' -> '{new_name}'."

    if op == "calculated_column":
        new_col = sanitize_column_name(str(params.get("new_column") or ""))
        expr = str(params.get("expression") or "").strip()
        if not new_col or not expr:
            raise HTTPException(status_code=400, detail="Both 'new_column' and 'expression' are required.")
        out[new_col] = _safe_eval_expression(out, expr)
        return out, f"Created calculated column '{new_col} = {expr}'."

    if op == "filter_rows":
        col = params.get("column")
        cmp_op = (params.get("op") or "eq").lower()
        val = params.get("value")
        if not col or col not in out.columns:
            raise HTTPException(status_code=400, detail=f"Column '{col}' not found for filter_rows.")
        before = len(out)
        s = out[col]
        if cmp_op == "eq":
            mask = s.astype(str).str.lower() == str(val).lower()
        elif cmp_op == "neq":
            mask = s.astype(str).str.lower() != str(val).lower()
        elif cmp_op == "contains":
            mask = s.astype(str).str.lower().str.contains(str(val).lower(), na=False)
        elif cmp_op == "in":
            vals = [str(v).lower() for v in (val if isinstance(val, list) else str(val).split(","))]
            mask = s.astype(str).str.lower().isin([v.strip() for v in vals])
        elif cmp_op == "not_in":
            vals = [str(v).lower() for v in (val if isinstance(val, list) else str(val).split(","))]
            mask = ~s.astype(str).str.lower().isin([v.strip() for v in vals])
        elif cmp_op in ("gt", "gte", "lt", "lte"):
            num_s = pd.to_numeric(s, errors="coerce")
            num_v = float(val)
            mask = num_s > num_v if cmp_op == "gt" else (num_s >= num_v if cmp_op == "gte" else (num_s < num_v if cmp_op == "lt" else num_s <= num_v))
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported filter operator '{cmp_op}'.")
        out = out[mask.fillna(False)].reset_index(drop=True)
        if out.empty:
            raise HTTPException(status_code=400, detail="Filter would leave 0 rows; aborted to preserve valid dataset.")
        return out, f"Filtered rows where {col} {cmp_op} {val} ({before:,} -> {len(out):,} rows)."

    if op == "aggregate":
        group_by = [c for c in (params.get("group_by") or []) if c in out.columns]
        aggs = params.get("aggregations") or {}
        if not group_by:
            raise HTTPException(status_code=400, detail="At least one valid 'group_by' column is required.")
        valid_aggs: dict[str, str] = {}
        for col, fn in aggs.items():
            if col in out.columns and fn in ("sum", "mean", "median", "count", "min", "max", "first"):
                valid_aggs[col] = fn
        if not valid_aggs:
            for col in out.columns:
                if col not in group_by and pd.api.types.is_numeric_dtype(out[col]):
                    valid_aggs[col] = "sum"
        before = len(out)
        out = out.groupby(group_by, as_index=False).agg(valid_aggs)
        return out, f"Aggregated dataset by {', '.join(group_by)} ({before:,} -> {len(out):,} rows)."

    if op == "cap_outliers":
        col = params.get("column")
        method = (params.get("method") or "iqr").lower()
        if not col or col not in out.columns:
            raise HTTPException(status_code=400, detail="Valid numeric 'column' required for cap_outliers.")
        s = pd.to_numeric(out[col], errors="coerce").astype(float)
        clean = s.dropna()
        if len(clean) < 4:
            raise HTTPException(status_code=400, detail="Not enough non-null numeric rows to cap outliers.")
        if method == "percentile":
            lo_p = float(params.get("lower_pct", 1.0))
            hi_p = float(params.get("upper_pct", 99.0))
            lo, hi = float(np.percentile(clean, lo_p)), float(np.percentile(clean, hi_p))
        else:
            q1, q3 = np.percentile(clean, [25, 75])
            iqr = q3 - q1
            mult = float(params.get("iqr_multiplier", 3.0))
            lo, hi = float(q1 - mult * iqr), float(q3 + mult * iqr)
        capped_count = int(((s < lo) | (s > hi)).sum())
        out[col] = s.clip(lower=lo, upper=hi)
        return out, f"Capped {capped_count:,} outlier(s) in '{col}' to [{lo:,.3f}, {hi:,.3f}] ({method})."

    raise HTTPException(status_code=400, detail=f"Unsupported transform operation '{operation}'.")


def _persist_transformed_state(dataset_id: str, ds: dict[str, Any], df_new: pd.DataFrame, lineage: dict[str, Any]) -> dict[str, Any]:
    parquet_path, size_bytes = parquet_store.write_dataframe(ds["project_id"], dataset_id, df_new)
    profile = profile_dataframe(df_new)
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            """
            UPDATE datasets
            SET parquet_path = ?, row_count = ?, column_count = ?, size_bytes = ?,
                date_column = ?, date_min = ?, date_max = ?, profile_json = ?, lineage_json = ?
            WHERE id = ?
            """,
            (
                str(parquet_path),
                profile["row_count"],
                profile["column_count"],
                size_bytes,
                profile["time_profile"]["date_column"],
                profile["time_profile"]["date_min"],
                profile["time_profile"]["date_max"],
                json.dumps(profile),
                json.dumps(lineage),
                dataset_id,
            ),
        )
        # Reconcile column_mappings for added/removed/renamed columns
        existing_maps = {
            r["source_column"]: dict(r)
            for r in conn.execute("SELECT * FROM column_mappings WHERE dataset_id = ?", (dataset_id,)).fetchall()
        }
        # Remove mappings for dropped columns
        for old_col in list(existing_maps.keys()):
            if old_col not in df_new.columns:
                conn.execute("DELETE FROM column_mappings WHERE dataset_id = ? AND source_column = ?", (dataset_id, old_col))
        # Suggest mappings for newly added columns
        new_cols = [c for c in df_new.columns if c not in existing_maps]
        if new_cols:
            proj = conn.execute("SELECT organization_id FROM projects WHERE id = ?", (ds["project_id"],)).fetchone()
            org_id = proj["organization_id"] if proj else "default_org"
            for m in suggest_semantic_mappings(new_cols, organization_id=org_id):
                conn.execute(
                    """
                    INSERT OR REPLACE INTO column_mappings (
                        id, dataset_id, source_column, standard_field, confidence, confirmed, unit, notes, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (db.new_id("map"), dataset_id, m["source_column"], m["standard_field"], m["confidence"], 1 if m["confirmed"] else 0, m["unit"], m["reason"], now),
                )
    return get_dataset_detail(dataset_id)


def get_transform_history(dataset_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], active_project_id, f"dataset '{dataset_id}'")
    lineage = ds.get("lineage") or {}
    return {
        "dataset_id": dataset_id,
        "has_original_backup": bool(lineage.get("original_parquet_path") and Path(lineage["original_parquet_path"]).exists()),
        "transform_history": lineage.get("transform_history", []),
    }


def apply_dataset_transform(
    dataset_id: str,
    operation: str,
    params: dict[str, Any] | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Apply a non-destructive transformation while preserving the exact original uploaded file."""
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], active_project_id, f"dataset '{dataset_id}'")
    params = params or {}
    lineage = dict(ds.get("lineage") or {})

    # Preserve original uploaded dataset on first transform
    current_path = Path(ds["parquet_path"])
    if not lineage.get("original_parquet_path"):
        orig_path = current_path.parent / "original.parquet"
        if not orig_path.exists() and current_path.exists():
            shutil.copy2(current_path, orig_path)
        lineage["original_parquet_path"] = str(orig_path)
        lineage["original_row_count"] = ds["row_count"]
        lineage["original_column_count"] = ds["column_count"]

    df_cur = parquet_store.read_dataframe(ds["parquet_path"])
    df_new, summary = _apply_single_step(df_cur, operation, params)

    history = list(lineage.get("transform_history") or [])
    step_record = {
        "step_index": len(history) + 1,
        "operation": operation,
        "params": params,
        "summary": summary,
        "rows_before": int(len(df_cur)),
        "rows_after": int(len(df_new)),
        "cols_before": int(len(df_cur.columns)),
        "cols_after": int(len(df_new.columns)),
        "applied_at": utc_now_iso(),
    }
    history.append(step_record)
    lineage["transform_history"] = history

    updated_ds = _persist_transformed_state(dataset_id, ds, df_new, lineage)
    return {
        "dataset": updated_ds,
        "step_applied": step_record,
        "transform_history": history,
    }


def revert_dataset_transform(
    dataset_id: str,
    to_step_index: int | None = None,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Revert transformations by replaying from the preserved original uploaded dataset."""
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], active_project_id, f"dataset '{dataset_id}'")
    lineage = dict(ds.get("lineage") or {})
    orig_path_str = lineage.get("original_parquet_path")
    history = list(lineage.get("transform_history") or [])

    if not orig_path_str or not Path(orig_path_str).exists():
        raise HTTPException(status_code=400, detail="No transformation history to revert; dataset is already in its original uploaded state.")

    target_idx = (len(history) - 1) if to_step_index is None else max(0, min(int(to_step_index), len(history)))
    df_rebuilt = parquet_store.read_dataframe(orig_path_str)
    kept_history: list[dict[str, Any]] = []
    for step in history[:target_idx]:
        df_rebuilt, _ = _apply_single_step(df_rebuilt, step["operation"], step.get("params") or {})
        kept_history.append(step)

    lineage["transform_history"] = kept_history
    updated_ds = _persist_transformed_state(dataset_id, ds, df_rebuilt, lineage)
    return {
        "dataset": updated_ds,
        "reverted_to_step": target_idx,
        "transform_history": kept_history,
    }
