"""Data ingestion, cleaning, §6.2 profiling, §6.3 semantic auto-mapping, and §6.4 audited joining."""
from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from fastapi import HTTPException

from backend.core.models import utc_now_iso
from backend.registry_engine import registry
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store, quote_ident, sanitize_column_name


CURRENCY_PCT_RE = re.compile(r"^\s*[\$\€\£]?\s*-?[\d,]+(\.\d+)?\s*%?\s*$")


def _clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    # Deduplicate sanitized column names
    seen: dict[str, int] = {}
    new_cols: list[str] = []
    for col in df.columns:
        base = sanitize_column_name(col)
        if base in seen:
            seen[base] += 1
            new_cols.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 0
            new_cols.append(base)
    if list(df.columns) != new_cols:
        notes.append("Normalized column names for SQL/analytics compatibility.")
        df.columns = new_cols

    # Coerce formatted currency/percent strings to numeric when >= 85% match
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            sample = df[col].dropna().astype(str).head(200)
            if len(sample) == 0:
                continue
            # Preserve leading zeros on ZIP/FIPS/PUMA string identifier columns
            lname = col.lower()
            if any(tok in lname for tok in ("zip", "postal", "fips", "puma")):
                continue

            # Check currency/percent strings
            matches = sample.apply(lambda x: bool(CURRENCY_PCT_RE.match(x)))
            if matches.mean() >= 0.85:
                is_pct = sample.str.contains("%").mean() >= 0.5
                cleaned = (
                    df[col]
                    .astype(str)
                    .str.replace(r"[$€£,% ]", "", regex=True)
                    .replace({"": np.nan, "nan": np.nan, "None": np.nan})
                )
                numeric = pd.to_numeric(cleaned, errors="coerce")
                if is_pct:
                    numeric = numeric / 100.0
                df[col] = numeric
                notes.append(f"Parsed formatted numeric values in '{col}'" + (" (percent -> decimal)." if is_pct else "."))
                continue

            # Check date columns by name hint or parse rate
            lname = col.lower()
            if any(tok in lname for tok in ("date", "day", "week", "month", "period", "time", "dt")):
                parsed = pd.to_datetime(df[col], errors="coerce")
                if parsed.notna().mean() >= 0.85:
                    df[col] = parsed.dt.strftime("%Y-%m-%d")
                    notes.append(f"Standardized date format (YYYY-MM-DD) in '{col}'.")

    return df, notes


def read_uploaded_file(filename: str, content: bytes) -> tuple[pd.DataFrame, str]:
    ext = Path(filename).suffix.lower().lstrip(".")
    buf = io.BytesIO(content)
    if ext == "csv":
        df = pd.read_csv(buf)
    elif ext in ("xlsx", "xlsm"):
        df = pd.read_excel(buf, engine="openpyxl")
    elif ext == "xls":
        df = pd.read_excel(buf, engine="xlrd")
    elif ext == "json":
        try:
            df = pd.read_json(buf)
        except ValueError:
            buf.seek(0)
            raw = json.loads(buf.read().decode("utf-8"))
            if isinstance(raw, dict):
                for v in raw.values():
                    if isinstance(v, list):
                        df = pd.DataFrame(v)
                        break
                else:
                    df = pd.DataFrame([raw])
            else:
                df = pd.DataFrame(raw)
    elif ext == "parquet":
        df = pd.read_parquet(buf)
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '.{ext}'. Supported formats: CSV, XLSX, XLS, JSON, Parquet.",
        )
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded dataset contains 0 rows.")
    return df, ext


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive §6.2 profiling metrics across structure, completeness, distribution, extremes, time, and consistency."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    duplicate_rows = int(df.duplicated().sum())

    numeric_columns: list[str] = []
    categorical_columns: list[str] = []
    date_columns: list[str] = []
    column_profiles: list[dict[str, Any]] = []
    quality_warnings: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round(missing_count / max(row_count, 1) * 100.0, 2)
        distinct_count = int(series.nunique(dropna=True))

        col_info: dict[str, Any] = {
            "name": col,
            "dtype": str(series.dtype),
            "inferred_role": "categorical",
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "distinct_count": distinct_count,
            "unique_pct": round(distinct_count / max(row_count, 1) * 100.0, 2),
        }

        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            numeric_columns.append(col)
            col_info["inferred_role"] = "numeric"
            clean = series.dropna().astype(float)
            if len(clean) > 0:
                q1, med, q3 = np.percentile(clean, [25, 50, 75])
                iqr = q3 - q1
                low_fence = q1 - 3.0 * iqr
                high_fence = q3 + 3.0 * iqr
                outliers = int(((clean < low_fence) | (clean > high_fence)).sum()) if iqr > 0 else 0
                mode_vals = clean.mode()
                col_info.update({
                    "mean": round(float(clean.mean()), 4),
                    "median": round(float(med), 4),
                    "mode": round(float(mode_vals.iloc[0]), 4) if len(mode_vals) > 0 else None,
                    "std": round(float(clean.std(ddof=1)), 4) if len(clean) > 1 else 0.0,
                    "variance": round(float(clean.var(ddof=1)), 4) if len(clean) > 1 else 0.0,
                    "min": round(float(clean.min()), 4),
                    "p05": round(float(np.percentile(clean, 5)), 4),
                    "p25": round(float(q1), 4),
                    "p75": round(float(q3), 4),
                    "p95": round(float(np.percentile(clean, 95)), 4),
                    "max": round(float(clean.max()), 4),
                    "sum": round(float(clean.sum()), 4),
                    "outlier_count": outliers,
                })
                if outliers > 0:
                    quality_warnings.append({
                        "severity": "warning",
                        "category": "outliers",
                        "column": col,
                        "message": f"Column '{col}' contains {outliers} extreme outlier(s) beyond 3x IQR.",
                    })
                if clean.min() < 0 and any(tok in col.lower() for tok in ("spend", "cost", "impressions", "clicks")):
                    quality_warnings.append({
                        "severity": "warning",
                        "category": "consistency",
                        "column": col,
                        "message": f"Column '{col}' has negative values (min={clean.min():.2f}).",
                    })
        else:
            # Test if date-like
            is_date = False
            if pd.api.types.is_datetime64_any_dtype(series):
                is_date = True
            elif any(tok in col.lower() for tok in ("date", "day", "week", "month", "period", "dt")):
                parsed = pd.to_datetime(series.dropna().head(200), errors="coerce")
                if len(parsed) > 0 and parsed.notna().mean() >= 0.85:
                    is_date = True

            if is_date:
                date_columns.append(col)
                col_info["inferred_role"] = "datetime"
                dt_full = pd.to_datetime(series, errors="coerce").dropna()
                if len(dt_full) > 0:
                    col_info["min"] = dt_full.min().strftime("%Y-%m-%d")
                    col_info["max"] = dt_full.max().strftime("%Y-%m-%d")
            else:
                categorical_columns.append(col)
                vc = series.dropna().astype(str).value_counts().head(5)
                col_info["top_values"] = [{"value": str(k), "count": int(v)} for k, v in vc.items()]
                # Detect whitespace/case inconsistency
                raw_unique = series.dropna().astype(str).nunique()
                norm_unique = series.dropna().astype(str).str.strip().str.lower().nunique()
                if raw_unique > norm_unique:
                    quality_warnings.append({
                        "severity": "info",
                        "category": "consistency",
                        "column": col,
                        "message": f"Column '{col}' has {raw_unique - norm_unique} case/whitespace category inconsistency(ies).",
                    })

        if missing_count > 0:
            quality_warnings.append({
                "severity": "warning" if missing_pct >= 1.0 else "info",
                "category": "completeness",
                "column": col,
                "message": f"Column '{col}' has {missing_count:,} missing values ({missing_pct:.2f}%).",
            })
        column_profiles.append(col_info)

    if duplicate_rows > 0:
        quality_warnings.append({
            "severity": "warning",
            "category": "uniqueness",
            "column": None,
            "message": f"Dataset contains {duplicate_rows:,} exact duplicate rows ({duplicate_rows / max(row_count, 1) * 100:.2f}%).",
        })

    # Time-series frequency and missing period detection
    primary_date_col = date_columns[0] if date_columns else None
    time_profile: dict[str, Any] = {
        "date_column": primary_date_col,
        "date_min": None,
        "date_max": None,
        "inferred_frequency": None,
        "distinct_periods": 0,
        "missing_periods_count": 0,
        "missing_periods_sample": [],
    }
    if primary_date_col:
        dt_series = pd.to_datetime(df[primary_date_col], errors="coerce").dropna()
        unique_dates = pd.Series(sorted(dt_series.dt.normalize().unique()))
        if len(unique_dates) >= 2:
            diffs = unique_dates.diff().dropna().dt.days
            median_step = int(diffs.median())
            freq_label = "daily" if median_step <= 1 else ("weekly" if 5 <= median_step <= 8 else ("monthly" if 27 <= median_step <= 32 else f"every_{median_step}_days"))
            expected_step = 1 if freq_label == "daily" else (7 if freq_label == "weekly" else None)
            missing_dates: list[str] = []
            if expected_step:
                full_range = pd.date_range(unique_dates.iloc[0], unique_dates.iloc[-1], freq=f"{expected_step}D")
                observed_set = set(unique_dates)
                missing_dates = [d.strftime("%Y-%m-%d") for d in full_range if d not in observed_set]
                if len(missing_dates) > 0:
                    quality_warnings.append({
                        "severity": "warning",
                        "category": "time_continuity",
                        "column": primary_date_col,
                        "message": f"Detected {len(missing_dates)} missing {freq_label} period(s) between {unique_dates.iloc[0].strftime('%Y-%m-%d')} and {unique_dates.iloc[-1].strftime('%Y-%m-%d')}.",
                    })
            time_profile = {
                "date_column": primary_date_col,
                "date_min": unique_dates.iloc[0].strftime("%Y-%m-%d"),
                "date_max": unique_dates.iloc[-1].strftime("%Y-%m-%d"),
                "inferred_frequency": freq_label,
                "distinct_periods": int(len(unique_dates)),
                "missing_periods_count": len(missing_dates),
                "missing_periods_sample": missing_dates[:10],
            }

    # Candidate keys & top correlations
    candidate_keys = [
        c["name"] for c in column_profiles if c["distinct_count"] == row_count and c["missing_count"] == 0
    ]
    top_correlations: list[dict[str, Any]] = []
    if len(numeric_columns) >= 2:
        num_df = df[numeric_columns[:15]].select_dtypes(include=[np.number])
        corr = num_df.corr(numeric_only=True)
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr.iloc[i, j]
                if pd.notna(val) and abs(val) >= 0.25:
                    top_correlations.append({
                        "col_a": cols[i],
                        "col_b": cols[j],
                        "pearson_r": round(float(val), 4),
                    })
        top_correlations.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)

    return {
        "row_count": row_count,
        "column_count": col_count,
        "duplicate_rows": duplicate_rows,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "date_columns": date_columns,
        "date_column": primary_date_col,
        "time_profile": time_profile,
        "candidate_keys": candidate_keys,
        "top_correlations": top_correlations[:20],
        "columns": column_profiles,
        "quality_warnings": quality_warnings,
    }


def suggest_semantic_mappings(
    columns: list[str],
    organization_id: str = "default_org",
) -> list[dict[str, Any]]:
    """Suggest canonical semantic mappings using confirmed org overrides + YAML semantic dictionary."""
    overrides: dict[str, dict[str, Any]] = {}
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT source_name_normalized, standard_field, unit FROM semantic_overrides WHERE organization_id = ?",
            (organization_id,),
        ).fetchall()
        for r in rows:
            overrides[r["source_name_normalized"]] = dict(r)

    suggestions: list[dict[str, Any]] = []
    used_singletons: set[str] = set()
    for col in columns:
        norm = col.strip().lower()
        if norm in overrides:
            ov = overrides[norm]
            suggestions.append({
                "source_column": col,
                "standard_field": ov["standard_field"],
                "confidence": 1.0,
                "confirmed": True,
                "unit": ov.get("unit", ""),
                "reason": "Previously confirmed organization mapping",
            })
            continue

        best_concept = None
        best_conf = 0.0
        best_unit = ""

        # Skip individual channel spend columns from colliding with total 'spend' if total_spend exists
        is_channel_spend = norm.endswith("_spend") and norm not in ("total_spend", "media_spend", "ad_spend")
        if is_channel_spend:
            suggestions.append({
                "source_column": col,
                "standard_field": "channel_spend",
                "confidence": 0.88,
                "confirmed": False,
                "unit": "USD",
                "reason": "Recognized channel-specific spend column",
            })
            continue

        for concept_id, spec in registry.semantic.items():
            syns = [s.lower() for s in spec.get("synonyms", [])]
            if norm == concept_id or norm in syns:
                best_concept = concept_id
                best_conf = 0.96
                best_unit = spec.get("unit", "")
                break
            if any(s in norm for s in syns if len(s) >= 4):
                if 0.72 > best_conf and concept_id not in used_singletons:
                    best_concept = concept_id
                    best_conf = 0.72
                    best_unit = spec.get("unit", "")

        if best_concept:
            used_singletons.add(best_concept)
            suggestions.append({
                "source_column": col,
                "standard_field": best_concept,
                "confidence": best_conf,
                "confirmed": best_conf >= 0.95,
                "unit": best_unit,
                "reason": f"Matched semantic dictionary concept '{best_concept}'",
            })
        else:
            suggestions.append({
                "source_column": col,
                "standard_field": "unmapped",
                "confidence": 0.0,
                "confirmed": False,
                "unit": "",
                "reason": "Custom / domain-specific field",
            })
    return suggestions


def ingest_dataframe(
    project_id: str,
    name: str,
    source_filename: str,
    file_format: str,
    df: pd.DataFrame,
    lineage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    df_clean, cleaning_notes = _clean_dataframe(df.copy())
    dataset_id = db.new_id("ds")
    parquet_path, size_bytes = parquet_store.write_dataframe(project_id, dataset_id, df_clean)
    profile = profile_dataframe(df_clean)
    profile["cleaning_notes"] = cleaning_notes

    now = utc_now_iso()
    with db.connect() as conn:
        proj = conn.execute("SELECT organization_id FROM projects WHERE id = ?", (project_id,)).fetchone()
        if not proj:
            raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
        org_id = proj["organization_id"]

        conn.execute(
            """
            INSERT INTO datasets (
                id, project_id, name, source_filename, file_format, parquet_path,
                row_count, column_count, size_bytes, date_column, date_min, date_max,
                profile_json, lineage_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                project_id,
                name,
                source_filename,
                file_format,
                str(parquet_path),
                profile["row_count"],
                profile["column_count"],
                size_bytes,
                profile["time_profile"]["date_column"],
                profile["time_profile"]["date_min"],
                profile["time_profile"]["date_max"],
                json.dumps(profile),
                json.dumps(lineage or {"source": "upload", "filename": source_filename}),
                now,
            ),
        )

    mappings = suggest_semantic_mappings(list(df_clean.columns), organization_id=org_id)
    with db.connect() as conn:
        for m in mappings:
            conn.execute(
                """
                INSERT INTO column_mappings (
                    id, dataset_id, source_column, standard_field, confidence, confirmed, unit, notes, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    db.new_id("map"),
                    dataset_id,
                    m["source_column"],
                    m["standard_field"],
                    m["confidence"],
                    1 if m["confirmed"] else 0,
                    m["unit"],
                    m["reason"],
                    now,
                ),
            )

    return get_dataset_detail(dataset_id)


def get_dataset_detail(dataset_id: str) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
        maps = conn.execute(
            "SELECT * FROM column_mappings WHERE dataset_id = ? ORDER BY source_column",
            (dataset_id,),
        ).fetchall()
    d = dict(row)
    d["profile"] = json.loads(d.pop("profile_json"))
    d["lineage"] = json.loads(d.pop("lineage_json"))
    d["mappings"] = [dict(m) for m in maps]
    return d


def get_dataset_mappings_dict(dataset_id: str) -> dict[str, str]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT source_column, standard_field FROM column_mappings WHERE dataset_id = ? AND standard_field != 'unmapped'",
            (dataset_id,),
        ).fetchall()
    return {r["source_column"]: r["standard_field"] for r in rows}


def update_dataset_mappings(dataset_id: str, mappings: list[dict[str, Any]], save_as_org_default: bool = True) -> list[dict[str, Any]]:
    now = utc_now_iso()
    with db.connect() as conn:
        ds = conn.execute(
            """
            SELECT d.id, p.organization_id FROM datasets d
            JOIN projects p ON d.project_id = p.id
            WHERE d.id = ?
            """,
            (dataset_id,),
        ).fetchone()
        if not ds:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        org_id = ds["organization_id"]

        for m in mappings:
            src = m["source_column"]
            std = m["standard_field"]
            confirmed = 1 if m.get("confirmed", True) else 0
            unit = m.get("unit", "")
            notes = m.get("notes", "")
            conn.execute(
                """
                INSERT INTO column_mappings (id, dataset_id, source_column, standard_field, confidence, confirmed, unit, notes, updated_at)
                VALUES (?, ?, ?, ?, 1.0, ?, ?, ?, ?)
                ON CONFLICT(dataset_id, source_column) DO UPDATE SET
                    standard_field=excluded.standard_field,
                    confidence=1.0,
                    confirmed=excluded.confirmed,
                    unit=excluded.unit,
                    notes=excluded.notes,
                    updated_at=excluded.updated_at
                """,
                (db.new_id("map"), dataset_id, src, std, confirmed, unit, notes, now),
            )
            if save_as_org_default and confirmed and std != "unmapped":
                conn.execute(
                    """
                    INSERT INTO semantic_overrides (id, organization_id, source_name_normalized, standard_field, unit, confirmed_by, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'user', ?)
                    ON CONFLICT(organization_id, source_name_normalized) DO UPDATE SET
                        standard_field=excluded.standard_field,
                        unit=excluded.unit,
                        updated_at=excluded.updated_at
                    """,
                    (db.new_id("sov"), org_id, src.strip().lower(), std, unit, now),
                )
        rows = conn.execute("SELECT * FROM column_mappings WHERE dataset_id = ? ORDER BY source_column", (dataset_id,)).fetchall()
        return [dict(r) for r in rows]


def audit_and_execute_join(
    left_dataset_id: str,
    right_dataset_id: str,
    left_keys: list[str],
    right_keys: list[str],
    join_type: str = "left",
    aggregate_right_before_join: bool = False,
    materialize: bool = False,
    output_name: str | None = None,
) -> dict[str, Any]:
    """Audited §6.4 data join: calculates match rates, cardinality, duplicate keys, and metric inflation before materializing."""
    if not left_keys or len(left_keys) != len(right_keys):
        raise HTTPException(status_code=400, detail="Left and right join keys must be non-empty and equal length.")

    left_ds = get_dataset_detail(left_dataset_id)
    right_ds = get_dataset_detail(right_dataset_id)
    left_df = parquet_store.read_dataframe(left_ds["parquet_path"])
    right_df = parquet_store.read_dataframe(right_ds["parquet_path"])

    for k in left_keys:
        if k not in left_df.columns:
            raise HTTPException(status_code=400, detail=f"Left key '{k}' not found.")
    for k in right_keys:
        if k not in right_df.columns:
            raise HTTPException(status_code=400, detail=f"Right key '{k}' not found.")

    right_dup_keys_raw = int(right_df.duplicated(subset=right_keys).sum())
    left_dup_keys_raw = int(left_df.duplicated(subset=left_keys).sum())

    if aggregate_right_before_join and right_dup_keys_raw > 0:
        agg_dict: dict[str, Any] = {}
        for col in right_df.columns:
            if col in right_keys:
                continue
            if pd.api.types.is_numeric_dtype(right_df[col]):
                agg_dict[col] = "sum"
            else:
                agg_dict[col] = "first"
        right_df = right_df.groupby(right_keys, as_index=False).agg(agg_dict)

    # Normalize join key string representations safely
    l_join = left_df.copy()
    r_join = right_df.copy()
    for lk, rk in zip(left_keys, right_keys):
        if l_join[lk].dtype != r_join[rk].dtype:
            l_join[lk] = l_join[lk].astype(str).str.strip()
            r_join[rk] = r_join[rk].astype(str).str.strip()

    left_unique = int(l_join[left_keys].drop_duplicates().shape[0])
    right_unique = int(r_join[right_keys].drop_duplicates().shape[0])
    right_has_dups = int(r_join.duplicated(subset=right_keys).sum()) > 0
    left_has_dups = int(l_join.duplicated(subset=left_keys).sum()) > 0

    if not left_has_dups and not right_has_dups:
        cardinality = "1:1"
    elif left_has_dups and not right_has_dups:
        cardinality = "N:1"
    elif not left_has_dups and right_has_dups:
        cardinality = "1:N"
    else:
        cardinality = "N:M"

    how = join_type.lower() if join_type.lower() in ("left", "inner", "outer", "right") else "left"
    merged = pd.merge(
        l_join,
        r_join,
        left_on=left_keys,
        right_on=right_keys,
        how=how,
        suffixes=("", "_right"),
        indicator="_merge_audit",
    )

    matched_rows = int((merged["_merge_audit"] == "both").sum())
    unmatched_left = int((merged["_merge_audit"] == "left_only").sum())
    unmatched_right = int((merged["_merge_audit"] == "right_only").sum())
    merged = merged.drop(columns=["_merge_audit"])

    # Audit metric totals on left dataset numeric columns to catch join inflation!
    metric_audit: list[dict[str, Any]] = []
    inflation_warnings: list[str] = []
    left_num_cols = [c for c in left_df.columns if pd.api.types.is_numeric_dtype(left_df[c])][:12]
    for col in left_num_cols:
        before_sum = float(left_df[col].sum(skipna=True))
        after_sum = float(merged[col].sum(skipna=True)) if col in merged.columns else 0.0
        pct_change = ((after_sum - before_sum) / abs(before_sum) * 100.0) if abs(before_sum) > 1e-9 else 0.0
        inflated = pct_change > 0.5
        metric_audit.append({
            "column": col,
            "before_total": round(before_sum, 2),
            "after_total": round(after_sum, 2),
            "pct_change": round(pct_change, 2),
            "inflated": inflated,
        })
        if inflated:
            inflation_warnings.append(
                f"Metric inflation detected: '{col}' total increased by {pct_change:+.2f}% "
                f"({before_sum:,.2f} -> {after_sum:,.2f}) due to {cardinality} join cardinality. "
                "Enable 'Aggregate right table before joining' to prevent double-counting."
            )

    if len(merged) > len(left_df) and how == "left":
        inflation_warnings.insert(
            0,
            f"Row expansion warning: row count grew from {len(left_df):,} to {len(merged):,} (+{len(merged) - len(left_df):,} rows).",
        )

    preview_rows = json.loads(merged.head(25).to_json(orient="records", date_format="iso"))
    audit_report: dict[str, Any] = {
        "left_dataset_id": left_dataset_id,
        "right_dataset_id": right_dataset_id,
        "left_rows": int(len(left_df)),
        "right_rows": int(len(right_df)),
        "result_rows": int(len(merged)),
        "row_delta": int(len(merged) - len(left_df)),
        "cardinality": cardinality,
        "left_duplicate_keys": left_dup_keys_raw,
        "right_duplicate_keys": right_dup_keys_raw,
        "matched_rows": matched_rows,
        "match_rate_pct": round(matched_rows / max(len(merged), 1) * 100.0, 2),
        "unmatched_left_rows": unmatched_left,
        "unmatched_right_rows": unmatched_right,
        "metric_audit": metric_audit,
        "inflation_warnings": inflation_warnings,
        "has_inflation_risk": len(inflation_warnings) > 0,
        "preview_columns": list(merged.columns),
        "preview_rows": preview_rows,
        "materialized_dataset": None,
    }

    if materialize:
        name = output_name or f"{left_ds['name']} + {right_ds['name']}"
        created = ingest_dataframe(
            project_id=left_ds["project_id"],
            name=name,
            source_filename=f"joined_{left_dataset_id}_{right_dataset_id}.parquet",
            file_format="parquet",
            df=merged,
            lineage={
                "source": "audited_join",
                "left_dataset_id": left_dataset_id,
                "right_dataset_id": right_dataset_id,
                "left_keys": left_keys,
                "right_keys": right_keys,
                "join_type": how,
                "aggregate_right_before_join": aggregate_right_before_join,
                "cardinality": cardinality,
            },
        )
        audit_report["materialized_dataset"] = created

    return audit_report
