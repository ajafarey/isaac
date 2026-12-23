"""Centralized Analytical Filtering Layer (P0 #2).
Applies date ranges, channels, campaigns, publishers, markets, brands, products, audiences,
creatives, exclusions, and custom categorical/numeric filters BEFORE any analytical execution."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from backend.semantic.metrics_engine import resolve_concept_columns


class CustomFilter(BaseModel):
    column: str
    operator: str = "eq"  # eq | neq | in | not_in | gt | gte | lt | lte | contains
    value: Any


class FilterSpec(BaseModel):
    date_start: str | None = None
    date_end: str | None = None
    channels: list[str] = Field(default_factory=list)
    exclude_channels: list[str] = Field(default_factory=list)
    campaigns: list[str] = Field(default_factory=list)
    publishers: list[str] = Field(default_factory=list)
    markets: list[str] = Field(default_factory=list)
    exclude_markets: list[str] = Field(default_factory=list)
    brands: list[str] = Field(default_factory=list)
    products: list[str] = Field(default_factory=list)
    audiences: list[str] = Field(default_factory=list)
    creatives: list[str] = Field(default_factory=list)
    custom_filters: list[CustomFilter] = Field(default_factory=list)

    def is_empty(self) -> bool:
        return not any([
            self.date_start,
            self.date_end,
            self.channels,
            self.exclude_channels,
            self.campaigns,
            self.publishers,
            self.markets,
            self.exclude_markets,
            self.brands,
            self.products,
            self.audiences,
            self.creatives,
            self.custom_filters,
        ])


def parse_filters_from_params(params: dict[str, Any] | None) -> FilterSpec:
    """Extract FilterSpec from either nested params['filters'] or flat legacy keys like channel_filter."""
    if not params:
        return FilterSpec()
    raw = params.get("filters")
    if isinstance(raw, FilterSpec):
        spec = raw.model_copy(deep=True)
    elif isinstance(raw, dict):
        spec = FilterSpec(**raw)
    elif isinstance(raw, list):
        customs: list[CustomFilter] = []
        for item in raw:
            if isinstance(item, CustomFilter):
                customs.append(item)
            elif isinstance(item, dict) and item.get("column"):
                customs.append(
                    CustomFilter(
                        column=str(item["column"]),
                        operator=str(item.get("operator") or item.get("op") or "eq"),
                        value=item.get("value"),
                    )
                )
        spec = FilterSpec(custom_filters=customs)
    else:
        spec = FilterSpec()

    # Backwards-compatible flat param support
    if params.get("channel_filter") and not spec.channels:
        val = params["channel_filter"]
        spec.channels = [val] if isinstance(val, str) else list(val)
    if params.get("market_filter") and not spec.markets:
        val = params["market_filter"]
        spec.markets = [val] if isinstance(val, str) else list(val)
    if params.get("date_start") and not spec.date_start:
        spec.date_start = str(params["date_start"])
    if params.get("date_end") and not spec.date_end:
        spec.date_end = str(params["date_end"])
    return spec


def _resolve_col(df: pd.DataFrame, concept_map: dict[str, str], concepts: list[str], name_hints: list[str]) -> str | None:
    for c in concepts:
        if c in concept_map and concept_map[c] in df.columns:
            return concept_map[c]
    lower_map = {col.lower(): col for col in df.columns}
    for hint in name_hints:
        if hint in lower_map:
            return lower_map[hint]
    for col in df.columns:
        cl = col.lower()
        if any(h in cl for h in name_hints):
            return col
    return None


def _match_in_ci(series: pd.Series, targets: list[str]) -> pd.Series:
    norm_targets = {str(t).strip().lower() for t in targets if str(t).strip()}
    return series.astype(str).str.strip().str.lower().isin(norm_targets)


def apply_analytical_filters(
    df: pd.DataFrame,
    mappings: dict[str, str],
    filters: FilterSpec | dict[str, Any] | None,
    date_column: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deterministically apply all analytical filters before execution and return full applied filter audit."""
    spec = filters if isinstance(filters, FilterSpec) else FilterSpec(**(filters or {}))
    rows_before = int(len(df))
    if spec.is_empty():
        return df, {
            "rows_before": rows_before,
            "rows_after": rows_before,
            "rows_excluded": 0,
            "applied_filters": [],
            "filter_warnings": [],
        }

    concept_map = resolve_concept_columns(df, mappings)
    work = df.copy()
    applied: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. Date range filter
    d_col = date_column or concept_map.get("date") or _resolve_col(work, concept_map, ["date"], ["date", "day", "week", "month"])
    if (spec.date_start or spec.date_end) and d_col and d_col in work.columns:
        dt = pd.to_datetime(work[d_col], errors="coerce")
        mask = pd.Series(True, index=work.index)
        if spec.date_start:
            mask &= dt >= pd.to_datetime(spec.date_start)
        if spec.date_end:
            mask &= dt <= pd.to_datetime(spec.date_end)
        work = work[mask]
        applied.append({"field": d_col, "type": "date_range", "start": spec.date_start, "end": spec.date_end})
    elif spec.date_start or spec.date_end:
        warnings.append("Date range filter requested, but no date column was found.")

    # 2. Named dimension filters
    dim_rules: list[tuple[list[str], bool, list[str], list[str], str]] = [
        (spec.channels, True, ["channel"], ["channel", "platform", "medium"], "channel"),
        (spec.exclude_channels, False, ["channel"], ["channel", "platform", "medium"], "exclude_channel"),
        (spec.campaigns, True, ["campaign"], ["campaign", "campaign_id", "initiative"], "campaign"),
        (spec.publishers, True, ["channel"], ["publisher", "network", "site"], "publisher"),
        (spec.markets, True, ["geography"], ["dma", "market", "region", "state", "geo"], "market"),
        (spec.exclude_markets, False, ["geography"], ["dma", "market", "region", "state", "geo"], "exclude_market"),
        (spec.brands, True, ["product"], ["brand", "line_of_business"], "brand"),
        (spec.products, True, ["product"], ["product", "sku", "category"], "product"),
        (spec.audiences, True, [], ["audience", "segment", "persona"], "audience"),
        (spec.creatives, True, ["creative"], ["creative", "creative_id", "asset"], "creative"),
    ]

    for values, include_flag, concepts, hints, label in dim_rules:
        if not values:
            continue
        col = _resolve_col(work, concept_map, concepts, hints)
        if col and col in work.columns:
            m = _match_in_ci(work[col], values)
            work = work[m] if include_flag else work[~m]
            applied.append({"field": col, "type": label, "operator": "in" if include_flag else "not_in", "values": values})
        else:
            warnings.append(f"Filter '{label}={values}' skipped: no matching column found in dataset.")

    # 3. Custom categorical and numeric filters
    for cf in spec.custom_filters:
        if cf.column not in work.columns:
            warnings.append(f"Custom filter on '{cf.column}' skipped: column not found.")
            continue
        s = work[cf.column]
        op = cf.operator.lower()
        if op == "eq":
            if pd.api.types.is_numeric_dtype(s):
                work = work[s == float(cf.value)]
            else:
                work = work[_match_in_ci(s, [str(cf.value)])]
        elif op == "neq":
            if pd.api.types.is_numeric_dtype(s):
                work = work[s != float(cf.value)]
            else:
                work = work[~_match_in_ci(s, [str(cf.value)])]
        elif op == "in":
            vals = cf.value if isinstance(cf.value, list) else [cf.value]
            work = work[_match_in_ci(s, [str(v) for v in vals])]
        elif op == "not_in":
            vals = cf.value if isinstance(cf.value, list) else [cf.value]
            work = work[~_match_in_ci(s, [str(v) for v in vals])]
        elif op == "contains":
            work = work[s.astype(str).str.contains(re.escape(str(cf.value)), case=False, na=False)]
        elif op in ("gt", "gte", "lt", "lte"):
            num_s = pd.to_numeric(s, errors="coerce")
            val_f = float(cf.value)
            if op == "gt":
                work = work[num_s > val_f]
            elif op == "gte":
                work = work[num_s >= val_f]
            elif op == "lt":
                work = work[num_s < val_f]
            elif op == "lte":
                work = work[num_s <= val_f]
        applied.append({"field": cf.column, "type": "custom", "operator": op, "values": cf.value})

    rows_after = int(len(work))
    if rows_after == 0:
        raise ValueError(
            f"Applied filters excluded all {rows_before:,} rows (filters: {applied}). "
            "Relax filter criteria or verify exact category spelling."
        )

    return work.reset_index(drop=True), {
        "rows_before": rows_before,
        "rows_after": rows_after,
        "rows_excluded": rows_before - rows_after,
        "applied_filters": applied,
        "filter_warnings": warnings,
    }


def extract_filters_from_question(question: str, df_sample_values: dict[str, list[str]]) -> FilterSpec:
    """Extract explicit inclusions and exclusions (e.g. 'paid social', 'exclude paid search', 'in Austin') from NL questions."""
    q_low = question.lower()
    spec = FilterSpec()

    # Check exclusions first ("exclude X", "without X", "except X", "excluding X")
    excl_match = re.findall(r"(?:exclude|excluding|without|except|drop)\s+([a-z0-9\-\s]{2,30}?)(?:[,.?]|$|\band\b|\bfor\b|\bin\b)", q_low)
    excl_tokens = [m.strip() for m in excl_match if m.strip()]

    # Match against actual dataset channel values
    for ch in df_sample_values.get("channel", []):
        ch_low = ch.lower()
        if any(ch_low in ex or (ch_low == "search" and "paid search" in ex) for ex in excl_tokens):
            if ch not in spec.exclude_channels:
                spec.exclude_channels.append(ch)
        elif re.search(rf"\b{re.escape(ch_low)}\b", q_low):
            if ch not in spec.channels:
                spec.channels.append(ch)

    # Handle "paid search" synonym for "Search"
    if "paid search" in q_low and "Search" in df_sample_values.get("channel", []):
        if any("search" in ex for ex in excl_tokens):
            if "Search" not in spec.exclude_channels:
                spec.exclude_channels.append("Search")
        elif "Search" not in spec.channels:
            spec.channels.append("Search")

    # Match against actual market/geography values
    for geo in df_sample_values.get("geography", []):
        geo_low = geo.lower()
        if len(geo_low) >= 4 and re.search(rf"\b{re.escape(geo_low)}\b", q_low):
            if any(geo_low in ex for ex in excl_tokens):
                if geo not in spec.exclude_markets:
                    spec.exclude_markets.append(geo)
            else:
                if geo not in spec.markets:
                    spec.markets.append(geo)

    # Match creative IDs (e.g., CR_SOC_014)
    for cr in df_sample_values.get("creative", []):
        if cr.lower() in q_low and cr not in spec.creatives:
            spec.creatives.append(cr)

    return spec
