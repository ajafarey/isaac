"""Mode 1 — Automated Explore Engine & §7 Discovery Engine."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from backend.analytics.common import (
    clean_num,
    compute_provenance_hash,
    make_bar_chart,
    make_line_chart,
    make_scatter_chart,
    persist_analysis_result,
)
from backend.core.models import (
    AgencyLevel,
    AnalysisResult,
    ChartSpec,
    DiscoveryItem,
    EvidentiaryClass,
    MethodologyLayer,
    QualityCheck,
    QuestionCategory,
    TableData,
    VerifiedMetric,
)
from backend.core.permissions import permissions
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict
from backend.registry_engine import registry
from backend.semantic.metrics_engine import compute_kpi_suite, format_kpi_value, resolve_concept_columns
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


DISCOVERY_CATEGORIES = [
    "unexpected_relationships",
    "nonlinear_relationships",
    "leading_indicators_lags",
    "structural_changes",
    "emerging_trends",
    "performance_deterioration",
    "diminishing_returns",
    "investment_inefficiencies",
    "geographic_opportunities",
    "segment_differences",
    "variable_interactions",
    "potential_confounders",
    "hidden_by_aggregation",
]


def run_auto_explore(dataset_id: str) -> dict[str, Any]:
    """Mode 1 — Automatic dataset assessment producing immediate value before asking a question."""
    ds = get_dataset_detail(dataset_id)
    profile = ds["profile"]
    mappings = get_dataset_mappings_dict(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    concept_map = resolve_concept_columns(df, mappings)

    kpis = compute_kpi_suite(df, mappings, project_id=ds["project_id"])
    eligibility = registry.evaluate_method_eligibility(profile, mappings)

    charts: list[ChartSpec] = []
    tables: list[TableData] = []
    highlights: list[str] = []

    date_col = profile.get("date_column")
    rev_col = concept_map.get("revenue")
    spend_col = concept_map.get("spend")
    ch_col = concept_map.get("channel")
    geo_col = concept_map.get("geography")

    # 1. Time trend chart (Revenue & Spend or primary numeric column)
    if date_col and date_col in df.columns:
        tmp = df.copy()
        tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
        tmp = tmp.dropna(subset=["_dt"]).sort_values("_dt")
        freq = profile.get("time_profile", {}).get("inferred_frequency")
        if freq == "daily" and tmp["_dt"].nunique() > 60:
            tmp["_period"] = tmp["_dt"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
            grain_label = "Weekly Rollup"
        else:
            tmp["_period"] = tmp["_dt"].dt.strftime("%Y-%m-%d")
            grain_label = "Observed Period"

        plot_cols = [c for c in [rev_col, spend_col] if c and c in tmp.columns]
        if not plot_cols and profile["numeric_columns"]:
            plot_cols = profile["numeric_columns"][:2]

        if plot_cols:
            agg = tmp.groupby("_period", as_index=False)[plot_cols].sum()
            series = [{"name": c, "data": [clean_num(v) for v in agg[c].tolist()]} for c in plot_cols]
            charts.append(
                make_line_chart(
                    chart_id="explore_time_trend",
                    title=f"Performance Over Time ({grain_label})",
                    x_data=agg["_period"].tolist(),
                    series=series,
                    subtitle=f"{profile['time_profile']['date_min']} to {profile['time_profile']['date_max']}",
                )
            )
            # First vs last quarter/half trend highlight
            main_col = plot_cols[0]
            if len(agg) >= 6:
                half = len(agg) // 2
                first_avg = agg[main_col].iloc[:half].mean()
                second_avg = agg[main_col].iloc[half:].mean()
                if abs(first_avg) > 1e-9:
                    pct = (second_avg - first_avg) / abs(first_avg) * 100.0
                    highlights.append(
                        f"Average {main_col} shifted {pct:+.1f}% from the first half ({first_avg:,.1f}) to the second half ({second_avg:,.1f}) of the observed range."
                    )

    # 2. Channel performance breakdown (long format OR wide *_spend columns)
    if ch_col and ch_col in df.columns and (rev_col or spend_col):
        num_cols = [c for c in [spend_col, rev_col, concept_map.get("conversions"), concept_map.get("impressions"), concept_map.get("clicks")] if c and c in df.columns]
        grp = df.groupby(ch_col, as_index=False)[num_cols].sum()
        if rev_col and spend_col:
            grp["roas"] = np.where(grp[spend_col] > 0, grp[rev_col] / grp[spend_col], np.nan)
            grp = grp.sort_values("roas", ascending=False)
            charts.append(
                make_bar_chart(
                    chart_id="explore_channel_roas",
                    title="Channel ROAS Comparison (Recalculated from Totals)",
                    categories=grp[ch_col].astype(str).tolist(),
                    values=[clean_num(v) for v in grp["roas"].tolist()],
                    series_name="ROAS (x)",
                    subtitle="Aggregated strictly as SUM(revenue) / SUM(spend)",
                )
            )
            best_row = grp.iloc[0]
            worst_row = grp.iloc[-1]
            highlights.append(
                f"Across {len(grp)} channels, {best_row[ch_col]} leads efficiency at {best_row['roas']:.2f}x ROAS while {worst_row[ch_col]} trails at {worst_row['roas']:.2f}x."
            )
        tables.append(
            TableData(
                table_id="explore_channel_table",
                title="Channel Performance Summary",
                columns=list(grp.columns),
                rows=[{k: clean_num(v) if isinstance(v, (int, float, np.number)) else str(v) for k, v in r.items()} for r in grp.to_dict(orient="records")],
                total_rows=len(grp),
            )
        )
    else:
        wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in df.columns]
        if wide_spend:
            totals = {c: float(df[c].sum(skipna=True)) for c in wide_spend}
            sorted_items = sorted(totals.items(), key=lambda x: x[1], reverse=True)
            charts.append(
                make_bar_chart(
                    chart_id="explore_wide_spend",
                    title="Total Investment by Channel",
                    categories=[k.replace("_spend", "").replace("_", " ").title() for k, _ in sorted_items],
                    values=[round(v, 2) for _, v in sorted_items],
                    series_name="Total Spend ($)",
                )
            )
            top_ch, top_val = sorted_items[0]
            total_inv = sum(totals.values())
            highlights.append(
                f"{top_ch.replace('_spend', '').replace('_', ' ').title()} accounts for {top_val / max(total_inv, 1) * 100:.1f}% of tracked media investment (${top_val:,.0f})."
            )

    # 3. Top correlations chart
    top_corrs = profile.get("top_correlations", [])[:8]
    if top_corrs:
        charts.append(
            make_bar_chart(
                chart_id="explore_top_correlations",
                title="Strongest Linear Relationships (Pearson r)",
                categories=[f"{c['col_a']} vs {c['col_b']}" for c in top_corrs],
                values=[c["pearson_r"] for c in top_corrs],
                series_name="Pearson r",
                horizontal=True,
                color_by_sign=True,
            )
        )

    # 4. Suggested business questions tailored to available data
    suggested_questions: list[dict[str, Any]] = []
    available_ids = {m["method_id"] for m in eligibility["available"]}
    if "kpi_driver_decomposition" in available_ids:
        suggested_questions.append({
            "question": "Why did ROAS change in the most recent period?",
            "method_id": "kpi_driver_decomposition",
            "category": "Diagnostic",
        })
    if "response_curve_fitting" in available_ids or "mmm_adstock_saturation" in available_ids:
        suggested_questions.append({
            "question": "Are there diminishing returns in Paid Social or other channels?",
            "method_id": "mmm_adstock_saturation" if "mmm_adstock_saturation" in available_ids else "response_curve_fitting",
            "category": "Prescriptive",
        })
    if "seasonal_decomposition" in available_ids:
        suggested_questions.append({
            "question": "How much revenue variation is explained by seasonality?",
            "method_id": "seasonal_decomposition",
            "category": "Diagnostic",
        })
    if "geographic_opportunity" in available_ids:
        suggested_questions.append({
            "question": "Which geographic markets are underperforming or offer expansion headroom?",
            "method_id": "geographic_opportunity",
            "category": "Descriptive",
        })
    if "creative_fatigue_analysis" in available_ids:
        suggested_questions.append({
            "question": "Are our campaigns experiencing creative fatigue?",
            "method_id": "creative_fatigue_analysis",
            "category": "Diagnostic",
        })
    if "time_series_forecast" in available_ids:
        suggested_questions.append({
            "question": "What are revenue and conversions likely to be over the next 12 periods?",
            "method_id": "time_series_forecast",
            "category": "Predictive",
        })
    if "equation_discovery" in available_ids:
        suggested_questions.append({
            "question": "What mathematical equation best explains revenue from our investments?",
            "method_id": "equation_discovery",
            "category": "Predictive",
        })

    return {
        "dataset_id": dataset_id,
        "dataset_name": ds["name"],
        "dimensions": {"rows": profile["row_count"], "columns": profile["column_count"], "duplicate_rows": profile["duplicate_rows"]},
        "time_profile": profile["time_profile"],
        "headline_kpis": [k.model_dump() for k in kpis[:10]],
        "highlights": highlights,
        "quality_warnings": profile.get("quality_warnings", []),
        "eligibility": eligibility,
        "suggested_questions": suggested_questions,
        "charts": [c.model_dump() for c in charts],
        "tables": [t.model_dump() for t in tables],
        "discovery_categories": DISCOVERY_CATEGORIES,
    }


def run_discovery_engine(
    dataset_id: str,
    categories: list[str] | None = None,
    autonomous: bool = False,
) -> dict[str, Any]:
    """§7 Discovery Engine: scans dataset across requested categories, ranks findings by 6 criteria, enforces L0 vs L2."""
    ds = get_dataset_detail(dataset_id)
    req_level = AgencyLevel.L2 if autonomous else AgencyLevel.L0
    permissions.check_permission(
        agency_level=req_level,
        capability="discovery_engine",
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        enforce=True,
    )

    selected = set(categories) if categories else set(DISCOVERY_CATEGORIES)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = profile.get("date_column")
    rev_col = concept_map.get("revenue") or (profile["numeric_columns"][-1] if profile["numeric_columns"] else None)
    spend_col = concept_map.get("spend")
    ch_col = concept_map.get("channel")
    geo_col = concept_map.get("geography")
    cr_col = concept_map.get("creative")
    clicks_col = concept_map.get("clicks")
    imps_col = concept_map.get("impressions")

    discoveries: list[DiscoveryItem] = []

    def _add(
        cat: str,
        title: str,
        summary: str,
        cls: EvidentiaryClass,
        mag: float,
        stab: float,
        rel: float,
        qual: float,
        fin: float,
        act: float,
        metrics: dict[str, Any],
        chart: ChartSpec | None = None,
        method_id: str | None = None,
        params: dict[str, Any] | None = None,
        follow_up: str = "",
    ) -> None:
        comp = round(0.22 * mag + 0.16 * stab + 0.18 * rel + 0.16 * qual + 0.14 * fin + 0.14 * act, 2)
        discoveries.append(
            DiscoveryItem(
                discovery_id=db.new_id("disc"),
                category=cat,
                title=title,
                summary=summary,
                classification=cls,
                magnitude=round(mag, 2),
                stability=round(stab, 2),
                business_relevance=round(rel, 2),
                evidence_quality=round(qual, 2),
                financial_impact_score=round(fin, 2),
                actionability=round(act, 2),
                composite_score=comp,
                metrics=metrics,
                chart=chart,
                recommended_method_id=method_id,
                recommended_params=params or {},
                follow_up_question=follow_up,
            )
        )

    # 1. Performance deterioration & structural changes (monthly / rolling ROAS or target drop)
    if date_col and rev_col and ({"performance_deterioration", "structural_changes", "emerging_trends"} & selected):
        tmp = df.copy()
        tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
        tmp = tmp.dropna(subset=["_dt"])
        tmp["_ym"] = tmp["_dt"].dt.to_period("M").astype(str)
        agg_cols = [c for c in [rev_col, spend_col] if c and c in tmp.columns]
        m_df = tmp.groupby("_ym", as_index=False)[agg_cols].sum().sort_values("_ym")
        if len(m_df) >= 4:
            if spend_col and spend_col in m_df.columns:
                m_df["_kpi"] = np.where(m_df[spend_col] > 0, m_df[rev_col] / m_df[spend_col], np.nan)
                kpi_label = "ROAS"
            else:
                m_df["_kpi"] = m_df[rev_col]
                kpi_label = rev_col
            mean_k = float(m_df["_kpi"].mean())
            std_k = float(m_df["_kpi"].std(ddof=1)) or 1e-6
            min_idx = m_df["_kpi"].idxmin()
            worst_row = m_df.loc[min_idx]
            z_drop = (worst_row["_kpi"] - mean_k) / std_k
            if "performance_deterioration" in selected and z_drop < -1.1:
                pct_below = (worst_row["_kpi"] - mean_k) / max(abs(mean_k), 1e-6) * 100.0
                _add(
                    "performance_deterioration",
                    f"Sharp {kpi_label} deterioration detected in {worst_row['_ym']}",
                    f"{kpi_label} fell to {worst_row['_kpi']:.2f} in {worst_row['_ym']}, which is {abs(pct_below):.1f}% below the dataset average ({mean_k:.2f}, z={z_drop:.2f}).",
                    EvidentiaryClass.OBSERVED,
                    min(100.0, abs(z_drop) * 32.0),
                    85.0,
                    95.0,
                    90.0,
                    92.0,
                    95.0,
                    {"period": worst_row["_ym"], "observed_kpi": round(float(worst_row["_kpi"]), 4), "average_kpi": round(mean_k, 4), "pct_vs_avg": round(pct_below, 2)},
                    chart=make_line_chart("disc_perf_det", f"Monthly {kpi_label} Trajectory", m_df["_ym"].tolist(), [{"name": kpi_label, "data": [clean_num(v) for v in m_df["_kpi"].tolist()]}]),
                    method_id="kpi_driver_decomposition",
                    params={"target_kpi": "roas" if kpi_label == "ROAS" else "revenue", "comparison_period": worst_row["_ym"], "allow_worst_selection": True},
                    follow_up=f"Why did {kpi_label} decline in {worst_row['_ym']}?",
                )

            # Emerging trend check via linear slope over time
            if "emerging_trends" in selected:
                x = np.arange(len(m_df), dtype=float)
                slope, _, r_val, p_val, _ = stats.linregress(x, m_df[rev_col].values)
                if p_val < 0.10 and abs(r_val) > 0.35:
                    direction = "upward" if slope > 0 else "downward"
                    _add(
                        "emerging_trends",
                        f"Statistically significant {direction} trend in {rev_col}",
                        f"Monthly {rev_col} exhibits a {direction} trend of {slope:+,.0f} per month (r={r_val:.2f}, p={p_val:.4f}).",
                        EvidentiaryClass.ESTIMATED,
                        min(100.0, abs(r_val) * 100.0),
                        82.0,
                        88.0,
                        86.0,
                        85.0,
                        78.0,
                        {"monthly_slope": round(float(slope), 2), "r": round(float(r_val), 3), "p_value": round(float(p_val), 4)},
                        method_id="seasonal_decomposition",
                        params={"target_column": rev_col},
                        follow_up=f"How much variation in {rev_col} is trend vs seasonality?",
                    )

    # 2. Diminishing returns & nonlinear relationships
    if rev_col and ({"diminishing_returns", "nonlinear_relationships"} & selected):
        wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in df.columns]
        candidates = wide_spend if wide_spend else ([spend_col] if spend_col else [])
        for col in candidates[:5]:
            sub = df[[col, rev_col]].dropna()
            sub = sub[sub[col] > 0]
            if len(sub) < 20:
                continue
            x = sub[col].values.astype(float)
            y = sub[rev_col].values.astype(float)
            r_lin = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else 0.0
            r_log = float(np.corrcoef(np.log1p(x), y)[0, 1]) if np.std(np.log1p(x)) > 0 and np.std(y) > 0 else 0.0
            # Check marginal ratio in top vs bottom spend quartile
            q25, q75 = np.percentile(x, [25, 75])
            low_eff = float(y[x <= q25].sum() / max(x[x <= q25].sum(), 1e-6))
            high_eff = float(y[x >= q75].sum() / max(x[x >= q75].sum(), 1e-6))
            if r_log > r_lin + 0.015 or (high_eff < low_eff * 0.80 and low_eff > 0):
                drop_pct = (1.0 - high_eff / max(low_eff, 1e-6)) * 100.0
                _add(
                    "diminishing_returns",
                    f"Diminishing returns detected in {col}",
                    f"Average return per dollar on '{col}' drops by {drop_pct:.1f}% between the lowest spend quartile ({low_eff:.2f}x) and highest spend quartile ({high_eff:.2f}x); log-fit correlation ({r_log:.3f}) outperforms linear ({r_lin:.3f}).",
                    EvidentiaryClass.ESTIMATED,
                    min(100.0, max(45.0, abs(drop_pct) * 1.4)),
                    84.0,
                    94.0,
                    82.0,
                    93.0,
                    92.0,
                    {"column": col, "low_quartile_efficiency": round(low_eff, 3), "high_quartile_efficiency": round(high_eff, 3), "r_linear": round(r_lin, 3), "r_log": round(r_log, 3)},
                    method_id="response_curve_fitting",
                    params={"spend_column": col, "target_column": rev_col},
                    follow_up=f"Estimate the saturation curve for {col} and test reallocating budget in Scenario Lab.",
                )

    # 3. Leading indicators / lagged effects
    if date_col and rev_col and "leading_indicators_lags" in selected:
        wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in df.columns]
        lag_cands = wide_spend[:4] if wide_spend else ([spend_col] if spend_col else [])
        tmp = df.sort_values(date_col)
        for col in lag_cands:
            s_x = tmp.groupby(date_col)[col].sum()
            s_y = tmp.groupby(date_col)[rev_col].sum()
            if len(s_x) < 25:
                continue
            r0 = float(s_x.corr(s_y)) if pd.notna(s_x.corr(s_y)) else 0.0
            best_lag, best_r = 0, r0
            for lag in range(1, 5):
                rl = s_x.shift(lag).corr(s_y)
                if pd.notna(rl) and rl > best_r + 0.03:
                    best_lag, best_r = lag, float(rl)
            if best_lag > 0:
                _add(
                    "leading_indicators_lags",
                    f"Lagged carryover effect: '{col}' leads {rev_col} by {best_lag} period(s)",
                    f"Shifting '{col}' forward by {best_lag} period(s) improves correlation with {rev_col} from r={r0:.3f} (lag 0) to r={best_r:.3f}, indicating carryover/adstock effects.",
                    EvidentiaryClass.ESTIMATED,
                    min(100.0, best_r * 95.0),
                    78.0,
                    86.0,
                    80.0,
                    84.0,
                    82.0,
                    {"predictor": col, "optimal_lag": best_lag, "lag0_r": round(r0, 3), "optimal_r": round(best_r, 3)},
                    method_id="lag_cross_correlation",
                    params={"predictor_column": col, "target_column": rev_col, "max_lag": 6},
                    follow_up=f"Analyze lag and adstock carryover for {col}.",
                )

    # 4. Geographic opportunities
    if geo_col and rev_col and spend_col and "geographic_opportunities" in selected:
        g = df.groupby(geo_col, as_index=False)[[spend_col, rev_col]].sum()
        g["roas"] = np.where(g[spend_col] > 0, g[rev_col] / g[spend_col], np.nan)
        g = g.dropna(subset=["roas"])
        if len(g) >= 5:
            port_roas = float(g[rev_col].sum() / max(g[spend_col].sum(), 1e-6))
            g["index"] = (g["roas"] / max(port_roas, 1e-6)) * 100.0
            top_m = g.sort_values("index", ascending=False).iloc[0]
            bot_m = g.sort_values("index", ascending=True).iloc[0]
            spread = float(top_m["index"] - bot_m["index"])
            if spread > 15.0:
                _add(
                    "geographic_opportunities",
                    f"Wide geographic efficiency spread ({bot_m[geo_col]} vs {top_m[geo_col]})",
                    f"{top_m[geo_col]} outperforms portfolio ROAS at Index {top_m['index']:.0f} ({top_m['roas']:.2f}x), while {bot_m[geo_col]} trails at Index {bot_m['index']:.0f} ({bot_m['roas']:.2f}x).",
                    EvidentiaryClass.OBSERVED,
                    min(100.0, spread * 1.6),
                    88.0,
                    90.0,
                    92.0,
                    86.0,
                    89.0,
                    {"top_market": str(top_m[geo_col]), "top_index": round(float(top_m["index"]), 1), "bottom_market": str(bot_m[geo_col]), "bottom_index": round(float(bot_m["index"]), 1)},
                    method_id="geographic_opportunity",
                    params={"geography_column": geo_col},
                    follow_up="Which geographic markets are underperforming and where should we shift spend?",
                )

    # 5. Creative fatigue / investment inefficiencies
    if date_col and cr_col and clicks_col and imps_col and ({"investment_inefficiencies", "performance_deterioration"} & selected):
        tmp = df[[date_col, cr_col, clicks_col, imps_col]].dropna().copy()
        tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
        tmp = tmp.dropna(subset=["_dt"])
        tmp["_ym"] = tmp["_dt"].dt.to_period("M").astype(str)
        fatigued = []
        for asset, grp in tmp.groupby(cr_col):
            m = grp.groupby("_ym", as_index=False)[[clicks_col, imps_col]].sum().sort_values("_ym")
            if len(m) < 4:
                continue
            m["ctr"] = m[clicks_col] / np.maximum(m[imps_col], 1.0)
            first_ctr = float(m["ctr"].iloc[:2].mean())
            last_ctr = float(m["ctr"].iloc[-2:].mean())
            pct_chg = (last_ctr - first_ctr) / max(first_ctr, 1e-9) * 100.0
            if pct_chg < -15.0:
                fatigued.append((str(asset), pct_chg, first_ctr, last_ctr))
        if fatigued:
            fatigued.sort(key=lambda x: x[1])
            worst_asset, pct_chg, f_ctr, l_ctr = fatigued[0]
            _add(
                "investment_inefficiencies",
                f"Creative fatigue detected on asset '{worst_asset}' ({pct_chg:.1f}% CTR decay)",
                f"Asset '{worst_asset}' declined from {f_ctr * 100:.2f}% CTR early in flight to {l_ctr * 100:.2f}% recently ({pct_chg:.1f}%), signaling audience wearout.",
                EvidentiaryClass.OBSERVED,
                min(100.0, abs(pct_chg) * 2.0),
                86.0,
                91.0,
                90.0,
                84.0,
                96.0,
                {"creative_id": worst_asset, "ctr_change_pct": round(pct_chg, 2), "early_ctr": round(f_ctr, 5), "late_ctr": round(l_ctr, 5)},
                method_id="creative_fatigue_analysis",
                params={"creative_column": cr_col},
                follow_up="Are our campaigns experiencing creative fatigue?",
            )

    # 6. Simpson's Paradox / Relationships hidden by aggregation & Potential confounders
    if ch_col and spend_col and rev_col and ({"hidden_by_aggregation", "potential_confounders", "segment_differences"} & selected):
        sub = df[[ch_col, spend_col, rev_col]].dropna()
        if len(sub) >= 40:
            overall_r = float(sub[spend_col].corr(sub[rev_col]))
            group_rs = []
            for ch_name, grp in sub.groupby(ch_col):
                if len(grp) >= 15 and grp[spend_col].std() > 0 and grp[rev_col].std() > 0:
                    group_rs.append((str(ch_name), float(grp[spend_col].corr(grp[rev_col]))))
            if group_rs:
                avg_group_r = float(np.mean([r for _, r in group_rs]))
                min_ch, min_r = min(group_rs, key=lambda x: x[1])
                max_ch, max_r = max(group_rs, key=lambda x: x[1])
                if abs(overall_r - avg_group_r) > 0.12 or (max_r - min_r) > 0.25:
                    _add(
                        "hidden_by_aggregation",
                        f"Channel mix masks divergent spend-to-revenue dynamics ({min_ch} vs {max_ch})",
                        f"Aggregate spend-revenue correlation is r={overall_r:.2f}, but within-channel relationships diverge sharply from r={min_r:.2f} ({min_ch}) to r={max_r:.2f} ({max_ch}). Channel composition is a confounding dimension.",
                        EvidentiaryClass.OBSERVED,
                        min(100.0, abs(max_r - min_r) * 120.0),
                        83.0,
                        89.0,
                        88.0,
                        82.0,
                        87.0,
                        {"overall_r": round(overall_r, 3), "avg_within_channel_r": round(avg_group_r, 3), "lowest_channel": min_ch, "lowest_r": round(min_r, 3), "highest_channel": max_ch, "highest_r": round(max_r, 3)},
                        method_id="descriptive_group_ranking",
                        params={"dimension_column": ch_col},
                        follow_up="Compare channel performance and check for aggregation bias.",
                    )

    # 7. Unexpected / multicollinearity confounders across numeric columns
    if len(profile["numeric_columns"]) >= 3 and ({"potential_confounders", "unexpected_relationships", "variable_interactions"} & selected):
        top_c = [c for c in profile.get("top_correlations", []) if abs(c["pearson_r"]) >= 0.72 and c["col_a"] != rev_col and c["col_b"] != rev_col]
        if top_c:
            pair = top_c[0]
            _add(
                "potential_confounders",
                f"Strong collinearity between '{pair['col_a']}' and '{pair['col_b']}' (r={pair['pearson_r']:.2f})",
                f"High co-movement (r={pair['pearson_r']:.2f}) between predictors can confound unregularized regressions and obscure individual attribution.",
                EvidentiaryClass.OBSERVED,
                min(100.0, abs(pair["pearson_r"]) * 100.0),
                90.0,
                84.0,
                92.0,
                74.0,
                85.0,
                pair,
                method_id="correlation_matrix",
                params={"target_column": rev_col},
                follow_up="Run correlation, mutual information, and VIF multicollinearity diagnostics.",
            )

    discoveries.sort(key=lambda d: d.composite_score, reverse=True)
    return {
        "dataset_id": dataset_id,
        "mode": "autonomous_L2" if autonomous else "user_initiated_L0",
        "categories_scanned": sorted(list(selected)),
        "discovery_count": len(discoveries),
        "discoveries": [d.model_dump() for d in discoveries],
    }
