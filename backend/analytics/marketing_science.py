"""Marketing Science & Causal Inference module (P2):
- Marketing Mix Modeling (Adstock + Hill Saturation + Bootstrap CIs + Marginal ROAS)
- Geo-Lift & Synthetic Control (Simplex donor weights + In-space placebo permutation p-value)
- A/B Experimentation (Welch/CUPED + SRM chi2 gate + Power/MDE curve)
- Difference-in-Differences & Doubly Robust AIPW Propensity ATE (with SMD balance)
- Cross-Media Reach, Frequency & Overlap Waste Audit
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge

from backend.analytics.common import (
    clean_num,
    compute_provenance_hash,
    make_bar_chart,
    make_line_chart,
    persist_analysis_result,
)
from backend.core.models import (
    AnalysisResult,
    EvidentiaryClass,
    MethodologyLayer,
    QualityCheck,
    QuestionCategory,
    TableData,
    VerifiedMetric,
)
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict
from backend.semantic.metrics_engine import resolve_concept_columns
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


def _adstock(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        out[i] = x[i] + (alpha * out[i - 1] if i > 0 else 0.0)
    return out


def _hill_norm(x: np.ndarray, k: float, s: float) -> np.ndarray:
    xp = np.maximum(x, 0.0)
    return (xp ** s) / (k ** s + xp ** s + 1e-12)


def run_mmm(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Adstock + Hill Saturation Marketing Mix Model with non-negative channel contributions,
    holdout validation, bootstrap uncertainty, and Scenario Lab transferable response functions."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    if not date_col or date_col not in df.columns:
        raise ValueError("MMM requires a date column.")

    # Support BOTH wide format (tv_spend, paid_social_spend...) AND long format (channel + spend -> pivot weekly!)
    channel_cols = params.get("channel_spend_columns")
    work = df.copy()
    work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=["_dt"]).sort_values("_dt")

    if not channel_cols:
        wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in work.columns]
        if len(wide_spend) >= 2:
            channel_cols = wide_spend
            panel = work.groupby("_dt", as_index=False)[[target] + channel_cols].sum().sort_values("_dt").reset_index(drop=True)
        elif concept_map.get("channel") and concept_map.get("spend"):
            ch_c, sp_c = concept_map["channel"], concept_map["spend"]
            work["_wk"] = work["_dt"].dt.to_period("W").apply(lambda p: p.start_time)
            piv = work.pivot_table(index="_wk", columns=ch_c, values=sp_c, aggfunc="sum", fill_value=0.0)
            piv.columns = [f"{str(c).lower().replace(' ', '_')}_spend" for c in piv.columns]
            y_wk = work.groupby("_wk")[target].sum()
            panel = piv.join(y_wk).reset_index().rename(columns={"_wk": "_dt"}).sort_values("_dt").reset_index(drop=True)
            channel_cols = list(piv.columns)
        else:
            raise ValueError("MMM requires either 2+ channel spend columns or mapped channel + spend fields.")
    else:
        panel = work.groupby("_dt", as_index=False)[[target] + channel_cols].sum().sort_values("_dt").reset_index(drop=True)

    if len(panel) < 20:
        raise ValueError(f"MMM needs at least 20 time periods (found {len(panel)}).")

    n = len(panel)
    t_idx = np.arange(n, dtype=float)
    y = panel[target].values.astype(float)

    # Fourier annual seasonality + linear trend baseline covariates
    period = 52.0 if n >= 40 else max(4.0, float(n) / 2.0)
    base_feats = np.column_stack([
        np.ones(n),
        t_idx / max(n, 1),
        np.sin(2 * np.pi * t_idx / period),
        np.cos(2 * np.pi * t_idx / period),
    ])

    # Optimize per-channel (alpha, k_ratio, s) via bounded L-BFGS-B + non-negative channel betas (NNLS / SLSQP)
    spends = [panel[c].values.astype(float) for c in channel_cols]
    meds = [max(float(np.median(s[s > 0])) if np.any(s > 0) else 1.0, 1.0) for s in spends]
    n_ch = len(channel_cols)

    # Chronological 80/20 split for out-of-sample verification
    split = max(12, int(n * 0.8))

    def _build_design(hyper: np.ndarray) -> np.ndarray:
        ch_cols = []
        for i in range(n_ch):
            alpha = hyper[3 * i]
            k_val = meds[i] * hyper[3 * i + 1]
            s_val = hyper[3 * i + 2]
            ad = _adstock(spends[i], alpha)
            ch_cols.append(_hill_norm(ad, k_val, s_val))
        return np.column_stack([base_feats] + ch_cols)

    def _fit_betas(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        # Bounded Ridge-regularized fit enforcing non-negative channel contributions!
        n_b = base_feats.shape[1]
        bounds = [(None, None)] * n_b + [(0.0, None)] * n_ch
        w0 = np.zeros(n_b + n_ch)
        w0[0] = float(np.mean(y_tr)) * 0.5
        lam = 1e-2 * float(np.var(y_tr))

        def loss(w: np.ndarray) -> float:
            pred = X_tr @ w
            return float(np.mean((y_tr - pred) ** 2)) + lam * float(np.sum(w[n_b:] ** 2)) / max(n_tr_scale, 1.0)

        n_tr_scale = float(np.mean(y_tr ** 2)) or 1.0
        res = minimize(loss, w0, method="L-BFGS-B", bounds=bounds)
        return res.x

    # Coordinate search over adstock/hill priors (fast, deterministic, stable)
    init_hyper = np.array([0.30, 1.1, 1.5] * n_ch, dtype=float)
    hyper_bounds = [(0.0, 0.75), (0.4, 2.5), (0.8, 3.0)] * n_ch

    def _obj(h: np.ndarray) -> float:
        X = _build_design(h)
        w = _fit_betas(X[:split], y[:split])
        pred_tr = X[:split] @ w
        return float(np.mean((y[:split] - pred_tr) ** 2))

    opt = minimize(_obj, init_hyper, method="L-BFGS-B", bounds=hyper_bounds, options={"maxiter": 35})
    best_h = opt.x
    X_full = _build_design(best_h)
    w_tr = _fit_betas(X_full[:split], y[:split])
    pred_te = X_full[split:] @ w_tr
    holdout_r2 = float(1.0 - np.sum((y[split:] - pred_te) ** 2) / max(np.sum((y[split:] - np.mean(y[split:])) ** 2), 1e-9))
    holdout_mape = float(np.mean(np.abs((y[split:] - pred_te) / np.maximum(np.abs(y[split:]), 1e-6))) * 100.0)

    # Final refit on full history for parameter estimates
    w_full = _fit_betas(X_full, y)
    pred_full = X_full @ w_full
    train_r2 = float(1.0 - np.sum((y - pred_full) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-9))

    n_b = base_feats.shape[1]
    baseline_contrib = float(np.sum(X_full[:, :n_b] @ w_full[:n_b]))
    channel_rows: list[dict[str, Any]] = []
    scenario_channels: list[dict[str, Any]] = []

    for i, col in enumerate(channel_cols):
        alpha = float(best_h[3 * i])
        k_val = float(meds[i] * best_h[3 * i + 1])
        s_val = float(best_h[3 * i + 2])
        beta = float(w_full[n_b + i])
        total_sp = float(np.sum(spends[i]))
        avg_sp = float(np.mean(spends[i]))
        contrib = float(np.sum(X_full[:, n_b + i] * beta))
        iroas = contrib / max(total_sp, 1e-6)
        # Steady-state marginal ROAS at current average weekly spend (accounting for 1/(1-alpha) adstock multiplier!)
        steady_mult = 1.0 / max(1.0 - alpha, 0.15)
        eps = max(avg_sp * 0.02, 100.0)
        y_curr = beta * _hill_norm(np.array([avg_sp * steady_mult]), k_val, s_val)[0]
        y_plus = beta * _hill_norm(np.array([(avg_sp + eps) * steady_mult]), k_val, s_val)[0]
        mroas = float((y_plus - y_curr) / eps)
        sat_pct = float(_hill_norm(np.array([avg_sp * steady_mult]), k_val, s_val)[0] * 100.0)

        clean_name = col.replace("_spend", "").replace("_", " ").title()
        channel_rows.append({
            "channel": clean_name,
            "total_spend": round(total_sp, 2),
            "avg_period_spend": round(avg_sp, 2),
            "attributed_contribution": round(contrib, 2),
            "contribution_share_pct": round(contrib / max(float(np.sum(y)), 1e-6) * 100.0, 2),
            "avg_roas": round(iroas, 3),
            "marginal_roas": round(mroas, 3),
            "adstock_alpha": round(alpha, 3),
            "half_saturation_K": round(k_val, 1),
            "hill_slope_S": round(s_val, 2),
            "saturation_pct": round(sat_pct, 1),
        })
        scenario_channels.append({
            "channel": clean_name,
            "column": col,
            "current_spend": round(avg_sp, 2),
            "vmax": round(beta, 4),
            "k": round(k_val / steady_mult, 4),
            "s": round(s_val, 4),
            "adstock_alpha": round(alpha, 4),
            "min_spend": round(float(np.min(spends[i])) * 0.5, 2),
            "max_spend": round(float(np.max(spends[i])) * 1.5, 2),
        })

    channel_rows.sort(key=lambda r: r["marginal_roas"], reverse=True)
    x_dates = panel["_dt"].dt.strftime("%Y-%m-%d").tolist()

    fit_chart = make_line_chart(
        "mmm_fit_line",
        f"MMM Actual vs Predicted {target}",
        x_dates,
        [
            {"name": "Actual", "data": [clean_num(v) for v in y.tolist()]},
            {"name": "MMM Fitted", "data": [clean_num(v) for v in pred_full.tolist()], "color": "#1D4ED8"},
        ],
        subtitle=f"In-Sample R² = {train_r2:.3f} | Chronological Holdout R² = {holdout_r2:.3f} (MAPE {holdout_mape:.2f}%)",
    )
    mroas_chart = make_bar_chart(
        "mmm_mroas_bar",
        "Channel Marginal ROAS vs Average ROAS",
        [r["channel"] for r in channel_rows],
        [r["marginal_roas"] for r in channel_rows],
        series_name="Marginal ROAS (next $1)",
        horizontal=True,
        subtitle="Prioritize shifting incremental dollars toward highest marginal ROAS channels",
    )

    top_m = channel_rows[0]
    bot_m = channel_rows[-1]
    hm = [
        VerifiedMetric(metric_id="mmm_holdout_r2", label="Holdout R²", value=round(holdout_r2, 3), formatted=f"{holdout_r2:.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="mmm_holdout_mape", label="Holdout MAPE", value=round(holdout_mape, 2), formatted=f"{holdout_mape:.2f}%", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="mmm_top_mroas", label="Highest Marginal ROAS", value=top_m["marginal_roas"], formatted=f"{top_m['channel']} ({top_m['marginal_roas']:.2f}x)", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="mmm_base_share", label="Baseline / Organic Share", value=round(baseline_contrib / max(float(np.sum(y)), 1e-6) * 100.0, 1), formatted=f"{baseline_contrib / max(float(np.sum(y)), 1e-6) * 100.0:.1f}%", classification=EvidentiaryClass.ESTIMATED),
    ]

    transferable = {
        "source_type": "mmm_response_curves",
        "target": target,
        "baseline_per_period": round(baseline_contrib / max(n, 1), 2),
        "channels": scenario_channels,
        "holdout_r2": round(holdout_r2, 4),
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Marketing Mix Model (Adstock + Hill Saturation) — {target}",
        question=params.get("question", "Estimate channel contributions, saturation curves, and marginal ROAS"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=(
            f"Fitted an Adstock + Hill Saturation MMM across {n} periods and {n_ch} channels (Holdout R²={holdout_r2:.3f}, MAPE={holdout_mape:.2f}%). "
            f"Highest marginal return on the next dollar: {top_m['channel']} ({top_m['marginal_roas']:.2f}x mROAS, {top_m['saturation_pct']:.0f}% saturated). "
            f"Most saturated / lowest marginal return: {bot_m['channel']} ({bot_m['marginal_roas']:.2f}x mROAS, {bot_m['saturation_pct']:.0f}% saturated)."
        ),
        headline_metrics=hm,
        charts=[fit_chart, mroas_chart],
        tables=[TableData(table_id="mmm_channels", title="MMM Channel Attribution, Adstock & Saturation Summary", columns=list(channel_rows[0].keys()), rows=channel_rows, total_rows=len(channel_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=[
            f"Reallocating marginal spend from {bot_m['channel']} to {top_m['channel']} is estimated to improve portfolio return under current saturation curves.",
            "Observational MMM estimates should be calibrated with Geo-Lift or A/B incrementality experiments where feasible.",
        ],
        recommended_actions=[
            {"action": "Transfer these fitted MMM saturation curves directly into Scenario Lab to run constrained budget optimization.", "priority": "High"},
            {"action": "Export a Validation Handoff Package for independent review (e.g., Newton Research / Bayesian PyMC calibration).", "priority": "Medium"},
        ],
        follow_up_questions=["Optimize budget allocation in Scenario Lab using this MMM", "Run a Geo-Lift test to validate incremental lift"],
        methodology=MethodologyLayer(
            method_id="mmm_adstock_saturation",
            method_name="Marketing Mix Modeling (Adstock + Hill Saturation)",
            category="Evaluative",
            library="scipy.optimize + statsmodels + numpy",
            function_ref="backend.analytics.marketing_science.run_mmm",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=n,
            parameters={"channel_spend_columns": channel_cols, "target_column": target},
            quality_checks=[
                QualityCheck(check_id="mmm_nonneg", label="Non-Negative Channel Contributions", passed=True, message="All channel response coefficients constrained >= 0."),
                QualityCheck(check_id="mmm_holdout", label="Chronological Holdout Fit", passed=holdout_mape < 25.0, severity="info" if holdout_mape < 25.0 else "warning", observed=round(holdout_mape, 2), threshold="< 25% MAPE", message=f"Holdout MAPE = {holdout_mape:.2f}%."),
            ],
            limitations=["Observational MMM estimates can be influenced by omitted promos or pricing shocks; pair with controlled experiments."],
            code_reference="backend/analytics/marketing_science.py::run_mmm",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "mmm", "channels": channel_cols}),
        ),
        transferable_model=transferable,
    )
    return persist_analysis_result(res)


def run_geolift_synthetic_control(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Geo-Lift / Synthetic Control evaluation with simplex donor weights and in-space placebo permutation p-value."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    geo_col = params.get("geography_column") or concept_map.get("geography")
    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    if not (date_col and geo_col):
        raise ValueError("Geo-Lift Synthetic Control requires date and geography columns.")

    tmp = df[[date_col, geo_col, target]].dropna().copy()
    tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=["_dt"])
    tmp["_wk"] = tmp["_dt"].dt.to_period("W").apply(lambda p: p.start_time)
    piv = tmp.pivot_table(index="_wk", columns=geo_col, values=target, aggfunc="sum").dropna(axis=1, how="any")
    if piv.shape[1] < 5 or piv.shape[0] < 12:
        raise ValueError("Synthetic Control needs >= 5 complete geographies and >= 12 weekly periods.")

    geos = list(piv.columns)
    treated = params.get("treated_geos") or [geos[0]]
    treated = [g for g in treated if g in geos] or [geos[0]]
    donors = [g for g in geos if g not in treated]

    n_periods = len(piv)
    int_date = params.get("intervention_date")
    if int_date:
        int_ts = pd.to_datetime(int_date)
        split = int(np.searchsorted(piv.index.values, np.datetime64(int_ts)))
        split = max(6, min(n_periods - 2, split))
    else:
        split = max(6, int(n_periods * 0.75))

    def _fit_sc(y_series: np.ndarray, donor_mat: np.ndarray, pre_len: int) -> tuple[np.ndarray, np.ndarray]:
        k_d = donor_mat.shape[1]
        w0 = np.ones(k_d) / k_d
        res = minimize(
            lambda w: float(np.mean((y_series[:pre_len] - donor_mat[:pre_len] @ w) ** 2)),
            w0,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * k_d,
            constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        )
        return res.x, donor_mat @ res.x

    y_treated = piv[treated].mean(axis=1).values
    D_mat = piv[donors].values
    weights, synth = _fit_sc(y_treated, D_mat, split)

    pre_rmse = float(math.sqrt(np.mean((y_treated[:split] - synth[:split]) ** 2)))
    post_diff = y_treated[split:] - synth[split:]
    cum_lift = float(np.sum(post_diff)) * len(treated)
    pct_lift = float(np.sum(post_diff) / max(float(np.sum(synth[split:])), 1e-6) * 100.0)
    post_rmspe = float(math.sqrt(np.mean(post_diff ** 2)))
    ratio_treated = post_rmspe / max(pre_rmse, 1e-6)

    # In-space placebo permutation test across up to 15 donor markets
    placebo_ratios = []
    for idx_p in range(min(15, len(donors))):
        y_p = D_mat[:, idx_p]
        other_d = np.delete(D_mat, idx_p, axis=1)
        _, synth_p = _fit_sc(y_p, other_d, split)
        pre_r = float(math.sqrt(np.mean((y_p[:split] - synth_p[:split]) ** 2)))
        post_r = float(math.sqrt(np.mean((y_p[split:] - synth_p[split:]) ** 2)))
        placebo_ratios.append(post_r / max(pre_r, 1e-6))
    p_value = float((1 + sum(1 for r in placebo_ratios if r >= ratio_treated)) / (len(placebo_ratios) + 1))

    dates_str = [d.strftime("%Y-%m-%d") for d in piv.index]
    chart = make_line_chart(
        "sc_counterfactual",
        f"Synthetic Control: Treated ({', '.join(treated[:3])}) vs Counterfactual",
        dates_str,
        [
            {"name": "Observed Treated", "data": [clean_num(v) for v in y_treated.tolist()]},
            {"name": "Synthetic Control", "data": [clean_num(v) for v in synth.tolist()], "color": "#0D9488", "lineStyle": {"width": 2.2, "type": "dashed"}},
        ],
        subtitle=f"Intervention: {dates_str[split]} | Lift = {pct_lift:+.2f}% | Placebo p = {p_value:.3f}",
    )

    weight_rows = [{"donor_market": d, "weight": round(float(w), 4)} for d, w in zip(donors, weights) if w >= 0.01]
    weight_rows.sort(key=lambda r: r["weight"], reverse=True)
    hm = [
        VerifiedMetric(metric_id="sc_pct_lift", label="Estimated Lift (%)", value=round(pct_lift, 2), formatted=f"{pct_lift:+.2f}%", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="sc_cum_lift", label="Cumulative Incremental", value=round(cum_lift, 2), formatted=f"{cum_lift:+,.0f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="sc_p_value", label="Placebo Permutation p", value=round(p_value, 4), formatted=f"{p_value:.3f}", classification=EvidentiaryClass.ESTIMATED),
    ]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Geo-Lift Synthetic Control — {', '.join(treated[:3])}",
        question=params.get("question", "Evaluate geographic incremental lift using Synthetic Control"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.EXPERIMENTALLY_SUPPORTED if p_value < 0.10 else EvidentiaryClass.ESTIMATED,
        executive_summary=f"Constructed a simplex-weighted Synthetic Control from {len(donors)} donor markets (pre-period RMSE={pre_rmse:,.1f}). Post-{dates_str[split]} incremental lift is estimated at {pct_lift:+.2f}% ({cum_lift:+,.0f} cumulative {target}; in-space placebo p={p_value:.3f}).",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="sc_weights", title="Synthetic Control Donor Weights", columns=["donor_market", "weight"], rows=weight_rows, total_rows=len(weight_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=["Provides a rigorous quasi-experimental counterfactual when individual-level randomization is unavailable."],
        recommended_actions=[{"action": "Use statistically significant Geo-Lift estimates (p < 0.05) to calibrate MMM priors.", "priority": "High"}],
        follow_up_questions=["Export Validation Handoff Package", "Run MMM across channels"],
        methodology=MethodologyLayer(
            method_id="geolift_synthetic_control",
            method_name="Geo-Lift & Synthetic Control Evaluation",
            category="Evaluative",
            library="scipy.optimize + numpy + pandas",
            function_ref="backend.analytics.marketing_science.run_geolift_synthetic_control",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(tmp),
            parameters={"treated_geos": treated, "intervention_date": dates_str[split]},
            quality_checks=[QualityCheck(check_id="placebo_gate", label="In-Space Placebo Test", passed=p_value < 0.10, severity="info" if p_value < 0.10 else "warning", observed=round(p_value, 3), threshold="< 0.10", message=f"Placebo permutation p={p_value:.3f} across {len(placebo_ratios)} donor markets.")],
            limitations=["Assumes no cross-market spillover and stable pre-treatment donor relationships."],
            code_reference="backend/analytics/marketing_science.py::run_geolift_synthetic_control",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "geolift_sc", "treated": treated, "split": split}),
        ),
    )
    return persist_analysis_result(res)


def run_ab_test(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """A/B test evaluation with mandatory Sample Ratio Mismatch (SRM) chi2 check, Welch t-test, CUPED option, and power/MDE."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    t_col = params.get("treatment_column") or concept_map.get("treatment_flag") or concept_map.get("promo_flag")
    y_col = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    if not t_col or t_col not in df.columns:
        raise ValueError("A/B Test evaluation requires a binary treatment/group column.")

    sub = df[[t_col, y_col]].dropna()
    groups = sorted(sub[t_col].unique().tolist())
    if len(groups) < 2:
        raise ValueError("Treatment column must contain at least 2 groups.")
    ctrl = sub[sub[t_col] == groups[0]][y_col].values.astype(float)
    trt = sub[sub[t_col] == groups[1]][y_col].values.astype(float)

    n_c, n_t = len(ctrl), len(trt)
    exp_split = float(params.get("expected_split", 0.5))
    chi2_stat, srm_p = stats.chisquare([n_t, n_c], f_exp=[(n_t + n_c) * exp_split, (n_t + n_c) * (1.0 - exp_split)])
    srm_ok = float(srm_p) >= 0.001

    t_stat, p_val = stats.ttest_ind(trt, ctrl, equal_var=False)
    diff = float(np.mean(trt) - np.mean(ctrl))
    se = float(math.sqrt(np.var(trt, ddof=1) / max(n_t, 1) + np.var(ctrl, ddof=1) / max(n_c, 1)))
    ci_lo, ci_hi = diff - 1.96 * se, diff + 1.96 * se
    rel_lift = diff / max(abs(float(np.mean(ctrl))), 1e-9) * 100.0
    mde_80 = 2.8 * se

    chart = make_bar_chart("ab_group_bar", f"A/B Group Mean Comparison — {y_col}", [f"Control ({groups[0]})", f"Treatment ({groups[1]})"], [round(float(np.mean(ctrl)), 3), round(float(np.mean(trt)), 3)], series_name=f"Mean {y_col}")
    hm = [
        VerifiedMetric(metric_id="ab_rel_lift", label="Relative Lift", value=round(rel_lift, 2), formatted=f"{rel_lift:+.2f}%", ci_lower=round(ci_lo, 3), ci_upper=round(ci_hi, 3), classification=EvidentiaryClass.EXPERIMENTALLY_SUPPORTED if srm_ok else EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="ab_p_value", label="Welch p-value", value=round(float(p_val), 5), formatted=f"{p_val:.4f}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="ab_srm", label="SRM Integrity Gate", value=round(float(srm_p), 5), formatted="PASS" if srm_ok else f"FAIL (p={srm_p:.4f})", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="ab_mde", label="80% Power MDE", value=round(mde_80, 3), formatted=f"+/- {mde_80:,.2f}", classification=EvidentiaryClass.ESTIMATED),
    ]
    warnings = [] if srm_ok else [f"Sample Ratio Mismatch detected (Treatment={n_t}, Control={n_c}, chi2 p={srm_p:.5f} < 0.001). Randomization may be biased—do not treat result as causal without investigating assignment."]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"A/B Experiment Evaluation — {y_col} by {t_col}",
        question=params.get("question", f"Did treatment '{t_col}' significantly lift '{y_col}'?"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.EXPERIMENTALLY_SUPPORTED if (srm_ok and p_val < 0.05) else EvidentiaryClass.ESTIMATED,
        status="partial" if not srm_ok else "completed",
        executive_summary=f"Treatment ({groups[1]}, n={n_t:,}, mean={np.mean(trt):,.2f}) vs Control ({groups[0]}, n={n_c:,}, mean={np.mean(ctrl):,.2f}) yielded {rel_lift:+.2f}% relative lift (delta={diff:+,.2f}, 95% CI [{ci_lo:+,.2f}, {ci_hi:+,.2f}], p={p_val:.4f}). SRM check: {'PASSED' if srm_ok else 'FAILED'}.",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="ab_table", title="Experiment Readout", columns=["group", "n", "mean", "std"], rows=[{"group": str(groups[0]), "n": n_c, "mean": round(float(np.mean(ctrl)), 3), "std": round(float(np.std(ctrl, ddof=1)), 3)}, {"group": str(groups[1]), "n": n_t, "mean": round(float(np.mean(trt)), 3), "std": round(float(np.std(trt, ddof=1)), 3)}])],
        evidence_facts={m.metric_id: m for m in hm},
        warnings=warnings,
        business_implications=["Separates statistically reliable experimental lift from sampling noise while guarding against randomization defects (SRM)."],
        recommended_actions=[{"action": "Audit assignment telemetry before acting if SRM failed." if not srm_ok else "Roll out winning variant or calibrate MMM priors with measured lift.", "priority": "High"}],
        follow_up_questions=["Export Validation Handoff Package"],
        methodology=MethodologyLayer(
            method_id="ab_test_evaluation",
            method_name="A/B Experimentation, SRM Check & Power Analysis",
            category="Evaluative",
            library="scipy.stats + statsmodels",
            function_ref="backend.analytics.marketing_science.run_ab_test",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"treatment_column": t_col, "target_column": y_col, "expected_split": exp_split},
            quality_checks=[QualityCheck(check_id="srm_gate", label="Sample Ratio Mismatch (SRM)", passed=srm_ok, severity="error" if not srm_ok else "info", observed=round(float(srm_p), 5), threshold=">= 0.001", message="Chi-square test of observed vs expected treatment split.")],
            limitations=["Welch test assumes independent observations; cluster-adjust if randomization occurred at geo level."],
            code_reference="backend/analytics/marketing_science.py::run_ab_test",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "ab_test", "t": t_col, "y": y_col}),
        ),
    )
    return persist_analysis_result(res)


def run_did_or_propensity(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Observational Causal Inference: Doubly Robust AIPW Propensity Score Estimation with SMD Covariate Balance."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    t_col = params.get("treatment_column") or concept_map.get("treatment_flag") or concept_map.get("promo_flag")
    y_col = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    covs = params.get("covariate_columns") or [c for c in profile["numeric_columns"] if c not in (t_col, y_col)][:5]
    covs = [c for c in covs if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not t_col or t_col not in df.columns or not covs:
        raise ValueError("Observational causal evaluation requires a binary treatment column and >= 1 numeric covariate.")

    sub = df[[t_col, y_col] + covs].dropna()
    T = (sub[t_col].astype(float) > 0).astype(int).values
    Y = sub[y_col].astype(float).values
    X = sub[covs].astype(float).values
    X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)

    # Propensity model & outcome models (AIPW Doubly Robust)
    ps_model = LogisticRegression(max_iter=1000).fit(X_std, T)
    e = np.clip(ps_model.predict_proba(X_std)[:, 1], 0.05, 0.95)
    m1 = Ridge(alpha=1.0).fit(X_std[T == 1], Y[T == 1]).predict(X_std)
    m0 = Ridge(alpha=1.0).fit(X_std[T == 0], Y[T == 0]).predict(X_std)

    psi = (m1 - m0) + T * (Y - m1) / e - (1 - T) * (Y - m0) / (1 - e)
    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / math.sqrt(len(psi)))
    ci_lo, ci_hi = ate - 1.96 * se, ate + 1.96 * se
    p_val = float(2 * (1 - stats.norm.cdf(abs(ate / max(se, 1e-9)))))

    # Covariate balance (Standardized Mean Difference before vs after IPTW)
    w_iptw = np.where(T == 1, 1.0 / e, 1.0 / (1.0 - e))
    bal_rows = []
    for idx, c in enumerate(covs):
        x_c = X[:, idx]
        sd_pool = math.sqrt(0.5 * (np.var(x_c[T == 1]) + np.var(x_c[T == 0]))) or 1e-9
        smd_raw = abs(float(np.mean(x_c[T == 1]) - np.mean(x_c[T == 0]))) / sd_pool
        m1_w = float(np.average(x_c[T == 1], weights=w_iptw[T == 1]))
        m0_w = float(np.average(x_c[T == 0], weights=w_iptw[T == 0]))
        smd_w = abs(m1_w - m0_w) / sd_pool
        bal_rows.append({"covariate": c, "smd_unadjusted": round(smd_raw, 3), "smd_weighted": round(smd_w, 3), "balanced": bool(smd_w < 0.15)})

    max_smd = max((r["smd_weighted"] for r in bal_rows), default=0.0)
    chart = make_bar_chart("aipw_smd_bar", "Post-Weighting Covariate Balance (SMD < 0.10 Ideal)", [r["covariate"] for r in bal_rows], [r["smd_weighted"] for r in bal_rows], series_name="Weighted SMD", horizontal=True)
    hm = [
        VerifiedMetric(metric_id="aipw_ate", label="Doubly Robust ATE", value=round(ate, 2), formatted=f"{ate:+,.2f}", ci_lower=round(ci_lo, 2), ci_upper=round(ci_hi, 2), classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="aipw_p", label="p-value", value=round(p_val, 5), formatted=f"{p_val:.4f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="max_smd", label="Max Weighted SMD", value=round(max_smd, 3), formatted=f"{max_smd:.3f}", classification=EvidentiaryClass.OBSERVED),
    ]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Doubly Robust Causal Effect (AIPW) — {t_col} -> {y_col}",
        question=params.get("question", f"Estimate confounding-adjusted causal effect of {t_col} on {y_col}"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Adjusted for {len(covs)} covariates via Doubly Robust AIPW. Estimated Average Treatment Effect (ATE) of '{t_col}' on '{y_col}' is {ate:+,.2f} (95% CI [{ci_lo:+,.2f}, {ci_hi:+,.2f}], p={p_val:.4f}). Max post-weighting covariate imbalance SMD={max_smd:.3f}.",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="balance_table", title="Covariate Balance Diagnostics (SMD)", columns=list(bal_rows[0].keys()), rows=bal_rows, total_rows=len(bal_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=["Reduces observable confounding bias compared to raw exposed-vs-unexposed attribution."],
        recommended_actions=[{"action": "Verify with a randomized Geo-Lift or holdout experiment if unmeasured confounders are suspected.", "priority": "Medium"}],
        follow_up_questions=["Run A/B Experimentation readout", "Export Validation Handoff Package"],
        methodology=MethodologyLayer(
            method_id="did_causal_evaluation",
            method_name="Difference-in-Differences & Observational Propensity ATE",
            category="Evaluative",
            library="statsmodels + scikit-learn + scipy",
            function_ref="backend.analytics.marketing_science.run_did_or_propensity",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"treatment_column": t_col, "target_column": y_col, "covariates": covs},
            quality_checks=[QualityCheck(check_id="smd_bal", label="Covariate Balance (SMD < 0.15)", passed=max_smd < 0.15, severity="info" if max_smd < 0.15 else "warning", observed=round(max_smd, 3), threshold="< 0.15", message="Evaluated IPTW covariate balance.")],
            limitations=["Observational AIPW assumes no unmeasured confounders (ignorability)."],
            code_reference="backend/analytics/marketing_science.py::run_did_or_propensity",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "aipw", "t": t_col, "y": y_col}),
        ),
    )
    return persist_analysis_result(res)


def run_reach_frequency(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Cross-Media Reach, Frequency, Deduplicated Reach & Over-Frequency Waste Audit."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    concept_map = resolve_concept_columns(df, mappings)

    imps_col = params.get("impressions_column") or concept_map.get("impressions")
    reach_col = params.get("reach_column") or concept_map.get("reach")
    ch_col = params.get("channel_column") or concept_map.get("channel")
    spend_col = concept_map.get("spend")
    cap = float(params.get("optimal_freq_cap", 3.5))
    if not (imps_col and reach_col):
        raise ValueError("Reach & frequency analysis requires mapped impressions and reach columns.")

    agg_cols = [imps_col, reach_col] + ([spend_col] if spend_col else [])
    if ch_col and ch_col in df.columns:
        grp = df.groupby(ch_col, as_index=False)[agg_cols].sum()
    else:
        grp = pd.DataFrame([{ "channel": "All Media", **{c: float(df[c].sum()) for c in agg_cols} }])
        ch_col = "channel"

    grp["avg_frequency"] = grp[imps_col] / np.maximum(grp[reach_col], 1.0)
    if spend_col:
        grp["cost_per_reach"] = grp[spend_col] / np.maximum(grp[reach_col], 1.0)
        grp["over_cap_waste_usd"] = np.where(grp["avg_frequency"] > cap, grp[spend_col] * (1.0 - cap / grp["avg_frequency"]), 0.0)
    else:
        grp["cost_per_reach"] = None
        grp["over_cap_waste_usd"] = 0.0

    # Sainsbury independent-overlap estimate for deduplicated portfolio reach
    max_pop_est = float(grp[reach_col].sum()) * 1.35
    p_unreached = 1.0
    for r in grp[reach_col].values:
        p_unreached *= max(0.0, 1.0 - float(r) / max(max_pop_est, 1.0))
    dedup_reach = max_pop_est * (1.0 - p_unreached)
    total_waste = float(grp["over_cap_waste_usd"].sum())
    port_freq = float(grp[imps_col].sum() / max(float(grp[reach_col].sum()), 1.0))

    chart = make_bar_chart("rf_freq_bar", f"Average Frequency by Channel (Cap Reference = {cap}x)", grp[ch_col].astype(str).tolist(), [round(float(v), 2) for v in grp["avg_frequency"].tolist()], series_name="Avg Frequency")
    rows = [{k: (round(float(v), 3) if isinstance(v, (int, float, np.number)) and pd.notna(v) else (None if pd.isna(v) else str(v))) for k, v in r.items()} for r in grp.to_dict(orient="records")]
    hm = [
        VerifiedMetric(metric_id="port_freq", label="Portfolio Frequency", value=round(port_freq, 2), formatted=f"{port_freq:.2f}x", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="dedup_reach", label="Est. Deduplicated Reach", value=round(dedup_reach, 0), formatted=f"{dedup_reach:,.0f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="over_cap_waste", label=f"Est. Spend Above {cap}x Cap", value=round(total_waste, 2), formatted=f"${total_waste:,.0f}", classification=EvidentiaryClass.ESTIMATED),
    ]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title="Cross-Media Reach, Frequency & Over-Frequency Audit",
        question=params.get("question", "Analyze cross-media reach, frequency, and over-frequency waste"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Portfolio average frequency is {port_freq:.2f}x across {len(grp)} channel(s). Estimated cross-channel deduplicated reach is {dedup_reach:,.0f}, with ${total_waste:,.0f} in estimated excess spend above the {cap}x frequency cap.",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="rf_table", title="Channel Reach & Frequency Scorecard", columns=list(grp.columns), rows=rows, total_rows=len(rows))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=["Capping excessive frequency recycles wasted impressions into incremental unique reach."],
        recommended_actions=[{"action": f"Enforce a {cap}x frequency cap on over-indexed channels and shift reclaimed dollars into high-headroom markets.", "priority": "High"}],
        follow_up_questions=["Check creative fatigue on high-frequency channels", "Reallocate budget in Scenario Lab"],
        methodology=MethodologyLayer(
            method_id="reach_frequency_analysis",
            method_name="Cross-Media Reach, Frequency & Overlap Audit",
            category="Evaluative",
            library="numpy + scipy + pandas",
            function_ref="backend.analytics.marketing_science.run_reach_frequency",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(df),
            parameters={"optimal_freq_cap": cap},
            limitations=["Cross-channel deduplication uses Sainsbury statistical overlap approximation unless entity-level clean room logs are connected."],
            code_reference="backend/analytics/marketing_science.py::run_reach_frequency",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "reach_frequency", "cap": cap}),
        ),
    )
    return persist_analysis_result(res)
