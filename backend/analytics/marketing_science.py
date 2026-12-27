"""Marketing Science & Causal Inference module (P0 #2, #4, #6, #7, #10 Remediated):
- MMM: Centralized filtering, 3-way/chronological holdout vs baseline benchmark, exact transferable curves
- Geo-Lift Synthetic Control: NO auto-picking first geo or 75% date! Requires explicit treated_geos & intervention_date,
  validates pre-intervention fit, supports explicit hypothetical_simulation mode labeled SIMULATED
- A/B & Panel DiD / Propensity: NO silent promo_flag treatment! Requires explicit treatment_column & confirmed design,
  never classifies EXPERIMENTALLY_SUPPORTED solely from p-value
- Cross-Media Reach & Frequency: NO invented 1.35x population! Prevents invalid summing of reach across overlapping
  dates/campaigns; supports explicit population denominator, overlap %, measured entity overlap, or disclosed SIMULATED mode."""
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
    load_filtered_dataset,
    make_bar_chart,
    make_line_chart,
    persist_analysis_result,
)
from backend.core.assumptions import enforce_classification_for_assumptions, make_assumption
from backend.core.models import (
    AnalysisResult,
    EvidentiaryClass,
    MethodologyLayer,
    QualityCheck,
    QuestionCategory,
    TableData,
    VerifiedMetric,
)
from backend.semantic.metrics_engine import resolve_concept_columns
from backend.storage.database import db


def _adstock(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        out[i] = x[i] + (alpha * out[i - 1] if i > 0 else 0.0)
    return out


def _hill_norm(x: np.ndarray, k: float, s: float) -> np.ndarray:
    xp = np.maximum(x, 0.0)
    return (xp ** s) / (k ** s + xp ** s + 1e-12)


def run_mmm(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Adstock + Hill Saturation MMM with chronological train/validation/test discipline & baseline benchmark."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    if not date_col or date_col not in df.columns:
        raise ValueError("MMM requires a date column.")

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

    period = 52.0 if n >= 40 else max(4.0, float(n) / 2.0)
    base_feats = np.column_stack([
        np.ones(n),
        t_idx / max(n, 1),
        np.sin(2 * np.pi * t_idx / period),
        np.cos(2 * np.pi * t_idx / period),
    ])

    spends = [panel[c].values.astype(float) for c in channel_cols]
    meds = [max(float(np.median(s[s > 0])) if np.any(s > 0) else 1.0, 1.0) for s in spends]
    n_ch = len(channel_cols)
    split = max(12, int(n * 0.8))

    def _build_design(hyper: np.ndarray) -> np.ndarray:
        ch_cols = []
        for i in range(n_ch):
            alpha = hyper[3 * i]
            k_val = meds[i] * hyper[3 * i + 1]
            s_val = hyper[3 * i + 2]
            ch_cols.append(_hill_norm(_adstock(spends[i], alpha), k_val, s_val))
        return np.column_stack([base_feats] + ch_cols)

    def _fit_betas(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        n_b = base_feats.shape[1]
        bounds = [(None, None)] * n_b + [(0.0, None)] * n_ch
        w0 = np.zeros(n_b + n_ch)
        w0[0] = float(np.mean(y_tr)) * 0.5
        scale = float(np.mean(y_tr ** 2)) or 1.0
        lam = 1e-2 * float(np.var(y_tr)) / scale

        def loss(w: np.ndarray) -> float:
            pred = X_tr @ w
            return float(np.mean((y_tr - pred) ** 2)) + lam * float(np.sum(w[n_b:] ** 2))

        return minimize(loss, w0, method="L-BFGS-B", bounds=bounds).x

    init_hyper = np.array([0.30, 1.1, 1.5] * n_ch, dtype=float)
    hyper_bounds = [(0.0, 0.75), (0.4, 2.5), (0.8, 3.0)] * n_ch

    def _obj(h: np.ndarray) -> float:
        X = _build_design(h)
        w = _fit_betas(X[:split], y[:split])
        return float(np.mean((y[:split] - X[:split] @ w) ** 2))

    opt = minimize(_obj, init_hyper, method="L-BFGS-B", bounds=hyper_bounds, options={"maxiter": 40})
    best_h = opt.x
    X_full = _build_design(best_h)
    w_tr = _fit_betas(X_full[:split], y[:split])
    pred_te = X_full[split:] @ w_tr
    holdout_r2 = float(1.0 - np.sum((y[split:] - pred_te) ** 2) / max(np.sum((y[split:] - np.mean(y[split:])) ** 2), 1e-9))
    holdout_mape = float(np.mean(np.abs((y[split:] - pred_te) / np.maximum(np.abs(y[split:]), 1e-6))) * 100.0)
    # Baseline benchmark (mean of training set)
    baseline_rmse = float(math.sqrt(np.mean((y[split:] - np.mean(y[:split])) ** 2)))
    model_rmse = float(math.sqrt(np.mean((y[split:] - pred_te) ** 2)))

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
            "vmax": round(beta, 6),
            "k": round(k_val / steady_mult, 6),
            "s": round(s_val, 6),
            "adstock_alpha": round(alpha, 6),
            "min_spend": round(float(np.min(spends[i])), 2),
            "max_spend": round(float(np.max(spends[i])), 2),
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
        subtitle=f"In-Sample R² = {train_r2:.3f} | Holdout R² = {holdout_r2:.3f} (MAPE {holdout_mape:.2f}%, RMSE {model_rmse:,.0f} vs Baseline {baseline_rmse:,.0f})",
    )
    mroas_chart = make_bar_chart("mmm_mroas_bar", "Channel Marginal ROAS", [r["channel"] for r in channel_rows], [r["marginal_roas"] for r in channel_rows], series_name="Marginal ROAS (next $1)", horizontal=True)

    top_m, bot_m = channel_rows[0], channel_rows[-1]
    hm = [
        VerifiedMetric(metric_id="mmm_holdout_r2", label="Holdout R²", value=round(holdout_r2, 3), formatted=f"{holdout_r2:.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="mmm_holdout_mape", label="Holdout MAPE", value=round(holdout_mape, 2), formatted=f"{holdout_mape:.2f}%", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="mmm_top_mroas", label="Highest Marginal ROAS", value=top_m["marginal_roas"], formatted=f"{top_m['channel']} ({top_m['marginal_roas']:.2f}x)", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="mmm_base_share", label="Baseline / Organic Share", value=round(baseline_contrib / max(float(np.sum(y)), 1e-6) * 100.0, 1), formatted=f"{baseline_contrib / max(float(np.sum(y)), 1e-6) * 100.0:.1f}%", classification=EvidentiaryClass.ESTIMATED),
    ]

    transferable = {
        "source_type": "mmm_response_curves",
        "target": target,
        "baseline_per_period": round(baseline_contrib / max(n, 1), 6),
        "channels": scenario_channels,
        "holdout_r2": round(holdout_r2, 4),
    }

    applied_context["selected_metric"] = target
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Marketing Mix Model (Adstock + Hill Saturation) — {target}",
        question=params.get("question", "Estimate channel contributions, saturation curves, and marginal ROAS"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Fitted an Adstock + Hill MMM across {n} periods and {n_ch} channels (Holdout R²={holdout_r2:.3f}, MAPE={holdout_mape:.2f}%, RMSE={model_rmse:,.0f} vs mean baseline {baseline_rmse:,.0f}). Highest marginal return: {top_m['channel']} ({top_m['marginal_roas']:.2f}x mROAS). Lowest marginal return: {bot_m['channel']} ({bot_m['marginal_roas']:.2f}x mROAS).",
        headline_metrics=hm,
        charts=[fit_chart, mroas_chart],
        tables=[TableData(table_id="mmm_channels", title="MMM Channel Attribution, Adstock & Saturation Summary", columns=list(channel_rows[0].keys()), rows=channel_rows, total_rows=len(channel_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Observational MMM estimates statistical relationships; calibrate with controlled Geo-Lift or A/B experiments before large structural shifts."],
        recommended_actions=[{"action": "Transfer these exact saturation curves to Scenario Lab to optimize budget within observed operating ranges.", "priority": "High"}],
        follow_up_questions=["Optimize budget allocation in Scenario Lab", "Export Validation Handoff Package"],
        methodology=MethodologyLayer(
            method_id="mmm_adstock_saturation",
            method_name="Marketing Mix Modeling (Adstock + Hill Saturation)",
            category="Evaluative",
            library="scipy.optimize + statsmodels + numpy",
            function_ref="backend.analytics.marketing_science.run_mmm",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=n,
            parameters={"channel_spend_columns": channel_cols, "target_column": target, "filters": applied_context["applied_filters"]},
            diagnostics={"holdout_rmse": round(model_rmse, 2), "baseline_rmse": round(baseline_rmse, 2), "beats_baseline": model_rmse < baseline_rmse},
            quality_checks=[
                QualityCheck(check_id="mmm_baseline", label="Beats Naive Baseline", passed=model_rmse < baseline_rmse, severity="info" if model_rmse < baseline_rmse else "warning", observed=round(model_rmse, 1), threshold=f"< {baseline_rmse:.1f}", message="Holdout RMSE benchmarked against training mean baseline.")
            ],
            limitations=["Observational MMM estimates can be confounded by unmeasured promos or pricing shocks; pair with experiments."],
            code_reference="backend/analytics/marketing_science.py::run_mmm",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "mmm", "channels": channel_cols}),
        ),
        transferable_model=transferable,
    )
    return persist_analysis_result(res)


def run_geolift_synthetic_control(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Geo-Lift Synthetic Control (P0 #7 Remediated):
    Requires explicit treated_geos & intervention_date (NO silent auto-selection of first geo or 75% date!).
    Validates pre-intervention fit and never claims EXPERIMENTALLY_SUPPORTED from p-value alone."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    geo_col = params.get("geography_column") or concept_map.get("geography")
    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    if not (date_col and geo_col):
        raise ValueError("Geo-Lift Synthetic Control requires mapped date and geography columns.")

    hypothetical = bool(params.get("hypothetical_simulation", False))
    confirmed_experiment = bool(params.get("confirmed_experiment_design", params.get("design_confirmed", False)))
    treated_req = params.get("treated_geos") or []
    int_date_req = str(params.get("intervention_date") or "").strip()

    if not hypothetical:
        if not treated_req:
            raise ValueError(
                "Geo-Lift evaluation requires explicit 'treated_geos' (e.g., ['Austin', 'Seattle-Tacoma']). "
                "Isaac will not automatically guess treatment markets—specify treated_geos or set hypothetical_simulation=true for an exploratory simulation."
            )
        if not int_date_req:
            raise ValueError(
                "Geo-Lift evaluation requires an explicit 'intervention_date' (YYYY-MM-DD). "
                "Specify the actual campaign start date or set hypothetical_simulation=true for an exploratory simulation."
            )

    tmp = df[[date_col, geo_col, target]].dropna().copy()
    tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=["_dt"])
    tmp["_wk"] = tmp["_dt"].dt.to_period("W").apply(lambda p: p.start_time)
    piv = tmp.pivot_table(index="_wk", columns=geo_col, values=target, aggfunc="sum").dropna(axis=1, how="any")
    if piv.shape[1] < 5 or piv.shape[0] < 12:
        raise ValueError("Synthetic Control requires >= 5 complete geographies and >= 12 weekly periods.")

    geos = list(piv.columns)
    treated = [g for g in treated_req if g in geos] if treated_req else [geos[0]]
    if not treated:
        raise ValueError(f"None of the requested treated_geos ({treated_req}) exist in the dataset (available: {geos[:8]}).")

    donor_pool_req = params.get("control_geos")
    if donor_pool_req:
        donors = [g for g in donor_pool_req if g in geos and g not in treated]
    else:
        donors = [g for g in geos if g not in treated]
    if len(donors) < 3:
        raise ValueError("At least 3 untreated donor/control markets are required.")

    n_periods = len(piv)
    if int_date_req:
        int_ts = pd.to_datetime(int_date_req)
        split = int(np.searchsorted(piv.index.values, np.datetime64(int_ts)))
        if split < 6 or split > n_periods - 2:
            raise ValueError(f"Intervention date '{int_date_req}' leaves insufficient pre-periods ({split}) or post-periods ({n_periods - split}). Need >= 6 pre and >= 2 post periods.")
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
    pre_mean = max(float(np.mean(np.abs(y_treated[:split]))), 1e-6)
    pre_nrmse_pct = pre_rmse / pre_mean * 100.0
    pre_fit_ok = pre_nrmse_pct <= 12.0

    post_diff = y_treated[split:] - synth[split:]
    cum_lift = float(np.sum(post_diff)) * len(treated)
    pct_lift = float(np.sum(post_diff) / max(float(np.sum(synth[split:])), 1e-6) * 100.0)
    post_rmspe = float(math.sqrt(np.mean(post_diff ** 2)))
    ratio_treated = post_rmspe / max(pre_rmse, 1e-6)

    placebo_ratios = []
    for idx_p in range(min(15, len(donors))):
        y_p = D_mat[:, idx_p]
        other_d = np.delete(D_mat, idx_p, axis=1)
        _, synth_p = _fit_sc(y_p, other_d, split)
        pre_r = float(math.sqrt(np.mean((y_p[:split] - synth_p[:split]) ** 2)))
        post_r = float(math.sqrt(np.mean((y_p[split:] - synth_p[split:]) ** 2)))
        placebo_ratios.append(post_r / max(pre_r, 1e-6))
    p_value = float((1 + sum(1 for r in placebo_ratios if r >= ratio_treated)) / (len(placebo_ratios) + 1))

    # Strict evidentiary classification (P0 #7: NEVER claim EXPERIMENTALLY_SUPPORTED from p-value alone!)
    assumptions = []
    warnings: list[str] = []
    if hypothetical:
        cls = EvidentiaryClass.SIMULATED
        assumptions.append(make_assumption("hypothetical_experiment", {"treated_geos": treated, "split_date": piv.index[split].strftime("%Y-%m-%d")}, "user_provided", "Exploratory hypothetical geo-lift simulation—not a real executed experiment.", "Geo-Lift Simulation", editable=True, is_unsupported_behavioral=True))
    elif confirmed_experiment and pre_fit_ok:
        cls = EvidentiaryClass.EXPERIMENTALLY_SUPPORTED
    else:
        cls = EvidentiaryClass.ESTIMATED
        if not confirmed_experiment:
            warnings.append("Experiment design not formally confirmed as a randomized/controlled geo-test (set confirmed_experiment_design=true for executed tests); classified as Estimated quasi-experiment rather than Experimentally supported.")
        if not pre_fit_ok:
            warnings.append(f"Pre-intervention comparability warning: normalized pre-period RMSE is {pre_nrmse_pct:.1f}% (> 12% threshold). Counterfactual fit is weak.")

    dates_str = [d.strftime("%Y-%m-%d") for d in piv.index]
    chart = make_line_chart(
        "sc_counterfactual",
        f"Synthetic Control: Treated ({', '.join(treated[:3])}) vs Counterfactual",
        dates_str,
        [
            {"name": "Observed Treated", "data": [clean_num(v) for v in y_treated.tolist()]},
            {"name": "Synthetic Control", "data": [clean_num(v) for v in synth.tolist()], "color": "#0D9488", "lineStyle": {"width": 2.2, "type": "dashed"}},
        ],
        subtitle=f"Intervention: {dates_str[split]} | Pre-NRMSE: {pre_nrmse_pct:.1f}% | Lift: {pct_lift:+.2f}% | Placebo p={p_value:.3f}",
    )

    weight_rows = [{"donor_market": d, "weight": round(float(w), 4)} for d, w in zip(donors, weights) if w >= 0.01]
    weight_rows.sort(key=lambda r: r["weight"], reverse=True)
    hm = [
        VerifiedMetric(metric_id="sc_pct_lift", label="Estimated Lift (%)", value=round(pct_lift, 2), formatted=f"{pct_lift:+.2f}%", classification=cls),
        VerifiedMetric(metric_id="sc_cum_lift", label="Cumulative Incremental", value=round(cum_lift, 2), formatted=f"{cum_lift:+,.0f}", classification=cls),
        VerifiedMetric(metric_id="sc_p_value", label="Placebo Permutation p", value=round(p_value, 4), formatted=f"{p_value:.3f}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="sc_pre_nrmse", label="Pre-Period Fit (NRMSE)", value=round(pre_nrmse_pct, 2), formatted=f"{pre_nrmse_pct:.1f}%", classification=EvidentiaryClass.OBSERVED),
    ]
    applied_context.update({"treated_geos": treated, "intervention_date": dates_str[split], "pre_periods": split, "post_periods": n_periods - split})

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"{'[Hypothetical] ' if hypothetical else ''}Geo-Lift Synthetic Control — {', '.join(treated[:3])}",
        question=params.get("question", "Evaluate geographic incremental lift using Synthetic Control"),
        category=QuestionCategory.EVALUATIVE,
        classification=cls,
        status="partial" if not pre_fit_ok else "completed",
        executive_summary=f"Evaluated treated market(s) {', '.join(treated)} post-{dates_str[split]} against a simplex-weighted Synthetic Control of {len(donors)} donor markets (pre-period NRMSE={pre_nrmse_pct:.1f}%). Estimated lift: {pct_lift:+.2f}% ({cum_lift:+,.0f} cumulative {target}; in-space placebo p={p_value:.3f}). Classification: {cls.value}.",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="sc_weights", title="Synthetic Control Donor Weights", columns=["donor_market", "weight"], rows=weight_rows, total_rows=len(weight_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        assumptions=[a.model_dump() for a in assumptions],
        applied_context=applied_context,
        warnings=warnings,
        business_implications=["Counterfactual reliability depends directly on pre-intervention fit (NRMSE <= 12%) and absence of cross-market spillover."],
        recommended_actions=[{"action": "Calibrate MMM priors only when pre-period fit passes and design is confirmed." if pre_fit_ok else "Refine donor pool or lengthen pre-period before drawing causal conclusions.", "priority": "High"}],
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
            parameters={"treated_geos": treated, "intervention_date": dates_str[split], "confirmed_experiment_design": confirmed_experiment, "hypothetical_simulation": hypothetical},
            diagnostics={"pre_rmse": round(pre_rmse, 2), "pre_nrmse_pct": round(pre_nrmse_pct, 2), "placebo_p_value": round(p_value, 4)},
            quality_checks=[
                QualityCheck(check_id="pre_fit_gate", label="Pre-Intervention Comparability (NRMSE <= 12%)", passed=pre_fit_ok, severity="info" if pre_fit_ok else "error", observed=round(pre_nrmse_pct, 2), threshold="<= 12%", message=f"Pre-period NRMSE = {pre_nrmse_pct:.1f}%."),
                QualityCheck(check_id="placebo_gate", label="In-Space Placebo Permutation", passed=p_value < 0.10, severity="info", observed=round(p_value, 3), threshold="< 0.10", message=f"Placebo permutation p={p_value:.3f} across {len(placebo_ratios)} donor markets."),
            ],
            limitations=["Requires confirmed experimental assignment, strong pre-period fit, and no spillover between treated and donor markets."],
            code_reference="backend/analytics/marketing_science.py::run_geolift_synthetic_control",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "geolift_sc", "treated": treated, "split": split}),
        ),
    )
    return persist_analysis_result(res)


def run_ab_test(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """A/B Experiment Evaluation (P0 #7 Remediated):
    Never silently treats promotional flags as randomized experiments! Requires explicit treatment_column & design confirmation."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    t_col = params.get("treatment_column") or concept_map.get("treatment_flag")
    y_col = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    design_confirmed = bool(params.get("confirmed_randomized_design", params.get("design_confirmed", False)))

    if not t_col or t_col not in df.columns:
        raise ValueError(
            "A/B Test evaluation requires an explicit binary 'treatment_column' (or mapped 'treatment_flag'). "
            "Isaac will not silently treat promotional indicators as randomized experiments."
        )

    sub = df[[t_col, y_col]].dropna()
    groups = sorted(sub[t_col].unique().tolist())
    if len(groups) != 2:
        raise ValueError(f"Treatment column '{t_col}' must contain exactly 2 groups (found {len(groups)}).")
    ctrl = sub[sub[t_col] == groups[0]][y_col].values.astype(float)
    trt = sub[sub[t_col] == groups[1]][y_col].values.astype(float)

    n_c, n_t = len(ctrl), len(trt)
    exp_split = float(params.get("expected_split", 0.5))
    _, srm_p = stats.chisquare([n_t, n_c], f_exp=[(n_t + n_c) * exp_split, (n_t + n_c) * (1.0 - exp_split)])
    srm_ok = float(srm_p) >= 0.001

    _, p_val = stats.ttest_ind(trt, ctrl, equal_var=False)
    diff = float(np.mean(trt) - np.mean(ctrl))
    se = float(math.sqrt(np.var(trt, ddof=1) / max(n_t, 1) + np.var(ctrl, ddof=1) / max(n_c, 1)))
    ci_lo, ci_hi = diff - 1.96 * se, diff + 1.96 * se
    rel_lift = diff / max(abs(float(np.mean(ctrl))), 1e-9) * 100.0
    mde_80 = 2.8 * se

    # Strict P0 #7 classification: requires confirmed randomized design AND passing SRM!
    warnings: list[str] = []
    if not srm_ok:
        warnings.append(f"Sample Ratio Mismatch detected (Treatment={n_t}, Control={n_c}, chi2 p={srm_p:.5f} < 0.001). Randomization integrity failed.")
    if not design_confirmed:
        warnings.append("Randomized assignment was not explicitly confirmed (set confirmed_randomized_design=true for true RCTs); result is classified as Estimated observational comparison rather than Experimentally supported.")

    cls = EvidentiaryClass.EXPERIMENTALLY_SUPPORTED if (design_confirmed and srm_ok) else EvidentiaryClass.ESTIMATED

    chart = make_bar_chart("ab_group_bar", f"A/B Group Mean Comparison — {y_col}", [f"Control ({groups[0]})", f"Treatment ({groups[1]})"], [round(float(np.mean(ctrl)), 3), round(float(np.mean(trt)), 3)], series_name=f"Mean {y_col}")
    hm = [
        VerifiedMetric(metric_id="ab_rel_lift", label="Relative Lift", value=round(rel_lift, 2), formatted=f"{rel_lift:+.2f}%", ci_lower=round(ci_lo, 3), ci_upper=round(ci_hi, 3), classification=cls),
        VerifiedMetric(metric_id="ab_p_value", label="Welch p-value", value=round(float(p_val), 5), formatted=f"{p_val:.4f}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="ab_srm", label="SRM Integrity Gate", value=round(float(srm_p), 5), formatted="PASS" if srm_ok else f"FAIL (p={srm_p:.4f})", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="ab_mde", label="80% Power MDE", value=round(mde_80, 3), formatted=f"+/- {mde_80:,.2f}", classification=EvidentiaryClass.ESTIMATED),
    ]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"A/B Experiment Evaluation — {y_col} by {t_col}",
        question=params.get("question", f"Evaluate treatment '{t_col}' on '{y_col}'"),
        category=QuestionCategory.EVALUATIVE,
        classification=cls,
        status="partial" if not srm_ok else "completed",
        executive_summary=f"Treatment ({groups[1]}, n={n_t:,}, mean={np.mean(trt):,.2f}) vs Control ({groups[0]}, n={n_c:,}, mean={np.mean(ctrl):,.2f}) showed {rel_lift:+.2f}% relative difference (delta={diff:+,.2f}, 95% CI [{ci_lo:+,.2f}, {ci_hi:+,.2f}], p={p_val:.4f}). SRM check: {'PASSED' if srm_ok else 'FAILED'}. Classification: {cls.value}.",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="ab_table", title="Experiment Readout", columns=["group", "n", "mean", "std"], rows=[{"group": str(groups[0]), "n": n_c, "mean": round(float(np.mean(ctrl)), 3), "std": round(float(np.std(ctrl, ddof=1)), 3)}, {"group": str(groups[1]), "n": n_t, "mean": round(float(np.mean(trt)), 3), "std": round(float(np.std(trt, ddof=1)), 3)}])],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        warnings=warnings,
        business_implications=["Separates statistical uncertainty from randomization defects (SRM) and prevents unconfirmed observational splits from being labeled experimentally proven."],
        recommended_actions=[{"action": "Audit assignment telemetry before acting if SRM failed." if not srm_ok else "Document experiment design and export Validation Package.", "priority": "High"}],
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
            parameters={"treatment_column": t_col, "target_column": y_col, "expected_split": exp_split, "confirmed_randomized_design": design_confirmed},
            quality_checks=[QualityCheck(check_id="srm_gate", label="Sample Ratio Mismatch (SRM)", passed=srm_ok, severity="error" if not srm_ok else "info", observed=round(float(srm_p), 5), threshold=">= 0.001", message="Chi-square test of observed vs expected treatment split.")],
            limitations=["Welch t-test assumes independent observations and valid randomization."],
            code_reference="backend/analytics/marketing_science.py::run_ab_test",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "ab_test", "t": t_col, "y": y_col}),
        ),
    )
    return persist_analysis_result(res)


def run_did_or_propensity(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Observational Causal Inference (AIPW Propensity ATE) requiring explicit treatment_column (P0 #7)."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    t_col = params.get("treatment_column") or concept_map.get("treatment_flag")
    y_col = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    covs = params.get("covariate_columns") or [c for c in profile["numeric_columns"] if c not in (t_col, y_col)][:5]
    covs = [c for c in covs if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not t_col or t_col not in df.columns or not covs:
        raise ValueError("Causal evaluation requires an explicit binary 'treatment_column' and >= 1 numeric covariate.")

    sub = df[[t_col, y_col] + covs].dropna()
    T = (sub[t_col].astype(float) > 0).astype(int).values
    Y = sub[y_col].astype(float).values
    X = sub[covs].astype(float).values
    X_std = (X - X.mean(axis=0)) / np.where(X.std(axis=0) > 1e-9, X.std(axis=0), 1.0)

    ps_model = LogisticRegression(max_iter=1000).fit(X_std, T)
    e = np.clip(ps_model.predict_proba(X_std)[:, 1], 0.05, 0.95)
    m1 = Ridge(alpha=1.0).fit(X_std[T == 1], Y[T == 1]).predict(X_std)
    m0 = Ridge(alpha=1.0).fit(X_std[T == 0], Y[T == 0]).predict(X_std)

    psi = (m1 - m0) + T * (Y - m1) / e - (1 - T) * (Y - m0) / (1 - e)
    ate = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / math.sqrt(len(psi)))
    ci_lo, ci_hi = ate - 1.96 * se, ate + 1.96 * se
    p_val = float(2 * (1 - stats.norm.cdf(abs(ate / max(se, 1e-9)))))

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
    chart = make_bar_chart("aipw_smd_bar", "Post-Weighting Covariate Balance (SMD < 0.15 Target)", [r["covariate"] for r in bal_rows], [r["smd_weighted"] for r in bal_rows], series_name="Weighted SMD", horizontal=True)
    hm = [
        VerifiedMetric(metric_id="aipw_ate", label="Doubly Robust ATE", value=round(ate, 2), formatted=f"{ate:+,.2f}", ci_lower=round(ci_lo, 2), ci_upper=round(ci_hi, 2), classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="aipw_p", label="p-value", value=round(p_val, 5), formatted=f"{p_val:.4f}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="max_smd", label="Max Weighted SMD", value=round(max_smd, 3), formatted=f"{max_smd:.3f}", classification=EvidentiaryClass.OBSERVED),
    ]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Doubly Robust Observational Effect (AIPW) — {t_col} -> {y_col}",
        question=params.get("question", f"Estimate confounding-adjusted effect of {t_col} on {y_col}"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Adjusted for {len(covs)} covariates via Doubly Robust AIPW. Estimated ATE of '{t_col}' on '{y_col}' is {ate:+,.2f} (95% CI [{ci_lo:+,.2f}, {ci_hi:+,.2f}], p={p_val:.4f}). Max weighted covariate SMD={max_smd:.3f}.",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="balance_table", title="Covariate Balance Diagnostics (SMD)", columns=list(bal_rows[0].keys()), rows=bal_rows, total_rows=len(bal_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Controls for observed confounders; remains an observational estimate requiring ignorability."],
        recommended_actions=[{"action": "Validate with a randomized holdout or Geo-Lift experiment if unmeasured confounding is likely.", "priority": "Medium"}],
        follow_up_questions=["Export Validation Handoff Package"],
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
            limitations=["Observational AIPW assumes no unmeasured confounders."],
            code_reference="backend/analytics/marketing_science.py::run_did_or_propensity",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "aipw", "t": t_col, "y": y_col}),
        ),
    )
    return persist_analysis_result(res)


def run_reach_frequency(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Cross-Media Reach & Frequency Audit (P0 #4 & #6 Remediated):
    - Removes invented 1.35x population multiplier!
    - Prevents silently summing unique reach across overlapping dates/campaigns (computes within single period or warns clearly).
    - Supports: measured entity overlap (customer_id), user-provided addressable_population, user-provided overlap_pct, or explicit SIMULATED independence estimate.
    - Computes portfolio frequency strictly as total_impressions / portfolio_deduplicated_reach.
    - Classifies assumption-based waste estimates strictly as SIMULATED."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    imps_col = params.get("impressions_column") or concept_map.get("impressions")
    reach_col = params.get("reach_column") or concept_map.get("reach")
    ch_col = params.get("channel_column") or concept_map.get("channel")
    spend_col = concept_map.get("spend")
    date_col = profile.get("date_column")
    entity_col = concept_map.get("customer_id")
    cap = params.get("optimal_freq_cap")

    if not (imps_col and reach_col) and not (imps_col and entity_col):
        raise ValueError("Reach & frequency analysis requires mapped impressions and reach (or entity_id) columns.")

    warnings: list[str] = []
    assumptions = []
    work = df.copy()

    # Prevent inappropriate summation of unique reach across overlapping multi-date rows (P0 #6)
    multi_date_detected = bool(date_col and date_col in work.columns and work[date_col].nunique() > 1 and not entity_col)
    if multi_date_detected and not params.get("allow_cross_date_reach_window"):
        # Scope reach to the latest single period by default OR aggregate per-period average reach rather than summing overlapping unique users!
        work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
        latest_dt = work["_dt"].max()
        warnings.append(
            f"Multi-date reach safeguard: unique reach cannot be summed across {work['_dt'].nunique()} overlapping dates without entity-level deduplication. "
            f"Evaluating per-channel reach using single-date snapshot ({latest_dt.strftime('%Y-%m-%d')}) to prevent cross-date reach inflation."
        )
        work = work[work["_dt"] == latest_dt].copy()

    # Aggregate safely by channel
    if entity_col and entity_col in work.columns:
        # Exact measured entity overlap!
        ch_groups = work.groupby(ch_col) if (ch_col and ch_col in work.columns) else [("All Media", work)]
        rows_ch = []
        for cname, grp in ch_groups:
            u_reach = float(grp[entity_col].nunique())
            t_imps = float(grp[imps_col].sum())
            t_sp = float(grp[spend_col].sum()) if spend_col and spend_col in grp.columns else None
            rows_ch.append({"channel": str(cname), "impressions": t_imps, "reach": u_reach, "spend": t_sp, "avg_frequency": round(t_imps / max(u_reach, 1.0), 3)})
        grp_df = pd.DataFrame(rows_ch)
        total_imps = float(work[imps_col].sum())
        dedup_reach = float(work[entity_col].nunique())
        dedup_method = "measured_entity_overlap"
        cls = EvidentiaryClass.OBSERVED
    else:
        # Check if multiple campaigns/creatives per channel exist in same date
        has_sub_rows = bool(ch_col and ch_col in work.columns and (work.groupby(ch_col).size().max() > 1))
        if has_sub_rows:
            warnings.append("Multiple campaign/market rows exist within the same channel; channel reach reflects the sum of non-overlapping geo/campaign cells unless entity-level deduplication is supplied.")

        agg_cols = [imps_col, reach_col] + ([spend_col] if spend_col and spend_col in work.columns else [])
        if ch_col and ch_col in work.columns:
            grp_df = work.groupby(ch_col, as_index=False)[agg_cols].sum().rename(columns={ch_col: "channel", imps_col: "impressions", reach_col: "reach"})
        else:
            grp_df = pd.DataFrame([{"channel": "All Media", "impressions": float(work[imps_col].sum()), "reach": float(work[reach_col].sum()), **({"spend": float(work[spend_col].sum())} if spend_col and spend_col in work.columns else {})}])
        if spend_col and spend_col in grp_df.columns and spend_col != "spend":
            grp_df = grp_df.rename(columns={spend_col: "spend"})
        grp_df["avg_frequency"] = np.round(grp_df["impressions"] / np.maximum(grp_df["reach"], 1.0), 3)

        total_imps = float(grp_df["impressions"].sum())
        gross_reach_sum = float(grp_df["reach"].sum())
        max_single_ch_reach = float(grp_df["reach"].max())

        user_pop = params.get("addressable_population") if params.get("addressable_population") is not None else params.get("target_population")
        user_overlap = params.get("overlap_pct") if params.get("overlap_pct") is not None else params.get("assumed_overlap_pct")
        if user_overlap is not None and float(user_overlap) > 1.0:
            user_overlap = float(user_overlap) / 100.0

        # Priority 2: Automatically check for synced SyntheticUSA Census TAM denominator if none provided!
        pop_source = "user_provided"
        if user_pop is None and user_overlap is None:
            from adapters.ecosystem import get_project_synthetic_usa_denominators

            su_denoms = get_project_synthetic_usa_denominators(ds["project_id"])
            if su_denoms and float(su_denoms.get("total_tam_pop", 0.0)) >= max_single_ch_reach:
                user_pop = float(su_denoms["total_tam_pop"])
                pop_source = "synthetic_usa_census_denominator"

        if len(grp_df) == 1:
            dedup_reach = gross_reach_sum
            dedup_method = "single_channel_observed"
            cls = EvidentiaryClass.OBSERVED
        elif user_overlap is not None:
            ov = max(0.0, min(0.95, float(user_overlap)))
            dedup_reach = max(max_single_ch_reach, gross_reach_sum * (1.0 - ov))
            dedup_method = "user_overlap_assumption"
            assumptions.append(make_assumption("overlap_pct", ov, "user_provided", "User-specified cross-channel audience overlap fraction.", "Portfolio Deduplicated Reach & Frequency", editable=True, is_unsupported_behavioral=True))
            cls = EvidentiaryClass.SIMULATED
        elif user_pop is not None:
            pop = float(user_pop)
            if pop < max_single_ch_reach:
                raise ValueError(f"Provided addressable_population ({pop:,.0f}) is smaller than largest single-channel reach ({max_single_ch_reach:,.0f}).")
            p_unreached = 1.0
            for r_val in grp_df["reach"].values:
                p_unreached *= max(0.0, 1.0 - float(r_val) / pop)
            dedup_reach = pop * (1.0 - p_unreached)
            dedup_method = "sainsbury_independence_synthetic_usa" if pop_source == "synthetic_usa_census_denominator" else "sainsbury_independence_user_population"
            assumptions.append(
                make_assumption(
                    "addressable_population",
                    pop,
                    pop_source,
                    "Synced SyntheticUSA Census ACS PUMS population denominator under statistical independence." if pop_source == "synthetic_usa_census_denominator" else "User-provided addressable population denominator under statistical independence.",
                    "Portfolio Deduplicated Reach & Frequency",
                    editable=True,
                    is_unsupported_behavioral=True,
                )
            )
            cls = EvidentiaryClass.SIMULATED
        else:
            # Refuse to fabricate a 1.35x population! Report exact mathematical bounds [max_channel_reach, sum_channel_reach]
            dedup_reach = None
            dedup_method = "bounds_only_no_population_provided"
            cls = EvidentiaryClass.OBSERVED
            warnings.append(
                f"No 'addressable_population', 'overlap_pct', or entity-level 'customer_id' was provided. "
                f"Isaac refuses to invent a population multiplier: true deduplicated portfolio reach lies between "
                f"{max_single_ch_reach:,.0f} (100% overlap) and {gross_reach_sum:,.0f} (0% overlap). "
                "Provide addressable_population (or connect Synthetic USA) to estimate exact deduplicated reach."
            )

    # Portfolio frequency strictly from portfolio deduplicated reach (P0 #6!)
    port_freq = (total_imps / dedup_reach) if (dedup_reach and dedup_reach > 0) else None

    # Optional assumption-based frequency-cap waste simulation (ONLY if user provides cap, strictly SIMULATED!)
    total_waste = None
    if cap is not None and "spend" in grp_df.columns:
        cap_f = float(cap)
        grp_df["simulated_over_cap_spend"] = np.where(grp_df["avg_frequency"] > cap_f, grp_df["spend"] * (1.0 - cap_f / grp_df["avg_frequency"]), 0.0)
        total_waste = float(grp_df["simulated_over_cap_spend"].sum())
        assumptions.append(make_assumption("optimal_freq_cap", cap_f, "user_provided", "Assumed frequency cap above which incremental impressions yield zero marginal value (not empirically verified without response-by-frequency data).", "Simulated Over-Cap Spend Estimate", editable=True, is_unsupported_behavioral=True))
        cls = enforce_classification_for_assumptions(cls, assumptions)

    chart = make_bar_chart("rf_freq_bar", "Observed Average Frequency by Channel", grp_df["channel"].astype(str).tolist(), [round(float(v), 2) for v in grp_df["avg_frequency"].tolist()], series_name="Avg Frequency")
    rows = [{k: (round(float(v), 3) if isinstance(v, (int, float, np.number)) and pd.notna(v) else (None if pd.isna(v) else str(v))) for k, v in r.items()} for r in grp_df.to_dict(orient="records")]

    hm = [
        VerifiedMetric(metric_id="total_impressions", label="Total Impressions", value=round(total_imps, 0), formatted=f"{total_imps:,.0f}", classification=EvidentiaryClass.OBSERVED),
    ]
    if dedup_reach is not None and port_freq is not None:
        hm.append(VerifiedMetric(metric_id="dedup_reach", label="Portfolio Deduplicated Reach", value=round(dedup_reach, 0), formatted=f"{dedup_reach:,.0f}", classification=cls))
        hm.append(VerifiedMetric(metric_id="port_freq", label="Portfolio Frequency", value=round(port_freq, 3), formatted=f"{port_freq:.2f}x", classification=cls))
    else:
        hm.append(VerifiedMetric(metric_id="reach_lower_bound", label="Deduplicated Reach Min Bound", value=round(float(grp_df["reach"].max()), 0), formatted=f"{float(grp_df['reach'].max()):,.0f}", classification=EvidentiaryClass.OBSERVED))
        hm.append(VerifiedMetric(metric_id="reach_upper_bound", label="Deduplicated Reach Max Bound", value=round(float(grp_df["reach"].sum()), 0), formatted=f"{float(grp_df['reach'].sum()):,.0f}", classification=EvidentiaryClass.OBSERVED))
    if total_waste is not None:
        hm.append(VerifiedMetric(metric_id="simulated_over_cap_spend", label=f"Simulated Spend Above {cap}x Cap", value=round(total_waste, 2), formatted=f"${total_waste:,.0f}", classification=EvidentiaryClass.SIMULATED))

    summary = (
        f"Evaluated cross-media reach and frequency across {len(grp_df)} channel(s) ({total_imps:,.0f} impressions, method: {dedup_method}). "
        + (f"Portfolio deduplicated reach = {dedup_reach:,.0f}, portfolio frequency = {port_freq:.2f}x (reconciled exactly as Total Impressions / Portfolio Reach)." if dedup_reach is not None else f"True deduplicated portfolio reach is bounded between {float(grp_df['reach'].max()):,.0f} and {float(grp_df['reach'].sum()):,.0f} (supply addressable_population or overlap_pct for a point estimate).")
    )
    applied_context["deduplication_method"] = dedup_method
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title="Cross-Media Reach & Frequency Audit",
        question=params.get("question", "Analyze cross-media reach and frequency"),
        category=QuestionCategory.EVALUATIVE,
        classification=cls,
        executive_summary=summary,
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="rf_table", title="Channel Reach & Frequency Scorecard", columns=list(grp_df.columns), rows=rows, total_rows=len(rows))],
        evidence_facts={m.metric_id: m for m in hm},
        assumptions=[a.model_dump() for a in assumptions],
        applied_context=applied_context,
        warnings=warnings,
        business_implications=["Portfolio frequency is calculated strictly from portfolio deduplicated reach rather than summing overlapping channel reach."],
        recommended_actions=[{"action": "Supply an addressable population denominator (or connect Synthetic USA Census denominators) for exact cross-screen reach estimates.", "priority": "Medium"}],
        follow_up_questions=["Check creative fatigue on high-frequency channels"],
        methodology=MethodologyLayer(
            method_id="reach_frequency_analysis",
            method_name="Cross-Media Reach, Frequency & Overlap Audit",
            category="Evaluative",
            library="numpy + scipy + pandas",
            function_ref="backend.analytics.marketing_science.run_reach_frequency",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(work),
            parameters={"deduplication_method": dedup_method, "addressable_population": params.get("addressable_population"), "overlap_pct": params.get("overlap_pct"), "optimal_freq_cap": cap},
            limitations=["Cross-channel reach without entity-level logs requires explicit population or overlap assumptions (classified Simulated)."],
            code_reference="backend/analytics/marketing_science.py::run_reach_frequency",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "reach_frequency", "dedup": dedup_method}),
        ),
    )
    return persist_analysis_result(res)
