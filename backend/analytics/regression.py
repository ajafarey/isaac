"""Regression comparison, saturation response curve fitting, and §10 Equation Discovery engine."""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import curve_fit
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from backend.analytics.common import (
    clean_num,
    compute_provenance_hash,
    make_bar_chart,
    make_line_chart,
    make_scatter_chart,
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
from backend.semantic.metrics_engine import resolve_concept_columns
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


def _split_train_test(df: pd.DataFrame, date_col: str | None, test_fraction: float) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    if date_col and date_col in df.columns:
        ordered = df.sort_values(date_col).reset_index(drop=True)
        split_idx = max(5, int(len(ordered) * (1.0 - test_fraction)))
        return ordered.iloc[:split_idx], ordered.iloc[split_idx:], True
    split_idx = max(5, int(len(df) * (1.0 - test_fraction)))
    return df.iloc[:split_idx], df.iloc[split_idx:], False


def run_regression_comparison(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """§8.3 Multi-Model Regression Comparison (Linear, Multiple OLS, Poly, Log, Ridge, Lasso, ElasticNet, Logistic)."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    features = params.get("feature_columns")
    if not features:
        wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in df.columns]
        features = wide_spend if wide_spend else [c for c in profile["numeric_columns"] if c != target][:6]
    features = [c for c in features if c in df.columns and c != target and pd.api.types.is_numeric_dtype(df[c])]
    if not features:
        raise ValueError("Regression requires at least 1 numeric independent variable.")

    date_col = params.get("date_column") or profile.get("date_column")
    test_fraction = float(params.get("test_fraction", 0.2))
    cols_needed = list(dict.fromkeys(([date_col] if date_col and date_col in df.columns else []) + [target] + features))
    sub = df[cols_needed].dropna()
    if len(sub) < 15:
        raise ValueError("Insufficient complete observations (< 15) for regression modeling.")

    train_df, test_df, is_chrono = _split_train_test(sub, date_col, test_fraction)
    X_tr, y_tr = train_df[features].values.astype(float), train_df[target].values.astype(float)
    X_te, y_te = test_df[features].values.astype(float), test_df[target].values.astype(float)

    is_binary_target = set(np.unique(y_tr)).issubset({0.0, 1.0}) and len(np.unique(y_tr)) == 2
    leaderboard: list[dict[str, Any]] = []
    best_model_payload: dict[str, Any] = {}
    best_preds_te: np.ndarray | None = None
    best_preds_tr: np.ndarray | None = None
    best_score = -1e18

    if is_binary_target:
        scaler = StandardScaler()
        clf = LogisticRegression(max_iter=1000)
        clf.fit(scaler.fit_transform(X_tr), y_tr)
        acc_te = float(clf.score(scaler.transform(X_te), y_te))
        preds_te = clf.predict_proba(scaler.transform(X_te))[:, 1]
        preds_tr = clf.predict_proba(scaler.transform(X_tr))[:, 1]
        leaderboard.append({"model": "Logistic Regression", "train_r2_or_acc": round(float(clf.score(scaler.transform(X_tr), y_tr)), 4), "holdout_r2_or_acc": round(acc_te, 4), "holdout_rmse": round(float(math.sqrt(mean_squared_error(y_te, preds_te))), 4), "holdout_mae": round(float(mean_absolute_error(y_te, preds_te)), 4), "equation": "logit(P) = " + " + ".join(f"{c:.3f}*{f}" for c, f in zip(clf.coef_[0], features))})
        best_preds_te, best_preds_tr = preds_te, preds_tr
        best_model_payload = leaderboard[0]
    else:
        # Candidate models
        candidates: list[tuple[str, Any, Any]] = []

        # 1. Multiple OLS via statsmodels (with CIs and p-values)
        X_tr_sm = sm.add_constant(X_tr, has_constant="add")
        X_te_sm = sm.add_constant(X_te, has_constant="add")
        ols = sm.OLS(y_tr, X_tr_sm).fit()
        ols_tr, ols_te = ols.predict(X_tr_sm), ols.predict(X_te_sm)
        eq_ols = f"{target} = {ols.params[0]:,.2f} " + " ".join(f"{'+' if c >= 0 else '-'} {abs(c):.4f}*{f}" for c, f in zip(ols.params[1:], features))
        candidates.append(("Multiple Linear (OLS)", (ols_tr, ols_te, eq_ols), {"type": "linear", "intercept": float(ols.params[0]), "coefs": {f: float(c) for f, c in zip(features, ols.params[1:])}, "pvalues": {f: float(p) for f, p in zip(features, ols.pvalues[1:])}}))

        # 2. Ridge, Lasso, ElasticNet
        scaler = StandardScaler()
        Xs_tr, Xs_te = scaler.fit_transform(X_tr), scaler.transform(X_te)
        for name, est in [("Ridge Regression", Ridge(alpha=1.0)), ("Lasso Regression", Lasso(alpha=0.5, max_iter=5000)), ("Elastic Net", ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=5000))]:
            est.fit(Xs_tr, y_tr)
            p_tr, p_te = est.predict(Xs_tr), est.predict(Xs_te)
            # Back-transform to original feature scale for readable equation & Scenario Lab transfer
            raw_coefs = est.coef_ / np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
            raw_intercept = float(est.intercept_ - np.sum(raw_coefs * scaler.mean_))
            eq = f"{target} = {raw_intercept:,.2f} " + " ".join(f"{'+' if c >= 0 else '-'} {abs(c):.4f}*{f}" for c, f in zip(raw_coefs, features))
            candidates.append((name, (p_tr, p_te, eq), {"type": "linear", "intercept": raw_intercept, "coefs": {f: float(c) for f, c in zip(features, raw_coefs)}}))

        # 3. Log-Feature Linear (concavity / diminishing returns)
        if np.all(X_tr >= 0) and np.all(X_te >= 0):
            X_log_tr, X_log_te = np.log1p(X_tr), np.log1p(X_te)
            lr_log = LinearRegression().fit(X_log_tr, y_tr)
            p_tr, p_te = lr_log.predict(X_log_tr), lr_log.predict(X_log_te)
            eq = f"{target} = {lr_log.intercept_:,.2f} " + " ".join(f"{'+' if c >= 0 else '-'} {abs(c):.2f}*ln(1+{f})" for c, f in zip(lr_log.coef_, features))
            candidates.append(("Logarithmic (Diminishing Returns)", (p_tr, p_te, eq), {"type": "log1p_linear", "intercept": float(lr_log.intercept_), "coefs": {f: float(c) for f, c in zip(features, lr_log.coef_)}}))

        # 4. Degree-2 Polynomial (when <= 5 features to avoid overfitting)
        if len(features) <= 5 and len(X_tr) >= 30:
            poly = PolynomialFeatures(degree=2, include_bias=False)
            Xp_tr, Xp_te = poly.fit_transform(Xs_tr), poly.transform(Xs_te)
            rp = Ridge(alpha=5.0).fit(Xp_tr, y_tr)
            p_tr, p_te = rp.predict(Xp_tr), rp.predict(Xp_te)
            candidates.append(("Polynomial (Degree 2, Regularized)", (p_tr, p_te, f"Degree-2 regularized polynomial over {len(features)} features"), {"type": "polynomial_2"}))

        for name, (p_tr, p_te, eq), meta in candidates:
            r2_tr = float(r2_score(y_tr, p_tr))
            r2_te = float(r2_score(y_te, p_te))
            rmse_te = float(math.sqrt(mean_squared_error(y_te, p_te)))
            mae_te = float(mean_absolute_error(y_te, p_te))
            row = {
                "model": name,
                "train_r2": round(r2_tr, 4),
                "holdout_r2": round(r2_te, 4),
                "holdout_rmse": round(rmse_te, 2),
                "holdout_mae": round(mae_te, 2),
                "equation": eq,
            }
            leaderboard.append(row)
            if r2_te > best_score:
                best_score = r2_te
                best_preds_te = p_te
                best_preds_tr = p_tr
                best_model_payload = {**row, "meta": meta}

    leaderboard.sort(key=lambda r: r.get("holdout_r2", r.get("holdout_r2_or_acc", -999)), reverse=True)

    # Coefficient table from OLS (with 95% CIs)
    coef_rows: list[dict[str, Any]] = []
    if not is_binary_target:
        ci = ols.conf_int()
        for idx, f in enumerate(["Intercept"] + features):
            coef_rows.append({
                "variable": f,
                "coefficient": round(float(ols.params[idx]), 4),
                "ci_lower_95": round(float(ci[idx, 0]), 4),
                "ci_upper_95": round(float(ci[idx, 1]), 4),
                "p_value": round(float(ols.pvalues[idx]), 5),
                "significant_5pct": bool(ols.pvalues[idx] < 0.05),
            })

    # Charts: Actual vs Predicted (holdout) & Residuals
    act_vs_pred = make_line_chart(
        "reg_actual_vs_pred",
        f"Holdout Actual vs Predicted — {best_model_payload['model']}",
        [str(i + 1) for i in range(len(y_te))],
        [
            {"name": "Actual", "data": [clean_num(v) for v in y_te.tolist()]},
            {"name": "Predicted", "data": [clean_num(v) for v in best_preds_te.tolist()]},
        ],
        subtitle=f"Holdout R² = {best_model_payload.get('holdout_r2', best_model_payload.get('holdout_r2_or_acc'))} | RMSE = {best_model_payload['holdout_rmse']}",
    )
    residuals = y_te - best_preds_te
    resid_scatter = make_scatter_chart(
        "reg_residuals",
        "Holdout Residual Diagnostics (Predicted vs Residual)",
        [[clean_num(p), clean_num(r)] for p, r in zip(best_preds_te[:300], residuals[:300])],
        x_name="Predicted",
        y_name="Residual (Actual - Predicted)",
    )

    op_range = {f: {"min": round(float(sub[f].min()), 2), "max": round(float(sub[f].max()), 2), "mean": round(float(sub[f].mean()), 2)} for f in features}
    transferable = None
    if best_model_payload.get("meta", {}).get("type") in ("linear", "log1p_linear"):
        transferable = {
            "source_type": "regression_model",
            "model_name": best_model_payload["model"],
            "target": target,
            "formula": best_model_payload["equation"],
            "model_spec": best_model_payload["meta"],
            "operating_range": op_range,
        }

    hm = [
        VerifiedMetric(metric_id="best_model", label="Recommended Model", value=best_model_payload["model"], formatted=best_model_payload["model"], classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="holdout_r2", label="Holdout R² / Acc", value=best_model_payload.get("holdout_r2", best_model_payload.get("holdout_r2_or_acc")), formatted=f"{best_model_payload.get('holdout_r2', best_model_payload.get('holdout_r2_or_acc')):.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="holdout_rmse", label="Holdout RMSE", value=best_model_payload["holdout_rmse"], formatted=f"{best_model_payload['holdout_rmse']:,.2f}", classification=EvidentiaryClass.ESTIMATED),
    ]

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Regression Comparison — Predicting {target}",
        question=params.get("question", f"Compare regression models predicting {target}"),
        category=QuestionCategory.PREDICTIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Compared {len(leaderboard)} regression architectures predicting '{target}' using {'chronological' if is_chrono else 'holdout'} validation (n_train={len(train_df)}, n_test={len(test_df)}). Top model: {best_model_payload['model']} with holdout R²={best_model_payload.get('holdout_r2', best_model_payload.get('holdout_r2_or_acc')):.3f} and RMSE={best_model_payload['holdout_rmse']:,.2f}.",
        headline_metrics=hm,
        charts=[act_vs_pred, resid_scatter],
        tables=[
            TableData(table_id="reg_leaderboard", title="Model Comparison Leaderboard", columns=list(leaderboard[0].keys()), rows=leaderboard, total_rows=len(leaderboard)),
            *([TableData(table_id="reg_coefs", title="OLS Coefficients & 95% Confidence Intervals", columns=list(coef_rows[0].keys()), rows=coef_rows, total_rows=len(coef_rows))] if coef_rows else []),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=[
            f"Best fitted equation: {best_model_payload['equation']}",
            "Extrapolation warning: predictions are reliable only inside the observed operating range of each predictor.",
        ],
        recommended_actions=[
            {"action": "Transfer the winning model to Scenario Lab to simulate what-if adjustments.", "priority": "High"},
            {"action": "Run Equation Discovery to explore nonlinear interactions and time lags.", "priority": "Medium"},
        ],
        follow_up_questions=[f"Run Equation Discovery for {target}", "Open winning model in Scenario Lab"],
        methodology=MethodologyLayer(
            method_id="model_comparison_regression",
            method_name="Multi-Model Regression Comparison",
            category="Predictive",
            library="statsmodels + scikit-learn",
            function_ref="backend.analytics.regression.run_regression_comparison",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"target_column": target, "feature_columns": features, "test_fraction": test_fraction},
            diagnostics={"chronological_split": is_chrono, "operating_range": op_range},
            quality_checks=[QualityCheck(check_id="split_check", label="Out-of-Sample Validation", passed=True, message=f"Evaluated on {len(test_df)} held-out observations ({'chronological' if is_chrono else 'holdout'}).")],
            limitations=["Regression coefficients represent predictive associations and may suffer omitted-variable bias if confounders are missing."],
            code_reference="backend/analytics/regression.py::run_regression_comparison",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "regression", "target": target, "features": features}),
        ),
        transferable_model=transferable,
    )
    return persist_analysis_result(res)


def _hill_curve(x: np.ndarray, vmax: float, k: float, s: float, base: float) -> np.ndarray:
    return base + vmax * (np.power(np.maximum(x, 0.0), s) / (np.power(np.maximum(k, 1e-6), s) + np.power(np.maximum(x, 0.0), s)))


def _log_curve(x: np.ndarray, a: float, b: float) -> np.ndarray:
    return a + b * np.log1p(np.maximum(x, 0.0))


def _power_curve(x: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    return c + a * np.power(np.maximum(x, 1e-6), b)


def _sigmoid_curve(x: np.ndarray, l_max: float, k: float, x0: float, base: float) -> np.ndarray:
    z = np.clip(-k * (x - x0), -40.0, 40.0)
    return base + l_max / (1.0 + np.exp(z))


def run_response_curve_analysis(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Estimate nonlinear saturation & diminishing-return curves (Hill, Log, Power, Sigmoid, Linear)."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in df.columns]
    spend_col = params.get("spend_column") or (next((c for c in wide_spend if "social" in c.lower()), wide_spend[0]) if wide_spend else concept_map.get("spend") or profile["numeric_columns"][0])
    ch_col = concept_map.get("channel")
    ch_filter = params.get("channel_filter")

    work = df.copy()
    if ch_col and ch_filter and ch_col in work.columns:
        work = work[work[ch_col].astype(str).str.lower() == str(ch_filter).lower()]
        if work.empty:
            work = df.copy()
    sub = work[[spend_col, target]].dropna()
    sub = sub[sub[spend_col] > 0]
    if len(sub) < 12:
        raise ValueError("Need at least 12 positive spend observations for response curve fitting.")

    x = sub[spend_col].values.astype(float)
    y = sub[target].values.astype(float)
    x_med = float(np.median(x))
    x_mean = float(np.mean(x))
    y_span = max(float(np.max(y) - np.min(y)), 1.0)
    y_min = float(np.min(y))

    curve_results: list[dict[str, Any]] = []
    fitted_funcs: dict[str, Any] = {}

    # 1. Linear
    lin_slope, lin_int = np.polyfit(x, y, 1)
    p_lin = lin_int + lin_slope * x
    curve_results.append({
        "curve": "Linear",
        "r2": round(float(r2_score(y, p_lin)), 4),
        "rmse": round(float(math.sqrt(mean_squared_error(y, p_lin))), 2),
        "marginal_at_current": round(float(lin_slope), 4),
        "equation": f"y = {lin_int:,.1f} + {lin_slope:.4f} * x",
        "params": {"intercept": float(lin_int), "slope": float(lin_slope)},
    })
    fitted_funcs["Linear"] = lambda xv: lin_int + lin_slope * xv

    # 2. Logarithmic
    try:
        popt, _ = curve_fit(_log_curve, x, y, p0=[y_min, y_span / 5.0], maxfev=8000)
        p_log = _log_curve(x, *popt)
        marg = float(popt[1] / (1.0 + x_mean))
        curve_results.append({
            "curve": "Logarithmic",
            "r2": round(float(r2_score(y, p_log)), 4),
            "rmse": round(float(math.sqrt(mean_squared_error(y, p_log))), 2),
            "marginal_at_current": round(marg, 4),
            "equation": f"y = {popt[0]:,.1f} + {popt[1]:,.2f} * ln(1 + x)",
            "params": {"a": float(popt[0]), "b": float(popt[1])},
        })
        fitted_funcs["Logarithmic"] = lambda xv, p=popt: _log_curve(xv, *p)
    except Exception:
        pass

    # 3. Hill Saturation
    try:
        popt_h, _ = curve_fit(
            _hill_curve,
            x,
            y,
            p0=[y_span * 1.2, x_med, 1.5, y_min],
            bounds=([0.0, x.min() * 0.1, 0.3, -np.inf], [y_span * 20.0, x.max() * 5.0, 6.0, np.inf]),
            maxfev=12000,
        )
        p_hill = _hill_curve(x, *popt_h)
        eps = max(x_mean * 0.01, 1.0)
        marg_h = float((_hill_curve(np.array([x_mean + eps]), *popt_h)[0] - _hill_curve(np.array([x_mean]), *popt_h)[0]) / eps)
        sat_pct = float((x_mean ** popt_h[2]) / (popt_h[1] ** popt_h[2] + x_mean ** popt_h[2]) * 100.0)
        curve_results.append({
            "curve": "Hill Saturation",
            "r2": round(float(r2_score(y, p_hill)), 4),
            "rmse": round(float(math.sqrt(mean_squared_error(y, p_hill))), 2),
            "marginal_at_current": round(marg_h, 4),
            "saturation_pct_at_current": round(sat_pct, 1),
            "half_saturation_K": round(float(popt_h[1]), 2),
            "equation": f"y = {popt_h[3]:,.1f} + {popt_h[0]:,.1f} * x^{popt_h[2]:.2f} / ({popt_h[1]:,.1f}^{popt_h[2]:.2f} + x^{popt_h[2]:.2f})",
            "params": {"vmax": float(popt_h[0]), "k": float(popt_h[1]), "s": float(popt_h[2]), "base": float(popt_h[3])},
        })
        fitted_funcs["Hill Saturation"] = lambda xv, p=popt_h: _hill_curve(xv, *p)
    except Exception:
        pass

    # 4. Power
    try:
        popt_p, _ = curve_fit(_power_curve, x, y, p0=[y_span / (x_med ** 0.5), 0.5, y_min], bounds=([0.0, 0.05, -np.inf], [np.inf, 1.5, np.inf]), maxfev=8000)
        p_pow = _power_curve(x, *popt_p)
        marg_p = float(popt_p[0] * popt_p[1] * (x_mean ** (popt_p[1] - 1.0)))
        curve_results.append({
            "curve": "Power",
            "r2": round(float(r2_score(y, p_pow)), 4),
            "rmse": round(float(math.sqrt(mean_squared_error(y, p_pow))), 2),
            "marginal_at_current": round(marg_p, 4),
            "equation": f"y = {popt_p[2]:,.1f} + {popt_p[0]:.3f} * x^{popt_p[1]:.3f}",
            "params": {"a": float(popt_p[0]), "b": float(popt_p[1]), "c": float(popt_p[2])},
        })
        fitted_funcs["Power"] = lambda xv, p=popt_p: _power_curve(xv, *p)
    except Exception:
        pass

    curve_results.sort(key=lambda r: r["r2"], reverse=True)
    best = curve_results[0]
    grid_x = np.linspace(float(x.min()), float(x.max()) * 1.15, 80)
    grid_y = fitted_funcs[best["curve"]](grid_x)

    sample_pts = sub.sample(min(300, len(sub)), random_state=42)
    scatter = make_scatter_chart(
        "resp_curve_scatter",
        f"Response Curve — {spend_col} vs {target}" + (f" ({ch_filter})" if ch_filter else ""),
        [[round(float(r[spend_col]), 2), round(float(r[target]), 2)] for _, r in sample_pts.iterrows()],
        x_name=spend_col,
        y_name=target,
        curve_points=[[round(float(gx), 2), round(float(gy), 2)] for gx, gy in zip(grid_x, grid_y)],
        curve_name=f"{best['curve']} (R²={best['r2']:.3f})",
        subtitle=f"Current avg {spend_col}: {x_mean:,.1f} | Marginal return at current spend: {best['marginal_at_current']:.3f}",
    )

    diminishing = best["curve"] in ("Hill Saturation", "Logarithmic", "Power") and (best["r2"] >= next((r["r2"] for r in curve_results if r["curve"] == "Linear"), 0) - 0.01)
    hm = [
        VerifiedMetric(metric_id="best_curve", label="Best Response Shape", value=best["curve"], formatted=f"{best['curve']} (R²={best['r2']:.3f})", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="marginal_return", label="Marginal Return @ Avg Spend", value=best["marginal_at_current"], formatted=f"{best['marginal_at_current']:.3f}x", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="diminishing_flag", label="Diminishing Returns", value="Yes" if diminishing else "Weak/Linear", formatted="Detected" if diminishing else "Not Pronounced", classification=EvidentiaryClass.ESTIMATED),
    ]

    transferable = {
        "source_type": "response_curve",
        "channel_name": ch_filter or spend_col,
        "target": target,
        "curve_type": best["curve"],
        "formula": best["equation"],
        "params": best["params"],
        "current_spend": round(x_mean, 2),
        "operating_range": {"min": round(float(x.min()), 2), "max": round(float(x.max()), 2)},
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Response & Saturation Curve — {ch_filter or spend_col}",
        question=params.get("question", f"Are there diminishing returns in {ch_filter or spend_col}?"),
        category=QuestionCategory.PRESCRIPTIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=(
            f"Fitted {len(curve_results)} functional response curves mapping '{spend_col}' to '{target}'. "
            f"Best fit: {best['curve']} (R²={best['r2']:.3f}, RMSE={best['rmse']:,.2f}). "
            f"At current average spend ({x_mean:,.1f}), estimated marginal return is {best['marginal_at_current']:.3f} per unit spent."
        ),
        headline_metrics=hm,
        charts=[scatter],
        tables=[TableData(table_id="curve_table", title="Response Curve Comparison", columns=["curve", "r2", "rmse", "marginal_at_current", "equation"], rows=[{k: r.get(k) for k in ["curve", "r2", "rmse", "marginal_at_current", "equation"]} for r in curve_results], total_rows=len(curve_results))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=[
            f"Operating range: {x.min():,.1f} to {x.max():,.1f}. Extrapolating far above {x.max():,.1f} increases uncertainty.",
            "Compare marginal return across channels before increasing spend in saturated tactics.",
        ],
        recommended_actions=[{"action": "Transfer this response curve into Scenario Lab to test budget reallocation.", "priority": "High"}],
        follow_up_questions=["Run full multi-channel MMM to control for concurrent channels", "Optimize budget allocation in Scenario Lab"],
        methodology=MethodologyLayer(
            method_id="response_curve_fitting",
            method_name="Saturation & Response Curve Estimation",
            category="Prescriptive",
            library="scipy.optimize + numpy + scikit-learn",
            function_ref="backend.analytics.regression.run_response_curve_analysis",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"spend_column": spend_col, "target_column": target, "channel_filter": ch_filter},
            limitations=["Univariate curve fitting does not control for concurrent channels or seasonality; validate with MMM."],
            code_reference="backend/analytics/regression.py::run_response_curve_analysis",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "response_curve", "spend": spend_col, "target": target}),
        ),
        transferable_model=transferable,
    )
    return persist_analysis_result(res)


def run_equation_discovery(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """§10 Equation Discovery: builds basis library of nonlinear transformations, time lags,
    interactions, and ratios; searches sparse Pareto-optimal equations (fit vs complexity)
    with bootstrap stability and Scenario Lab transfer."""
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    features = params.get("feature_columns")
    if not features:
        wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in df.columns]
        features = wide_spend if wide_spend else [c for c in profile["numeric_columns"] if c != target][:5]
    features = [c for c in features if c in df.columns and c != target and pd.api.types.is_numeric_dtype(df[c])][:6]
    if not features:
        raise ValueError("Equation Discovery requires at least 1 numeric independent variable.")

    date_col = params.get("date_column") or profile.get("date_column")
    max_complexity = int(params.get("max_complexity", 5))
    max_lag = int(params.get("max_lag", 1))
    allow_interactions = bool(params.get("allow_interactions", True))
    transforms = params.get("transformations") or ["identity", "log", "sqrt", "square", "hill"]
    test_fraction = float(params.get("test_fraction", 0.2))

    work = df.sort_values(date_col).reset_index(drop=True) if (date_col and date_col in df.columns) else df.reset_index(drop=True)
    # Build candidate symbolic terms with exact metadata so Scenario Lab can evaluate them directly!
    term_defs: list[dict[str, Any]] = []
    term_series: dict[str, pd.Series] = {}

    for col in features:
        s = work[col].astype(float)
        med = float(s.dropna().median()) if len(s.dropna()) > 0 else 1.0
        if "identity" in transforms:
            name = col
            term_series[name] = s
            term_defs.append({"term": name, "op": "identity", "col": col, "lag": 0, "cost": 1})
        if "log" in transforms and (s.dropna() >= 0).all():
            name = f"ln(1+{col})"
            term_series[name] = np.log1p(np.maximum(s, 0.0))
            term_defs.append({"term": name, "op": "log1p", "col": col, "lag": 0, "cost": 1})
        if "sqrt" in transforms and (s.dropna() >= 0).all():
            name = f"sqrt({col})"
            term_series[name] = np.sqrt(np.maximum(s, 0.0))
            term_defs.append({"term": name, "op": "sqrt", "col": col, "lag": 0, "cost": 1})
        if "square" in transforms:
            name = f"({col})^2"
            term_series[name] = s ** 2
            term_defs.append({"term": name, "op": "square", "col": col, "lag": 0, "cost": 1})
        if "hill" in transforms and med > 0 and (s.dropna() >= 0).all():
            name = f"hill({col}, K={med:,.0f})"
            term_series[name] = (np.maximum(s, 0.0) ** 1.5) / (med ** 1.5 + np.maximum(s, 0.0) ** 1.5 + 1e-12)
            term_defs.append({"term": name, "op": "hill", "col": col, "k": med, "s": 1.5, "lag": 0, "cost": 2})
        if date_col and max_lag > 0:
            for lag in range(1, min(max_lag, 3) + 1):
                name = f"lag{lag}({col})"
                term_series[name] = s.shift(lag)
                term_defs.append({"term": name, "op": "lag", "col": col, "lag": lag, "cost": 2})

    if allow_interactions and len(features) >= 2:
        for c1, c2 in itertools.combinations(features[:4], 2):
            name = f"({c1}*{c2})"
            term_series[name] = work[c1].astype(float) * work[c2].astype(float)
            term_defs.append({"term": name, "op": "interaction", "col": c1, "col2": c2, "lag": 0, "cost": 2})

    design = pd.DataFrame(term_series)
    design[target] = work[target].astype(float)
    design = design.dropna().reset_index(drop=True)
    if len(design) < 18:
        raise ValueError("Insufficient observations after applying lags/transforms for Equation Discovery.")

    split_idx = max(10, int(len(design) * (1.0 - test_fraction)))
    tr, te = design.iloc[:split_idx], design.iloc[split_idx:]
    y_tr, y_te = tr[target].values, te[target].values
    term_names = [t["term"] for t in term_defs if t["term"] in design.columns]
    term_lookup = {t["term"]: t for t in term_defs}

    # Forward stepwise sparse search across complexity levels 1..max_complexity
    discovered: list[dict[str, Any]] = []
    selected_terms: list[str] = []
    rng = np.random.default_rng(42)

    for k_step in range(1, min(max_complexity, len(term_names)) + 1):
        best_cand = None
        best_rmse = float("inf")
        for cand in term_names:
            if cand in selected_terms:
                continue
            trial = selected_terms + [cand]
            lr = LinearRegression().fit(tr[trial].values, y_tr)
            preds = lr.predict(te[trial].values)
            rmse = float(math.sqrt(mean_squared_error(y_te, preds)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_cand = cand
        if not best_cand:
            break
        selected_terms.append(best_cand)
        lr = LinearRegression().fit(tr[selected_terms].values, y_tr)
        p_tr = lr.predict(tr[selected_terms].values)
        p_te = lr.predict(te[selected_terms].values)

        # Bootstrap coefficient sign stability (20 resamples)
        sign_matches = []
        base_signs = np.sign(lr.coef_)
        for _ in range(20):
            idx = rng.choice(len(tr), size=len(tr), replace=True)
            b_lr = LinearRegression().fit(tr[selected_terms].values[idx], y_tr[idx])
            sign_matches.append(float(np.mean(np.sign(b_lr.coef_) == base_signs)))
        stability = float(np.mean(sign_matches)) * 100.0

        complexity_score = sum(term_lookup[t]["cost"] for t in selected_terms)
        eq_str = f"{target} = {lr.intercept_:,.2f} " + " ".join(
            f"{'+' if c >= 0 else '-'} {abs(c):,.4g}*{t}" for c, t in zip(lr.coef_, selected_terms)
        )
        discovered.append({
            "rank": k_step,
            "complexity": complexity_score,
            "term_count": len(selected_terms),
            "train_r2": round(float(r2_score(y_tr, p_tr)), 4),
            "holdout_r2": round(float(r2_score(y_te, p_te)), 4),
            "holdout_rmse": round(float(math.sqrt(mean_squared_error(y_te, p_te))), 2),
            "stability_pct": round(stability, 1),
            "equation": eq_str,
            "intercept": float(lr.intercept_),
            "terms": [{**term_lookup[t], "coef": float(c)} for t, c in zip(selected_terms, lr.coef_)],
        })

    # Choose Pareto-optimal balance of holdout R2 and stability
    best_eq = max(discovered, key=lambda d: d["holdout_r2"] - 0.012 * d["complexity"] + 0.001 * d["stability_pct"])
    pareto_chart = make_scatter_chart(
        "eq_pareto_scatter",
        "Equation Discovery Pareto Front (Complexity vs Holdout R²)",
        [[d["complexity"], d["holdout_r2"], d["equation"]] for d in discovered],
        x_name="Equation Complexity",
        y_name="Holdout R²",
        subtitle=f"Recommended: Complexity {best_eq['complexity']} (Holdout R²={best_eq['holdout_r2']:.3f}, Stability={best_eq['stability_pct']:.0f}%)",
    )

    op_range = {f: {"min": round(float(work[f].min()), 2), "max": round(float(work[f].max()), 2), "mean": round(float(work[f].mean()), 2)} for f in features}
    transferable = {
        "source_type": "discovered_equation",
        "target": target,
        "formula": best_eq["equation"],
        "intercept": best_eq["intercept"],
        "terms": best_eq["terms"],
        "features": features,
        "operating_range": op_range,
        "holdout_r2": best_eq["holdout_r2"],
    }

    hm = [
        VerifiedMetric(metric_id="best_eq_r2", label="Best Holdout R²", value=best_eq["holdout_r2"], formatted=f"{best_eq['holdout_r2']:.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="best_eq_complexity", label="Complexity Score", value=best_eq["complexity"], formatted=f"{best_eq['complexity']} ({best_eq['term_count']} terms)", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="best_eq_stability", label="Bootstrap Stability", value=best_eq["stability_pct"], formatted=f"{best_eq['stability_pct']:.0f}%", classification=EvidentiaryClass.ESTIMATED),
    ]

    table_rows = [{k: d[k] for k in ("rank", "complexity", "train_r2", "holdout_r2", "holdout_rmse", "stability_pct", "equation")} for d in discovered]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Equation Discovery — {target}",
        question=params.get("question", f"Discover mathematical equations explaining {target}"),
        category=QuestionCategory.PREDICTIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Evaluated {len(term_names)} symbolic, transformed, lagged, and interaction terms across complexities 1–{max_complexity}. Recommended equation (Holdout R²={best_eq['holdout_r2']:.3f}, Stability={best_eq['stability_pct']:.0f}%): {best_eq['equation']}.",
        headline_metrics=hm,
        charts=[pareto_chart],
        tables=[TableData(table_id="eq_pareto_table", title="Discovered Equations (Accuracy vs Complexity)", columns=list(table_rows[0].keys()), rows=table_rows, total_rows=len(table_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=[
            "Balances predictive fit, parsimony, and bootstrap sign stability so equations remain interpretable and transferable to Scenario Lab.",
            "Valid within observed predictor operating ranges; avoid extreme extrapolation.",
        ],
        recommended_actions=[{"action": "Click 'Transfer to Scenario Lab' to simulate interventions using this discovered equation.", "priority": "High"}],
        follow_up_questions=["Transfer discovered equation to Scenario Lab", "Compare against full Adstock + Hill MMM"],
        methodology=MethodologyLayer(
            method_id="equation_discovery",
            method_name="Equation Discovery (Symbolic & Transformed Expression Search)",
            category="Predictive",
            library="scipy + scikit-learn + numpy",
            function_ref="backend.analytics.regression.run_equation_discovery",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(design),
            parameters={"target_column": target, "feature_columns": features, "max_complexity": max_complexity, "max_lag": max_lag, "allow_interactions": allow_interactions, "transformations": transforms},
            diagnostics={"operating_range": op_range, "candidate_terms_evaluated": len(term_names)},
            limitations=["Discovered symbolic equations capture statistical structure within the observed operating range; verify causal direction before large reallocations."],
            code_reference="backend/analytics/regression.py::run_equation_discovery",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "equation_discovery", "target": target, "eq": best_eq["equation"]}),
        ),
        transferable_model=transferable,
    )
    return persist_analysis_result(res)
