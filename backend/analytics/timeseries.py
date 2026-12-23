"""Time-series analytics module (P1): seasonal decomposition, trend variance share, and ETS/ARIMA forecasting with baseline benchmarking."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX

from backend.analytics.common import (
    clean_num,
    compute_provenance_hash,
    load_filtered_dataset,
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
from backend.semantic.metrics_engine import resolve_concept_columns
from backend.storage.database import db


def _prepare_regular_series(df: pd.DataFrame, date_col: str, target_col: str, freq_hint: str | None) -> tuple[pd.DataFrame, int, str]:
    tmp = df[[date_col, target_col]].dropna().copy()
    tmp["_dt"] = pd.to_datetime(tmp[date_col], errors="coerce")
    tmp = tmp.dropna(subset=["_dt"]).sort_values("_dt")
    # Roll up daily to weekly if > 120 daily points for clean seasonal cycles
    if freq_hint == "daily" and tmp["_dt"].nunique() > 120:
        tmp["_period"] = tmp["_dt"].dt.to_period("W").apply(lambda p: p.start_time)
        agg = tmp.groupby("_period", as_index=False)[target_col].sum().sort_values("_period")
        period = min(52, max(4, len(agg) // 3))
        if len(agg) < 2 * period:
            period = max(4, len(agg) // 2 - 1)
        return agg.rename(columns={"_period": "date"}), period, "weekly"
    agg = tmp.groupby("_dt", as_index=False)[target_col].sum().sort_values("_dt")
    if freq_hint == "weekly":
        period = 52 if len(agg) >= 104 else max(4, len(agg) // 3)
        return agg.rename(columns={"_dt": "date"}), period, "weekly"
    period = 12 if len(agg) >= 24 else max(4, len(agg) // 3)
    return agg.rename(columns={"_dt": "date"}), period, freq_hint or "period"


def run_seasonal_decomposition(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, filter_meta = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    freq_hint = profile.get("time_profile", {}).get("inferred_frequency")
    agg, default_period, grain_label = _prepare_regular_series(df, date_col, target, freq_hint)
    if len(agg) < 6:
        raise ValueError("Need at least 6 time periods for seasonal decomposition.")
    period = int(params.get("period") or default_period)
    period = max(2, min(period, len(agg) // 2))
    model_type = params.get("model", "additive")
    if model_type == "multiplicative" and (agg[target] <= 0).any():
        model_type = "additive"

    decomp = seasonal_decompose(agg[target].values, model=model_type, period=period, extrapolate_trend="period")
    total_var = float(np.var(agg[target].values)) or 1e-12
    seasonal_var_share = min(100.0, float(np.var(decomp.seasonal) / total_var * 100.0))
    trend_var_share = min(100.0, float(np.var(decomp.trend) / total_var * 100.0))
    resid_var_share = max(0.0, 100.0 - seasonal_var_share - trend_var_share)

    x_labels = agg["date"].dt.strftime("%Y-%m-%d").tolist()
    chart = make_line_chart(
        "seasonal_decomp_line",
        f"Trend & Seasonal Decomposition — {target} ({grain_label})",
        x_labels,
        [
            {"name": "Observed", "data": [clean_num(v) for v in agg[target].tolist()]},
            {"name": "Trend", "data": [clean_num(v) for v in decomp.trend.tolist()], "color": "#0F2942"},
            {"name": "Seasonal + Trend", "data": [clean_num(v) for v in (decomp.trend + decomp.seasonal).tolist()], "color": "#0D9488"},
        ],
        subtitle=f"Seasonality explains ~{seasonal_var_share:.1f}% of total variance | Trend explains ~{trend_var_share:.1f}%",
    )
    hm = [
        VerifiedMetric(metric_id="seasonal_var_share", label="Seasonality Variance Share", value=round(seasonal_var_share, 2), formatted=f"{seasonal_var_share:.1f}%", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="trend_var_share", label="Trend Variance Share", value=round(trend_var_share, 2), formatted=f"{trend_var_share:.1f}%", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="cycle_period", label="Cycle Period", value=period, formatted=f"{period} {grain_label}s", classification=EvidentiaryClass.OBSERVED),
    ]
    rows = [
        {"date": d, "observed": clean_num(o), "trend": clean_num(tr), "seasonal": clean_num(se), "residual": clean_num(re)}
        for d, o, tr, se, re in zip(x_labels, agg[target], decomp.trend, decomp.seasonal, decomp.resid)
    ]

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Seasonal & Trend Decomposition — {target}",
        question=params.get("question", f"How much variation in {target} is explained by seasonality?"),
        category=QuestionCategory.DIAGNOSTIC,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Across {len(agg)} {grain_label} periods of '{target}', recurring seasonality accounts for approximately {seasonal_var_share:.1f}% of observed variance, underlying trend accounts for {trend_var_share:.1f}%, and irregular/marketing residual movement accounts for {resid_var_share:.1f}%.",
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="decomp_table", title="Decomposed Series", columns=["date", "observed", "trend", "seasonal", "residual"], rows=rows[-50:], total_rows=len(rows))],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=["Isolates calendar seasonality so media investment decisions are not misled by predictable seasonal peaks."],
        recommended_actions=[{"action": "Generate a seasonal-adjusted forecast with prediction intervals.", "priority": "High"}],
        follow_up_questions=[f"Forecast {target} for the next 12 periods", "Detect anomalies in the residual component"],
        applied_context={
            **filter_meta,
            "selected_metrics": [target],
            "interpreted_question": params.get("question", f"How much variation in {target} is explained by seasonality?"),
        },
        methodology=MethodologyLayer(
            method_id="seasonal_decomposition",
            method_name="Time-Series Seasonality & Trend Decomposition",
            category="Diagnostic",
            library="statsmodels",
            function_ref="backend.analytics.timeseries.run_seasonal_decomposition",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(agg),
            parameters={"target_column": target, "period": period, "model": model_type},
            limitations=["Classical decomposition assumes a relatively stable seasonal pattern over the observed horizon."],
            code_reference="backend/analytics/timeseries.py::run_seasonal_decomposition",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "seasonal_decomposition", "target": target, "period": period, "filters": filter_meta["filters_applied"]}),
        ),
    )
    return persist_analysis_result(res)


def run_time_series_forecast(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, filter_meta = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    horizon = int(params.get("horizon", 12))
    freq_hint = profile.get("time_profile", {}).get("inferred_frequency")
    agg, period, grain_label = _prepare_regular_series(df, date_col, target, freq_hint)
    if len(agg) < 12:
        raise ValueError("Need at least 12 time periods for forecasting.")

    y = agg[target].values.astype(float)
    val_len = max(3, min(12, len(y) // 5))
    y_tr, y_va = y[:-val_len], y[-val_len:]

    leaderboard: list[dict[str, Any]] = []

    # Baseline 1: Last-Value Naive Baseline
    last_val_pred = np.full(val_len, y_tr[-1], dtype=float)
    last_val_rmse = float(math.sqrt(mean_squared_error(y_va, last_val_pred)))
    leaderboard.append({
        "model": "Naive Last-Value Baseline",
        "is_baseline": True,
        "holdout_mape_pct": round(float(mean_absolute_percentage_error(np.maximum(np.abs(y_va), 1e-6), last_val_pred) * 100.0), 2),
        "holdout_rmse": round(last_val_rmse, 2),
    })

    # Baseline 2: Seasonal Naive Baseline
    naive_pred = np.array([y_tr[-(period - (i % period))] if len(y_tr) >= period else y_tr[-1] for i in range(val_len)])
    snaive_rmse = float(math.sqrt(mean_squared_error(y_va, naive_pred)))
    leaderboard.append({
        "model": "Seasonal Naive Baseline",
        "is_baseline": True,
        "holdout_mape_pct": round(float(mean_absolute_percentage_error(np.maximum(np.abs(y_va), 1e-6), naive_pred) * 100.0), 2),
        "holdout_rmse": round(snaive_rmse, 2),
    })

    # Baseline 3: Linear Drift Baseline
    drift_slope = float((y_tr[-1] - y_tr[0]) / max(len(y_tr) - 1, 1))
    drift_pred = np.array([y_tr[-1] + drift_slope * (i + 1) for i in range(val_len)])
    drift_rmse = float(math.sqrt(mean_squared_error(y_va, drift_pred)))
    leaderboard.append({
        "model": "Linear Drift Baseline",
        "is_baseline": True,
        "holdout_mape_pct": round(float(mean_absolute_percentage_error(np.maximum(np.abs(y_va), 1e-6), drift_pred) * 100.0), 2),
        "holdout_rmse": round(drift_rmse, 2),
    })

    best_baseline_rmse = min(last_val_rmse, snaive_rmse, drift_rmse)

    # Candidate 1: Holt-Winters Exponential Smoothing
    hw_ok = False
    try:
        use_seasonal = "add" if len(y_tr) >= 2 * period else None
        hw_val = ExponentialSmoothing(y_tr, trend="add", seasonal=use_seasonal, seasonal_periods=period if use_seasonal else None).fit(optimized=True)
        hw_p = hw_val.forecast(val_len)
        leaderboard.append({
            "model": "Holt-Winters ETS",
            "is_baseline": False,
            "holdout_mape_pct": round(float(mean_absolute_percentage_error(np.maximum(np.abs(y_va), 1e-6), hw_p) * 100.0), 2),
            "holdout_rmse": round(float(math.sqrt(mean_squared_error(y_va, hw_p))), 2),
        })
        hw_ok = True
    except Exception:
        pass

    # Candidate 2: ARIMA(1,1,1)
    arima_ok = False
    try:
        sar = SARIMAX(y_tr, order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        ar_p = sar.forecast(steps=val_len)
        leaderboard.append({
            "model": "ARIMA(1,1,1)",
            "is_baseline": False,
            "holdout_mape_pct": round(float(mean_absolute_percentage_error(np.maximum(np.abs(y_va), 1e-6), ar_p) * 100.0), 2),
            "holdout_rmse": round(float(math.sqrt(mean_squared_error(y_va, ar_p))), 2),
        })
        arima_ok = True
    except Exception:
        pass

    leaderboard.sort(key=lambda r: r["holdout_rmse"])
    winner = leaderboard[0]["model"]
    winner_rmse = float(leaderboard[0]["holdout_rmse"])
    beats_baseline = (not leaderboard[0]["is_baseline"]) and (winner_rmse < best_baseline_rmse)
    rmse_vs_baseline_pct = round((best_baseline_rmse - winner_rmse) / max(best_baseline_rmse, 1e-9) * 100.0, 2)

    # Refit winning model on full series and generate horizon forecast + 90% interval
    step_days = int(agg["date"].diff().dropna().dt.days.median()) if len(agg) > 1 else 7
    future_dates = [agg["date"].iloc[-1] + pd.Timedelta(days=step_days * (i + 1)) for i in range(horizon)]
    future_labels = [d.strftime("%Y-%m-%d") for d in future_dates]

    if winner == "Holt-Winters ETS" and hw_ok:
        use_seasonal = "add" if len(y) >= 2 * period else None
        full_m = ExponentialSmoothing(y, trend="add", seasonal=use_seasonal, seasonal_periods=period if use_seasonal else None).fit(optimized=True)
        fc_mean = full_m.forecast(horizon)
        resid_std = float(np.std(full_m.resid)) or float(np.std(y)) * 0.1
    elif winner == "ARIMA(1,1,1)" and arima_ok:
        full_m = SARIMAX(y, order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fc_mean = full_m.forecast(steps=horizon)
        resid_std = float(np.std(full_m.resid)) or float(np.std(y)) * 0.1
    elif winner == "Linear Drift Baseline":
        full_slope = float((y[-1] - y[0]) / max(len(y) - 1, 1))
        fc_mean = np.array([y[-1] + full_slope * (i + 1) for i in range(horizon)])
        resid_std = float(np.std(y_va - drift_pred)) or float(np.std(y)) * 0.1
    elif winner == "Naive Last-Value Baseline":
        fc_mean = np.full(horizon, y[-1], dtype=float)
        resid_std = float(np.std(y_va - last_val_pred)) or float(np.std(y)) * 0.1
    else:
        fc_mean = np.array([y[-(period - (i % period))] if len(y) >= period else y[-1] for i in range(horizon)])
        resid_std = float(np.std(y_va - naive_pred)) or float(np.std(y)) * 0.1

    z90 = 1.645
    fc_lower = [float(fc_mean[i] - z90 * resid_std * math.sqrt(1 + i * 0.12)) for i in range(horizon)]
    fc_upper = [float(fc_mean[i] + z90 * resid_std * math.sqrt(1 + i * 0.12)) for i in range(horizon)]

    hist_tail = agg.tail(min(48, len(agg)))
    hist_labels = hist_tail["date"].dt.strftime("%Y-%m-%d").tolist()
    all_labels = hist_labels + future_labels

    chart = make_line_chart(
        "forecast_line",
        f"{horizon}-Period Forecast — {target} ({winner})",
        all_labels,
        [
            {"name": "Historical Observed", "data": [clean_num(v) for v in hist_tail[target].tolist()] + [None] * horizon},
            {"name": "Point Forecast", "data": [None] * len(hist_labels) + [clean_num(v) for v in fc_mean.tolist()], "color": "#1D4ED8"},
            {"name": "90% Upper Bound", "data": [None] * len(hist_labels) + [clean_num(v) for v in fc_upper], "color": "#94A3B8", "lineStyle": {"width": 1.2, "type": "dashed"}},
            {"name": "90% Lower Bound", "data": [None] * len(hist_labels) + [clean_num(v) for v in fc_lower], "color": "#94A3B8", "lineStyle": {"width": 1.2, "type": "dashed"}},
        ],
        subtitle=f"Holdout MAPE = {leaderboard[0]['holdout_mape_pct']:.2f}% | RMSE = {winner_rmse:,.2f} vs Best Baseline RMSE = {best_baseline_rmse:,.2f}",
    )

    fc_rows = [
        {"period": lbl, "forecast": round(float(m), 2), "lower_90": round(lo, 2), "upper_90": round(hi, 2)}
        for lbl, m, lo, hi in zip(future_labels, fc_mean, fc_lower, fc_upper)
    ]
    total_fc = float(np.sum(fc_mean))
    hm = [
        VerifiedMetric(metric_id="winning_forecaster", label="Selected Forecaster", value=winner, formatted=winner, classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="holdout_mape", label="Holdout MAPE", value=leaderboard[0]["holdout_mape_pct"], formatted=f"{leaderboard[0]['holdout_mape_pct']:.2f}%", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="baseline_rmse", label="Best Baseline RMSE", value=round(best_baseline_rmse, 2), formatted=f"{best_baseline_rmse:,.2f}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="rmse_improvement_vs_baseline", label="RMSE Gain vs Baseline", value=rmse_vs_baseline_pct, formatted=f"{rmse_vs_baseline_pct:+.1f}%", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="total_forecast", label=f"Total {horizon}-Period Forecast", value=round(total_fc, 2), formatted=f"{total_fc:,.0f}", classification=EvidentiaryClass.PREDICTED),
    ]

    warnings: list[str] = []
    if not beats_baseline:
        warnings.append(
            f"Statistical models did not outperform the best simple baseline ({winner}, RMSE={best_baseline_rmse:,.2f}) on the chronological holdout; using the baseline forecaster."
        )

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"{horizon}-Period Time-Series Forecast — {target}",
        question=params.get("question", f"Forecast {target} for the next {horizon} periods"),
        category=QuestionCategory.PREDICTIVE,
        classification=EvidentiaryClass.PREDICTED,
        executive_summary=(
            f"Benchmarked {len(leaderboard)} time-series models (including Naive, Seasonal Naive, and Linear Drift baselines) on a chronological {val_len}-period holdout. "
            f"{winner} achieved the lowest holdout error (MAPE={leaderboard[0]['holdout_mape_pct']:.2f}%, RMSE={winner_rmse:,.2f} vs best baseline RMSE={best_baseline_rmse:,.2f}), "
            f"projecting {total_fc:,.0f} cumulative {target} over the next {horizon} {grain_label} periods."
        ),
        headline_metrics=hm,
        charts=[chart],
        tables=[
            TableData(table_id="fc_table", title="Forecast Schedule (with 90% Prediction Intervals)", columns=["period", "forecast", "lower_90", "upper_90"], rows=fc_rows, total_rows=len(fc_rows)),
            TableData(table_id="fc_leaderboard", title="Chronological Holdout Model & Baseline Comparison", columns=list(leaderboard[0].keys()), rows=leaderboard, total_rows=len(leaderboard)),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        warnings=warnings,
        business_implications=["Provides a baseline-benchmarked projection for budget pacing and revenue planning."],
        recommended_actions=[{"action": "Compare forecast baseline against revenue targets in Scenario Lab to size incremental media need.", "priority": "High"}],
        follow_up_questions=["How much additional spend is needed to grow revenue by 10% above forecast?", "Run seasonal decomposition"],
        applied_context={
            **filter_meta,
            "selected_metrics": [target],
            "horizon": horizon,
            "beats_baseline": beats_baseline,
            "interpreted_question": params.get("question", f"Forecast {target} for the next {horizon} periods"),
        },
        methodology=MethodologyLayer(
            method_id="time_series_forecast",
            method_name="Time-Series Forecasting (ETS / Holt-Winters / ARIMA vs Baselines)",
            category="Predictive",
            library="statsmodels + scipy",
            function_ref="backend.analytics.timeseries.run_time_series_forecast",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(agg),
            parameters={"target_column": target, "horizon": horizon, "period": period},
            quality_checks=[
                QualityCheck(check_id="chrono_holdout", label="Chronological Holdout Split", passed=True, message=f"Evaluated strictly on final {val_len} periods without future leakage."),
                QualityCheck(check_id="baseline_benchmark", label="Baseline Benchmark Comparison", passed=beats_baseline, severity="info" if beats_baseline else "warning", observed=winner_rmse, threshold=f"< {best_baseline_rmse:,.2f}", message=f"Winning model RMSE {winner_rmse:,.2f} vs best baseline RMSE {best_baseline_rmse:,.2f}."),
            ],
            limitations=["Univariate time-series forecasts extrapolate historical trend/seasonality and do not reflect exogenous marketing shocks."],
            code_reference="backend/analytics/timeseries.py::run_time_series_forecast",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "time_series_forecast", "target": target, "horizon": horizon, "filters": filter_meta["filters_applied"]}),
        ),
    )
    return persist_analysis_result(res)
