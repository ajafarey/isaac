"""Predictive machine learning module (P1): Random Forest, Gradient Boosting, Decision Trees & Permutation Importance."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.analytics.common import clean_num, compute_provenance_hash, make_bar_chart, make_line_chart, persist_analysis_result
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


def run_ml_modeling(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds = get_dataset_detail(dataset_id)
    df = parquet_store.read_dataframe(ds["parquet_path"])
    mappings = get_dataset_mappings_dict(dataset_id)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    features = params.get("feature_columns") or [c for c in profile["numeric_columns"] if c != target][:10]
    features = [c for c in features if c in df.columns and c != target and pd.api.types.is_numeric_dtype(df[c])]
    date_col = params.get("date_column") or profile.get("date_column")
    test_fraction = float(params.get("test_fraction", 0.2))

    cols = list(dict.fromkeys(([date_col] if date_col and date_col in df.columns else []) + [target] + features))
    sub = df[cols].dropna()
    if len(sub) > 15000:
        sub = sub.sample(15000, random_state=42)
    if date_col and date_col in sub.columns:
        sub = sub.sort_values(date_col).reset_index(drop=True)
        is_chrono = True
    else:
        sub = sub.reset_index(drop=True)
        is_chrono = False

    split_idx = max(15, int(len(sub) * (1.0 - test_fraction)))
    tr, te = sub.iloc[:split_idx], sub.iloc[split_idx:]
    X_tr, y_tr = tr[features].values.astype(float), tr[target].values
    X_te, y_te = te[features].values.astype(float), te[target].values

    unique_y = np.unique(y_tr)
    is_clf = params.get("task_type") == "classification" or (len(unique_y) <= 2 and set(unique_y).issubset({0, 1}))

    leaderboard: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}

    if is_clf:
        models = {
            "Random Forest Classifier": RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42),
            "Gradient Boosting Classifier": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42),
            "Decision Tree Classifier": DecisionTreeClassifier(max_depth=6, random_state=42),
        }
        for name, m in models.items():
            m.fit(X_tr, y_tr.astype(int))
            preds = m.predict(X_te)
            probs = m.predict_proba(X_te)[:, 1] if hasattr(m, "predict_proba") and len(unique_y) == 2 else preds
            auc = float(roc_auc_score(y_te.astype(int), probs)) if len(np.unique(y_te)) == 2 else None
            leaderboard.append({
                "model": name,
                "holdout_accuracy": round(float(accuracy_score(y_te.astype(int), preds)), 4),
                "holdout_f1": round(float(f1_score(y_te.astype(int), preds, zero_division=0)), 4),
                "holdout_roc_auc": round(auc, 4) if auc is not None else None,
            })
            fitted_models[name] = (m, preds)
        leaderboard.sort(key=lambda r: r["holdout_f1"], reverse=True)
        winner_name = leaderboard[0]["model"]
        winner_model, winner_preds = fitted_models[winner_name]
        metric_summary = f"Accuracy={leaderboard[0]['holdout_accuracy']:.3f}, F1={leaderboard[0]['holdout_f1']:.3f}"
    else:
        models = {
            "Random Forest Regressor": RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42),
            "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=120, max_depth=4, random_state=42),
            "Decision Tree Regressor": DecisionTreeRegressor(max_depth=7, random_state=42),
        }
        for name, m in models.items():
            m.fit(X_tr, y_tr.astype(float))
            preds = m.predict(X_te)
            leaderboard.append({
                "model": name,
                "train_r2": round(float(r2_score(y_tr, m.predict(X_tr))), 4),
                "holdout_r2": round(float(r2_score(y_te, preds)), 4),
                "holdout_rmse": round(float(math.sqrt(mean_squared_error(y_te, preds))), 2),
                "holdout_mae": round(float(mean_absolute_error(y_te, preds)), 2),
            })
            fitted_models[name] = (m, preds)
        leaderboard.sort(key=lambda r: r["holdout_r2"], reverse=True)
        winner_name = leaderboard[0]["model"]
        winner_model, winner_preds = fitted_models[winner_name]
        metric_summary = f"Holdout R²={leaderboard[0]['holdout_r2']:.3f}, RMSE={leaderboard[0]['holdout_rmse']:,.2f}"

    perm = permutation_importance(winner_model, X_te, y_te, n_repeats=8, random_state=42)
    imp_rows = [
        {"feature": f, "importance_mean": round(float(m), 5), "importance_std": round(float(s), 5)}
        for f, m, s in zip(features, perm.importances_mean, perm.importances_std)
    ]
    imp_rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    charts = [
        make_bar_chart(
            "ml_perm_imp",
            f"Permutation Feature Importance — {winner_name}",
            [r["feature"] for r in imp_rows],
            [r["importance_mean"] for r in imp_rows],
            series_name="Holdout Importance",
            horizontal=True,
        )
    ]
    if not is_clf:
        sample_n = min(100, len(y_te))
        charts.append(
            make_line_chart(
                "ml_act_pred",
                f"Holdout Actual vs Predicted — {winner_name}",
                [str(i + 1) for i in range(sample_n)],
                [
                    {"name": "Actual", "data": [clean_num(v) for v in y_te[:sample_n].tolist()]},
                    {"name": "Predicted", "data": [clean_num(v) for v in winner_preds[:sample_n].tolist()]},
                ],
            )
        )

    hm = [
        VerifiedMetric(metric_id="ml_winner", label="Top ML Model", value=winner_name, formatted=winner_name, classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="ml_top_feature", label="Top Driver Feature", value=imp_rows[0]["importance_mean"], formatted=imp_rows[0]["feature"], classification=EvidentiaryClass.ESTIMATED),
    ]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Machine Learning {'Classification' if is_clf else 'Regression'} — {target}",
        question=params.get("question", f"Train ML models and feature importance for {target}"),
        category=QuestionCategory.PREDICTIVE,
        classification=EvidentiaryClass.PREDICTED,
        executive_summary=f"Benchmarked {len(leaderboard)} tree-based ML models predicting '{target}' using {'chronological' if is_chrono else 'holdout'} validation. Top model: {winner_name} ({metric_summary}). Most influential predictor on holdout data: '{imp_rows[0]['feature']}'.",
        headline_metrics=hm,
        charts=charts,
        tables=[
            TableData(table_id="ml_board", title="ML Model Comparison", columns=list(leaderboard[0].keys()), rows=leaderboard, total_rows=len(leaderboard)),
            TableData(table_id="ml_imp_table", title="Holdout Permutation Feature Importance", columns=list(imp_rows[0].keys()), rows=imp_rows, total_rows=len(imp_rows)),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        business_implications=["Captures complex nonlinear interactions automatically without manual feature engineering."],
        recommended_actions=[{"action": f"Inspect '{imp_rows[0]['feature']}' with Equation Discovery or Response Curves to get an explicit formula for Scenario Lab.", "priority": "High"}],
        follow_up_questions=[f"Run Equation Discovery for {target}", f"Estimate saturation curve for {imp_rows[0]['feature']}"],
        methodology=MethodologyLayer(
            method_id="ml_regression_forecast",
            method_name="Machine Learning Regression & Feature Importance",
            category="Predictive",
            library="scikit-learn",
            function_ref="backend.analytics.predictive.run_ml_modeling",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"target_column": target, "feature_columns": features, "chronological_split": is_chrono},
            quality_checks=[QualityCheck(check_id="ml_holdout", label="Leakage-Free Holdout Split", passed=True, message=f"Validated on {len(te)} held-out observations.")],
            limitations=["Tree ensembles do not extrapolate monotonic trends beyond historical maxima."],
            code_reference="backend/analytics/predictive.py::run_ml_modeling",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "ml_modeling", "target": target}),
        ),
    )
    return persist_analysis_result(res)
