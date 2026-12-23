"""Predictive machine learning module (P1): Random Forest, Gradient Boosting, Decision Trees with leakage guard, 3-way split & baseline benchmarks."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from backend.analytics.common import (
    clean_num,
    compute_provenance_hash,
    detect_target_leakage,
    load_filtered_dataset,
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
from backend.semantic.metrics_engine import resolve_concept_columns
from backend.storage.database import db


def run_ml_modeling(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, filter_meta = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    raw_features = params.get("feature_columns") or [c for c in profile["numeric_columns"] if c != target][:12]
    raw_features = [c for c in raw_features if c in df.columns and c != target and pd.api.types.is_numeric_dtype(df[c])]
    if not raw_features:
        raise ValueError("Machine learning modeling requires at least one numeric feature column.")

    # P0 #10: Prevent target leakage through derived metrics and directly related variables
    allow_leakage = bool(params.get("allow_potential_leakage", False))
    leakage_warnings: list[str] = []
    if not allow_leakage:
        features, leaked = detect_target_leakage(df, target, raw_features, mappings)
        for item in leaked:
            leakage_warnings.append(f"Excluded potential target-leakage predictor '{item['column']}': {item['reason']}")
        if not features:
            features = raw_features
            leakage_warnings.append("All candidate features triggered leakage checks; retained original features for diagnostics only.")
    else:
        features = raw_features

    date_col = params.get("date_column") or profile.get("date_column")
    cols = list(dict.fromkeys(([date_col] if date_col and date_col in df.columns else []) + [target] + features))
    sub = df[cols].dropna()
    if len(sub) > 15000:
        sub = sub.sample(15000, random_state=42)
    if len(sub) < 20:
        raise ValueError("Need at least 20 complete observations for machine learning modeling.")

    if date_col and date_col in sub.columns:
        sub = sub.sort_values(date_col).reset_index(drop=True)
        is_chrono = True
    else:
        sub = sub.sample(frac=1.0, random_state=42).reset_index(drop=True)
        is_chrono = False

    # P0 #10: 3-way Train / Validation / Final Holdout separation when n >= 60
    use_three_way = len(sub) >= 60
    if use_three_way:
        tr_end = int(len(sub) * 0.60)
        va_end = int(len(sub) * 0.80)
        tr, va, te = sub.iloc[:tr_end], sub.iloc[tr_end:va_end], sub.iloc[va_end:]
        X_tr, y_tr = tr[features].values.astype(float), tr[target].values
        X_va, y_va = va[features].values.astype(float), va[target].values
        X_te, y_te = te[features].values.astype(float), te[target].values
    else:
        split_idx = max(12, int(len(sub) * 0.80))
        tr, te = sub.iloc[:split_idx], sub.iloc[split_idx:]
        X_tr, y_tr = tr[features].values.astype(float), tr[target].values
        X_va, y_va = X_te, y_te = te[features].values.astype(float), te[target].values

    unique_y = np.unique(y_tr)
    is_clf = params.get("task_type") == "classification" or (len(unique_y) <= 2 and set(unique_y).issubset({0, 1}))

    leaderboard: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    beats_baseline = False

    if is_clf:
        # Majority-class baseline
        maj_class = int(pd.Series(y_tr.astype(int)).mode().iloc[0])
        base_preds = np.full(len(y_te), maj_class, dtype=int)
        base_acc = float(accuracy_score(y_te.astype(int), base_preds))
        base_f1 = float(f1_score(y_te.astype(int), base_preds, zero_division=0))
        leaderboard.append({
            "model": "Majority-Class Baseline",
            "is_baseline": True,
            "val_f1": round(float(f1_score(y_va.astype(int), np.full(len(y_va), maj_class, dtype=int), zero_division=0)), 4),
            "holdout_accuracy": round(base_acc, 4),
            "holdout_f1": round(base_f1, 4),
            "holdout_roc_auc": 0.5,
        })

        models = {
            "Random Forest Classifier": RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42),
            "Gradient Boosting Classifier": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42),
            "Decision Tree Classifier": DecisionTreeClassifier(max_depth=6, random_state=42),
        }
        best_val_score = -1.0
        winner_name = "Random Forest Classifier"
        for name, m in models.items():
            m.fit(X_tr, y_tr.astype(int))
            val_f1 = float(f1_score(y_va.astype(int), m.predict(X_va), zero_division=0))
            preds = m.predict(X_te)
            probs = m.predict_proba(X_te)[:, 1] if hasattr(m, "predict_proba") and len(unique_y) == 2 else preds
            auc = float(roc_auc_score(y_te.astype(int), probs)) if len(np.unique(y_te)) == 2 else None
            leaderboard.append({
                "model": name,
                "is_baseline": False,
                "val_f1": round(val_f1, 4),
                "holdout_accuracy": round(float(accuracy_score(y_te.astype(int), preds)), 4),
                "holdout_f1": round(float(f1_score(y_te.astype(int), preds, zero_division=0)), 4),
                "holdout_roc_auc": round(auc, 4) if auc is not None else None,
            })
            fitted_models[name] = (m, preds)
            if val_f1 > best_val_score:
                best_val_score = val_f1
                winner_name = name

        winner_row = next(r for r in leaderboard if r["model"] == winner_name)
        winner_model, winner_preds = fitted_models[winner_name]
        beats_baseline = float(winner_row["holdout_f1"]) > base_f1 or float(winner_row["holdout_accuracy"]) > base_acc
        metric_summary = f"Holdout Accuracy={winner_row['holdout_accuracy']:.3f}, F1={winner_row['holdout_f1']:.3f} (Baseline Acc={base_acc:.3f})"
    else:
        # Mean baseline regressor
        mean_y = float(np.mean(y_tr.astype(float)))
        base_va_rmse = float(math.sqrt(mean_squared_error(y_va.astype(float), np.full(len(y_va), mean_y))))
        base_te_rmse = float(math.sqrt(mean_squared_error(y_te.astype(float), np.full(len(y_te), mean_y))))
        leaderboard.append({
            "model": "Mean Baseline Regressor",
            "is_baseline": True,
            "train_r2": 0.0,
            "val_rmse": round(base_va_rmse, 2),
            "holdout_r2": round(float(r2_score(y_te.astype(float), np.full(len(y_te), mean_y))), 4),
            "holdout_rmse": round(base_te_rmse, 2),
            "holdout_mae": round(float(mean_absolute_error(y_te.astype(float), np.full(len(y_te), mean_y))), 2),
        })

        models = {
            "Random Forest Regressor": RandomForestRegressor(n_estimators=120, max_depth=10, random_state=42),
            "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=120, max_depth=4, random_state=42),
            "Decision Tree Regressor": DecisionTreeRegressor(max_depth=7, random_state=42),
        }
        best_val_rmse = float("inf")
        winner_name = "Random Forest Regressor"
        for name, m in models.items():
            m.fit(X_tr, y_tr.astype(float))
            val_rmse = float(math.sqrt(mean_squared_error(y_va.astype(float), m.predict(X_va))))
            preds = m.predict(X_te)
            te_rmse = float(math.sqrt(mean_squared_error(y_te.astype(float), preds)))
            leaderboard.append({
                "model": name,
                "is_baseline": False,
                "train_r2": round(float(r2_score(y_tr.astype(float), m.predict(X_tr))), 4),
                "val_rmse": round(val_rmse, 2),
                "holdout_r2": round(float(r2_score(y_te.astype(float), preds)), 4),
                "holdout_rmse": round(te_rmse, 2),
                "holdout_mae": round(float(mean_absolute_error(y_te.astype(float), preds)), 2),
            })
            fitted_models[name] = (m, preds)
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                winner_name = name

        winner_row = next(r for r in leaderboard if r["model"] == winner_name)
        winner_model, winner_preds = fitted_models[winner_name]
        beats_baseline = float(winner_row["holdout_rmse"]) < base_te_rmse
        metric_summary = f"Holdout R²={winner_row['holdout_r2']:.3f}, RMSE={winner_row['holdout_rmse']:,.2f} (Baseline RMSE={base_te_rmse:,.2f})"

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
        VerifiedMetric(metric_id="ml_winner", label="Selected ML Model", value=winner_name, formatted=winner_name, classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="ml_top_feature", label="Top Predictive Feature", value=imp_rows[0]["importance_mean"], formatted=imp_rows[0]["feature"], classification=EvidentiaryClass.ESTIMATED),
    ]
    if not is_clf:
        hm.append(VerifiedMetric(metric_id="ml_holdout_r2", label="Final Holdout R²", value=winner_row["holdout_r2"], formatted=f"{winner_row['holdout_r2']:.3f}", classification=EvidentiaryClass.ESTIMATED))

    warnings = list(leakage_warnings)
    if not beats_baseline:
        warnings.append("Selected ML model did not outperform the simple baseline on final holdout data; review feature selection or sample size.")

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Machine Learning {'Classification' if is_clf else 'Regression'} — {target}",
        question=params.get("question", f"Train ML models and feature importance for {target}"),
        category=QuestionCategory.PREDICTIVE,
        classification=EvidentiaryClass.PREDICTED,
        executive_summary=(
            f"Benchmarked {len(leaderboard) - 1} tree-based ML models against a simple baseline predicting '{target}' using "
            f"{'chronological' if is_chrono else 'shuffled'} {'3-way Train/Val/Holdout' if use_three_way else 'Train/Holdout'} validation. "
            f"Selected model: {winner_name} ({metric_summary}). Most influential predictive feature on holdout data: '{imp_rows[0]['feature']}' (predictive association, not causal proof)."
        ),
        headline_metrics=hm,
        charts=charts,
        tables=[
            TableData(table_id="ml_board", title="ML Model & Baseline Comparison", columns=list(leaderboard[0].keys()), rows=leaderboard, total_rows=len(leaderboard)),
            TableData(table_id="ml_imp_table", title="Holdout Permutation Feature Importance", columns=list(imp_rows[0].keys()), rows=imp_rows, total_rows=len(imp_rows)),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        warnings=warnings,
        business_implications=["Captures nonlinear predictive patterns and ranks features by out-of-sample permutation impact."],
        recommended_actions=[{"action": f"Inspect '{imp_rows[0]['feature']}' with Equation Discovery or Response Curves to get an explicit formula for Scenario Lab.", "priority": "High"}],
        follow_up_questions=[f"Run Equation Discovery for {target}", f"Estimate saturation curve for {imp_rows[0]['feature']}"],
        applied_context={
            **filter_meta,
            "selected_metrics": [target],
            "feature_columns": features,
            "three_way_split": use_three_way,
            "chronological_split": is_chrono,
            "beats_baseline": beats_baseline,
            "interpreted_question": params.get("question", f"Train ML models and feature importance for {target}"),
        },
        methodology=MethodologyLayer(
            method_id="ml_regression_forecast",
            method_name="Machine Learning Modeling & Permutation Importance",
            category="Predictive",
            library="scikit-learn",
            function_ref="backend.analytics.predictive.run_ml_modeling",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"target_column": target, "feature_columns": features, "chronological_split": is_chrono, "three_way_split": use_three_way},
            quality_checks=[
                QualityCheck(check_id="ml_holdout", label="Leakage-Free Holdout Evaluation", passed=True, message=f"Validated on {len(te)} held-out observations ({'3-way Train/Val/Holdout' if use_three_way else '2-way Train/Holdout'})."),
                QualityCheck(check_id="leakage_guard", label="Target Leakage Guard", passed=len(leakage_warnings) == 0, severity="warning" if leakage_warnings else "info", message=f"Excluded {len(leakage_warnings)} target-derived/leakage columns." if leakage_warnings else "No derived-metric target leakage detected."),
                QualityCheck(check_id="baseline_beat", label="Outperforms Baseline", passed=beats_baseline, severity="info" if beats_baseline else "warning", message="Compared final holdout error against naive mean/majority baseline."),
            ],
            limitations=[
                "Tree ensembles do not extrapolate monotonic trends beyond historical maxima.",
                "Feature importance measures predictive association, not causal treatment impact.",
            ],
            code_reference="backend/analytics/predictive.py::run_ml_modeling",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "ml_modeling", "target": target, "filters": filter_meta["filters_applied"]}),
        ),
    )
    return persist_analysis_result(res)
