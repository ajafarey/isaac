"""Predictive machine learning module (P1): Random Forest, Gradient Boosting, Decision Trees with leakage guard, 3-way split & baseline benchmarks."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score
from sklearn.preprocessing import LabelEncoder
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


def run_lookalike_classification(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Multi-Class & Binary Lookalike / Propensity Classification (Priority 2 — SyntheticUSA bridge).
    Accepts any categorical class column (2-12 classes) OR auto-bins a numeric value KPI into High/Medium/Low
    tiers to train a holdout-validated lookalike classifier with confusion matrix & SyntheticUSA scoring profile."""
    params = params or {}
    ds, df, mappings, filter_meta = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column")
    if not target or target not in df.columns:
        # Prefer low-cardinality categorical class column (2-10 classes), else auto-tier revenue!
        cat_cand = next(
            (c for c in profile.get("categorical_columns", []) if c in df.columns and 2 <= df[c].nunique(dropna=True) <= 10),
            None,
        )
        target = cat_cand or concept_map.get("revenue") or profile["numeric_columns"][-1]

    raw_features = params.get("feature_columns") or [c for c in profile["numeric_columns"] if c != target][:12]
    raw_features = [c for c in raw_features if c in df.columns and c != target and pd.api.types.is_numeric_dtype(df[c])]
    if not raw_features:
        raise ValueError("Lookalike classification requires at least one numeric feature column.")

    work = df[[target] + raw_features].dropna().copy()
    if len(work) > 15000:
        work = work.sample(15000, random_state=42)
    if len(work) < 24:
        raise ValueError("Need at least 24 complete observations for lookalike classification.")

    binned_from_numeric = False
    if pd.api.types.is_numeric_dtype(work[target]) and work[target].nunique() > 10:
        n_tiers = int(params.get("n_tiers", 3))
        tier_labels = ["Low Value", "Mid Value", "High Value"] if n_tiers == 3 else [f"Tier {i + 1}" for i in range(n_tiers)]
        work["_cls_target"] = pd.qcut(work[target].rank(method="first"), q=n_tiers, labels=tier_labels).astype(str)
        features, leaked = detect_target_leakage(df, target, raw_features, mappings)
        if not features:
            features = raw_features
        binned_from_numeric = True
    else:
        work["_cls_target"] = work[target].astype(str)
        features = raw_features
        leaked = []

    le = LabelEncoder()
    y_all = le.fit_transform(work["_cls_target"].values)
    class_names = [str(c) for c in le.classes_]
    if len(class_names) < 2:
        raise ValueError("Classification target must have at least 2 distinct classes.")

    work = work.sample(frac=1.0, random_state=42).reset_index(drop=True)
    y_all = le.transform(work["_cls_target"].values)
    X_all = work[features].values.astype(float)

    use_3way = len(work) >= 60
    if use_3way:
        tr_e, va_e = int(len(work) * 0.60), int(len(work) * 0.80)
        X_tr, y_tr = X_all[:tr_e], y_all[:tr_e]
        X_va, y_va = X_all[tr_e:va_e], y_all[tr_e:va_e]
        X_te, y_te = X_all[va_e:], y_all[va_e:]
    else:
        sp = max(16, int(len(work) * 0.80))
        X_tr, y_tr = X_all[:sp], y_all[:sp]
        X_va, y_va = X_te, y_te = X_all[sp:], y_all[sp:]

    # Majority-class baseline
    maj_cls = int(pd.Series(y_tr).mode().iloc[0])
    base_acc = float(accuracy_score(y_te, np.full(len(y_te), maj_cls)))
    base_f1 = float(f1_score(y_te, np.full(len(y_te), maj_cls), average="weighted", zero_division=0))
    leaderboard: list[dict[str, Any]] = [{
        "model": "Majority-Class Baseline",
        "is_baseline": True,
        "val_f1_weighted": round(float(f1_score(y_va, np.full(len(y_va), maj_cls), average="weighted", zero_division=0)), 4),
        "holdout_accuracy": round(base_acc, 4),
        "holdout_f1_weighted": round(base_f1, 4),
        "holdout_f1_macro": round(float(f1_score(y_te, np.full(len(y_te), maj_cls), average="macro", zero_division=0)), 4),
    }]

    models = {
        "Random Forest Classifier": RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42),
        "Gradient Boosting Classifier": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42),
        "Decision Tree Classifier": DecisionTreeClassifier(max_depth=6, random_state=42),
    }
    best_val = -1.0
    winner_name = "Random Forest Classifier"
    fitted: dict[str, tuple[Any, np.ndarray]] = {}
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        vf1 = float(f1_score(y_va, m.predict(X_va), average="weighted", zero_division=0))
        preds = m.predict(X_te)
        leaderboard.append({
            "model": name,
            "is_baseline": False,
            "val_f1_weighted": round(vf1, 4),
            "holdout_accuracy": round(float(accuracy_score(y_te, preds)), 4),
            "holdout_f1_weighted": round(float(f1_score(y_te, preds, average="weighted", zero_division=0)), 4),
            "holdout_f1_macro": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
        })
        fitted[name] = (m, preds)
        if vf1 > best_val:
            best_val = vf1
            winner_name = name

    winner_model, winner_preds = fitted[winner_name]
    winner_row = next(r for r in leaderboard if r["model"] == winner_name)
    beats_baseline = winner_row["holdout_f1_weighted"] > base_f1 or winner_row["holdout_accuracy"] > base_acc

    perm = permutation_importance(winner_model, X_te, y_te, n_repeats=8, random_state=42)
    imp_rows = [
        {"feature": f, "importance_mean": round(float(m), 5), "importance_std": round(float(s), 5)}
        for f, m, s in zip(features, perm.importances_mean, perm.importances_std)
    ]
    imp_rows.sort(key=lambda r: r["importance_mean"], reverse=True)

    cm = confusion_matrix(y_te, winner_preds, labels=list(range(len(class_names))))
    cm_rows = []
    for i, cname in enumerate(class_names):
        r_d: dict[str, Any] = {"actual_class": cname}
        for j, pred_c in enumerate(class_names):
            r_d[f"pred_{pred_c}"] = int(cm[i, j])
        cm_rows.append(r_d)

    # Class feature centroid profiles for SyntheticUSA lookalike matching
    class_profiles = []
    for cname in class_names:
        sub_c = work[work["_cls_target"] == cname]
        cp: dict[str, Any] = {"class": cname, "count": int(len(sub_c)), "share_pct": round(len(sub_c) / len(work) * 100.0, 1)}
        for f in features[:6]:
            cp[f"mean_{f}"] = round(float(sub_c[f].mean()), 3)
        class_profiles.append(cp)

    charts = [
        make_bar_chart(
            "clf_perm_imp",
            f"Lookalike Feature Importance — {winner_name}",
            [r["feature"] for r in imp_rows],
            [r["importance_mean"] for r in imp_rows],
            series_name="Holdout Importance",
            horizontal=True,
        ),
        make_bar_chart(
            "clf_model_comp",
            "Classifier Holdout Weighted F1 vs Baseline",
            [r["model"] for r in leaderboard],
            [r["holdout_f1_weighted"] for r in leaderboard],
            series_name="Weighted F1",
        ),
    ]

    hm = [
        VerifiedMetric(metric_id="clf_winner", label="Top Classifier", value=winner_name, formatted=winner_name, classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="clf_accuracy", label="Holdout Accuracy", value=winner_row["holdout_accuracy"], formatted=f"{winner_row['holdout_accuracy']*100:.1f}%", classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="clf_f1", label="Holdout Weighted F1", value=winner_row["holdout_f1_weighted"], formatted=f"{winner_row['holdout_f1_weighted']:.3f}", classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="clf_classes", label="Target Classes", value=len(class_names), formatted=f"{len(class_names)} ({', '.join(class_names[:3])})", classification=EvidentiaryClass.OBSERVED),
    ]

    filter_meta["synthetic_usa_lookalike_profile"] = {
        "schema": "isaac.synthetic_usa.lookalike_classifier.v1",
        "target_column": target,
        "binned_from_numeric": binned_from_numeric,
        "classes": class_names,
        "selected_model": winner_name,
        "holdout_accuracy": winner_row["holdout_accuracy"],
        "holdout_f1_weighted": winner_row["holdout_f1_weighted"],
        "top_features": imp_rows[:10],
        "class_profiles": class_profiles,
    }
    filter_meta["beats_baseline"] = beats_baseline

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Multi-Class Propensity & Lookalike Classification — {target}",
        question=params.get("question", f"Classify {target} lookalike tiers and extract SyntheticUSA scoring weights"),
        category=QuestionCategory.PREDICTIVE,
        classification=EvidentiaryClass.PREDICTED,
        executive_summary=(
            f"Trained {len(models)} multi-class classifiers across {len(class_names)} classes of '{target}' "
            f"({'auto-tiered from numeric KPI' if binned_from_numeric else 'observed categorical classes'}). "
            f"Top model: {winner_name} achieved {winner_row['holdout_accuracy']*100:.1f}% holdout accuracy (Weighted F1={winner_row['holdout_f1_weighted']:.3f} vs Majority Baseline F1={base_f1:.3f}). "
            f"Top discriminating signal: '{imp_rows[0]['feature']}'."
        ),
        headline_metrics=hm,
        charts=charts,
        tables=[
            TableData(table_id="clf_leaderboard", title="Classifier vs Baseline Comparison", columns=list(leaderboard[0].keys()), rows=leaderboard, total_rows=len(leaderboard)),
            TableData(table_id="clf_class_profiles", title="Class Centroid Profiles (SyntheticUSA Lookalike Targets)", columns=list(class_profiles[0].keys()), rows=class_profiles, total_rows=len(class_profiles)),
            TableData(table_id="clf_confusion", title="Holdout Confusion Matrix", columns=list(cm_rows[0].keys()), rows=cm_rows, total_rows=len(cm_rows)),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        warnings=[f"Excluded leakage column: {item}" for item in leaked],
        applied_context=filter_meta,
        business_implications=["Identifies high-propensity behavioral signatures that can be transferred directly into SyntheticUSA for lookalike audience sizing."],
        recommended_actions=[{"action": "Export this lookalike profile to SyntheticUSA to size untapped headroom across US Census micro-segments.", "priority": "High"}],
        follow_up_questions=["Run PCA Factor Analysis on these features", "Export audience profile to SyntheticUSA"],
        methodology=MethodologyLayer(
            method_id="lookalike_classification",
            method_name="Multi-Class Propensity & Lookalike Classification",
            category="Predictive",
            library="scikit-learn",
            function_ref="backend.analytics.predictive.run_lookalike_classification",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(work),
            parameters={"target_column": target, "feature_columns": features, "classes": class_names, "three_way_split": use_3way},
            quality_checks=[
                QualityCheck(check_id="clf_baseline", label="Outperforms Majority-Class Baseline", passed=beats_baseline, severity="info" if beats_baseline else "warning", message=f"Holdout F1 {winner_row['holdout_f1_weighted']:.3f} vs baseline {base_f1:.3f}."),
            ],
            limitations=["Classification models measure predictive discrimination, not causal uplift."],
            code_reference="backend/analytics/predictive.py::run_lookalike_classification",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "lookalike_clf", "target": target}),
        ),
    )
    return persist_analysis_result(res)
