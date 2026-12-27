"""Outcome-Based Verification Suite — Priority 4: Progressive Advanced Marketing Science (Newton-Compatible)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from backend.analytics.dispatcher import execute_registered_method
from backend.analytics.optimization import default_scenario_template, evaluate_and_optimize_scenario, predict_from_transferable_model
from backend.core.models import EvidentiaryClass, utc_now_iso
from backend.ingestion.service import ingest_dataframe, update_dataset_mappings
from backend.orchestration.ask_isaac import ask_isaac
from backend.reporting.exporter import build_validation_package
from backend.storage.database import db


def _create_temp_project(name: str) -> str:
    pid = db.new_id("proj")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, business_context_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (pid, name, "Priority 4 science test project", "{}", now, now),
        )
    return pid


def test_p4_bayesian_mmm_credible_intervals_calibration_and_scenario_transfer():
    """Verify Bayesian MCMC MMM recovers positive ROAS with ordered 90% CIs, accepts calibration priors, exports Newton metadata & transfers to Scenario Lab."""
    proj_id = _create_temp_project("P4 Bayesian MMM")
    rng = np.random.default_rng(77)
    n = 78
    dates = pd.date_range("2024-01-01", periods=n, freq="W-MON")
    t = np.arange(n, dtype=float)

    tv = rng.uniform(8_000, 22_000, size=n)
    search = rng.uniform(5_000, 15_000, size=n)
    display = rng.uniform(3_000, 10_000, size=n)

    def _ad(x: np.ndarray, a: float) -> np.ndarray:
        out = np.zeros_like(x)
        for i in range(len(x)):
            out[i] = x[i] + (a * out[i - 1] if i > 0 else 0.0)
        return out

    def _hill(x: np.ndarray, k: float, s: float) -> np.ndarray:
        return (x ** s) / (k ** s + x ** s)

    y = (
        90_000.0
        + 12_000.0 * np.sin(2.0 * np.pi * t / 52.0)
        + 75_000.0 * _hill(_ad(tv, 0.45), 25_000.0, 1.5)
        + 48_000.0 * _hill(_ad(search, 0.20), 12_000.0, 1.3)
        + 18_000.0 * _hill(_ad(display, 0.15), 8_000.0, 1.2)
        + rng.normal(0.0, 2_500.0, size=n)
    )
    df = pd.DataFrame({
        "week": dates.strftime("%Y-%m-%d"),
        "tv_spend": np.round(tv, 2),
        "search_spend": np.round(search, 2),
        "display_spend": np.round(display, 2),
        "revenue": np.round(y, 2),
    })
    ds = ingest_dataframe(proj_id, "P4 Bayesian MMM Panel", "p4_mmm.csv", "csv", df)
    update_dataset_mappings(
        ds["id"],
        [
            {"source_column": "week", "standard_field": "date", "confirmed": True},
            {"source_column": "tv_spend", "standard_field": "channel_spend", "confirmed": True},
            {"source_column": "search_spend", "standard_field": "channel_spend", "confirmed": True},
            {"source_column": "display_spend", "standard_field": "channel_spend", "confirmed": True},
            {"source_column": "revenue", "standard_field": "revenue", "confirmed": True},
        ],
        save_as_org_default=False,
    )

    res = execute_registered_method(
        ds["id"],
        "bayesian_mmm",
        {
            "target_column": "revenue",
            "channel_spend_columns": ["tv_spend", "search_spend", "display_spend"],
            "n_chains": 2,
            "n_draws": 240,
            "n_burn": 100,
            "calibration_priors": {"tv_spend": {"roas_mean": 3.0, "roas_sd": 0.4}},
        },
    )
    assert float(res.evidence_facts["bmmm_r2"].value) > 0.70
    rows = res.tables[0].rows
    assert len(rows) == 3
    for r in rows:
        assert r["roas_ci_90_low"] <= r["roas_mean"] <= r["roas_ci_90_high"]
        assert r["roas_mean"] >= 0.0
    assert any(r["channel"] == "tv_spend" and r["calibrated"] is True for r in rows)

    # Verify Newton Research Validation Package carries advanced_science_metadata
    pkg = build_validation_package(res.analysis_id, active_project_id=proj_id)
    sci_meta = pkg["diagnostics_and_quality_checks"]["advanced_science_metadata"]
    assert sci_meta["calibration_priors_applied"] == ["tv_spend"]
    assert "max_r_hat" in sci_meta and "min_ess" in sci_meta

    # Verify exact Scenario Lab transfer & evaluation
    assert res.transferable_model is not None
    tpl = default_scenario_template(dataset_id=ds["id"], model_payload=res.transferable_model)
    assert tpl["foundation"] == "Model-based"
    eval_out = evaluate_and_optimize_scenario({**tpl, "mode": "what_if"})
    assert eval_out["summary"]["current_total_outcome"] > 0


def test_p4_causal_dml_recovers_known_ate_and_heterogeneous_cate_and_rejects_missing_treatment():
    """Verify Double ML recovers known confounded ATE (~15.0) & positive CATE moderation by loyalty_score, and refuses missing treatment."""
    proj_id = _create_temp_project("P4 Causal DML")
    rng = np.random.default_rng(101)
    n = 450
    income = rng.normal(0.0, 1.0, size=n)
    loyalty = rng.normal(0.0, 1.0, size=n)
    age_z = rng.normal(0.0, 1.0, size=n)

    # Confounded treatment assignment depending on income & age
    propensity = 1.0 / (1.0 + np.exp(-(0.7 * income - 0.4 * age_z)))
    treat = (rng.random(n) < propensity).astype(int)
    # True heterogeneous treatment effect tau(X) = 15 + 10 * loyalty
    tau_true = 15.0 + 10.0 * loyalty
    y = 100.0 + 25.0 * income + 8.0 * loyalty - 6.0 * age_z + tau_true * treat + rng.normal(0.0, 4.0, size=n)

    df = pd.DataFrame({
        "income_score": np.round(income, 3),
        "loyalty_score": np.round(loyalty, 3),
        "age_z": np.round(age_z, 3),
        "promo_treated": treat,
        "revenue": np.round(y, 2),
    })
    ds = ingest_dataframe(proj_id, "P4 Confounded Promo Panel", "p4_dml.csv", "csv", df)

    # Strict precondition: missing treatment_column MUST raise HTTP 400 (no silent fallback)
    with pytest.raises(HTTPException) as exc:
        execute_registered_method(ds["id"], "causal_dml_hte", {"target_column": "revenue"})
    assert exc.value.status_code == 400

    res = execute_registered_method(
        ds["id"],
        "causal_dml_hte",
        {
            "treatment_column": "promo_treated",
            "target_column": "revenue",
            "covariate_columns": ["income_score", "loyalty_score", "age_z"],
        },
    )
    ate_hat = float(res.evidence_facts["dml_ate"].value)
    assert 10.0 <= ate_hat <= 20.0, f"Expected DML ATE near 15.0, got {ate_hat}"
    assert float(res.evidence_facts["dml_pval"].value) < 0.01
    assert res.classification == EvidentiaryClass.ESTIMATED

    # Verify heterogeneous uplift spread Q4 > Q1 and loyalty_score identified as top positive moderator
    tiers = res.tables[0].rows
    assert tiers[-1]["mean_cate"] > tiers[0]["mean_cate"] + 4.0
    het = res.tables[1].rows
    assert het[0]["covariate"] == "loyalty_score"
    assert het[0]["direction"] == "Higher Uplift"


def test_p4_shap_boosted_trees_exact_additivity_and_signed_direction():
    """Verify Boosted Trees + SHAP beats baseline, obeys exact Shapley efficiency axiom, and captures signed driver directions."""
    proj_id = _create_temp_project("P4 SHAP Explainability")
    rng = np.random.default_rng(202)
    n = 300
    promo = rng.uniform(10, 100, size=n)
    price_idx = rng.uniform(80, 140, size=n)
    noise = rng.normal(50, 15, size=n)
    y = 500.0 + 12.0 * promo - 5.5 * price_idx + 0.05 * (promo ** 2) + rng.normal(0.0, 15.0, size=n)

    df = pd.DataFrame({
        "promo_spend": np.round(promo, 2),
        "price_index": np.round(price_idx, 2),
        "noise_col": np.round(noise, 2),
        "sales": np.round(y, 2),
    })
    ds = ingest_dataframe(proj_id, "P4 SHAP Pricing & Promo", "p4_shap.csv", "csv", df)

    res = execute_registered_method(
        ds["id"],
        "shap_feature_attribution",
        {"target_column": "sales", "feature_columns": ["promo_spend", "price_index", "noise_col"]},
    )
    meta = res.applied_context["newton_science_metadata"]
    assert meta["beats_baseline"] is True
    assert meta["shap_additivity_error"] < 1e-4

    by_feat = {r["feature"]: r for r in res.tables[0].rows}
    assert by_feat["promo_spend"]["effect_direction"] == "Positive (+)"
    assert by_feat["price_index"]["effect_direction"] == "Negative (-)"
    assert by_feat["promo_spend"]["mean_abs_shap"] > by_feat["noise_col"]["mean_abs_shap"] * 3.0
    assert by_feat["price_index"]["mean_abs_shap"] > by_feat["noise_col"]["mean_abs_shap"] * 2.0


def test_p4_survival_bgnbd_clv_customer_level_and_rejects_aggregate():
    """Verify BG/NBD + Kaplan-Meier separates active vs lapsed customers and refuses aggregate campaign data."""
    proj_id = _create_temp_project("P4 Survival BG/NBD")

    # 1) Aggregate dataset without customer_id MUST be rejected (400)
    agg_df = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=30, freq="D").strftime("%Y-%m-%d"),
        "channel": ["Meta"] * 30,
        "revenue": np.linspace(1000, 2000, 30),
    })
    ds_agg = ingest_dataframe(proj_id, "Aggregate Campaign Only", "agg.csv", "csv", agg_df)
    with pytest.raises(HTTPException) as exc:
        execute_registered_method(ds_agg["id"], "survival_bgnbd_clv", {})
    assert exc.value.status_code == 400

    # 2) Customer-level transaction history with Active vs Lapsed cohorts
    rng = np.random.default_rng(303)
    start = pd.Timestamp("2024-01-01")
    rows = []
    # 30 active loyal customers buying regularly across 52 weeks
    for i in range(30):
        for wk in range(0, 52, 4):
            rows.append({
                "customer_id": f"ACTIVE_{i:02d}",
                "order_date": (start + pd.Timedelta(days=int(wk * 7 + rng.integers(0, 4)))).strftime("%Y-%m-%d"),
                "revenue": round(float(rng.uniform(80, 140)), 2),
            })
    # 30 lapsed customers who bought 2-3 times in Q1 2024 then stopped completely
    for i in range(30):
        for wk in (0, 3, 7):
            rows.append({
                "customer_id": f"LAPSED_{i:02d}",
                "order_date": (start + pd.Timedelta(days=int(wk * 7 + rng.integers(0, 3)))).strftime("%Y-%m-%d"),
                "revenue": round(float(rng.uniform(70, 120)), 2),
            })

    ds_tx = ingest_dataframe(proj_id, "Customer Orders Log", "orders.csv", "csv", pd.DataFrame(rows))
    res = execute_registered_method(ds_tx["id"], "survival_bgnbd_clv", {"horizon_days": 180})

    assert res.evidence_facts["bgnbd_customers"].value == 60
    assert float(res.evidence_facts["bgnbd_future_clv"].value) > 0.0
    # Kaplan-Meier survival curve starts at 100% and is monotonically non-increasing
    km_series = res.charts[0].echarts_option["series"][0]["data"]
    assert km_series[0] == 100.0
    assert all(km_series[i] >= km_series[i + 1] - 1e-6 for i in range(len(km_series) - 1))
    # Newton package carries fitted BG/NBD parameters
    pkg = build_validation_package(res.analysis_id, active_project_id=proj_id)
    assert set(pkg["diagnostics_and_quality_checks"]["advanced_science_metadata"]["bgnbd_params"].keys()) == {"r", "alpha", "a", "b"}


def test_p4_power_planner_clean_room_reach_curve_and_ask_routing():
    """Verify Power Planner monotonicity, Clean-Room Reach Curve exact recovery + transfer, and Ask Isaac P4 NL routing."""
    proj_id = _create_temp_project("P4 Power & Reach")
    rng = np.random.default_rng(404)
    spends = np.linspace(5_000, 120_000, 24)
    true_pop, true_k, true_g = 2_000_000.0, 0.0008, 0.65
    reach = true_pop * (1.0 - np.exp(-true_k * (spends ** true_g))) + rng.normal(0.0, 2_000.0, size=24)

    df = pd.DataFrame({
        "date": pd.date_range("2025-01-06", periods=24, freq="W-MON").strftime("%Y-%m-%d"),
        "spend": np.round(spends, 2),
        "reach": np.round(np.maximum(reach, 1000.0), 0),
        "revenue": np.round(spends * 2.8 + rng.normal(0, 8000, size=24), 2),
    })
    ds = ingest_dataframe(proj_id, "P4 Reach & Power", "p4_reach.csv", "csv", df)

    # 1) Experiment Power Planner
    pwr = execute_registered_method(ds["id"], "experiment_power_planner", {"target_column": "revenue", "target_mde_pct": 10.0, "power": 0.80})
    grid = pwr.tables[0].rows
    # Smaller MDE strictly requires more sample size; 90% power strictly requires more than 80% power
    for i in range(len(grid) - 1):
        assert grid[i]["total_n_power_80"] >= grid[i + 1]["total_n_power_80"]
        assert grid[i]["total_n_power_90"] > grid[i]["total_n_power_80"]

    # 2) Clean-Room Empirical Reach Saturation Curve + Exact Scenario Lab Transfer
    rc = execute_registered_method(ds["id"], "clean_room_reach_curve", {"addressable_population": true_pop})
    assert float(rc.evidence_facts["rc_r2"].value) > 0.99
    assert rc.transferable_model is not None and rc.transferable_model["curve_type"] == "Exponential Reach"
    pred_at_50k = predict_from_transferable_model(rc.transferable_model, {"spend": 50_000.0})
    expected_at_50k = true_pop * (1.0 - np.exp(-true_k * (50_000.0 ** true_g)))
    assert abs(pred_at_50k - expected_at_50k) / expected_at_50k < 0.02

    # 3) Ask Isaac Natural-Language Routing to Priority 4 Methods
    ask_pwr = ask_isaac(proj_id, ds["id"], "Run a power analysis to calculate sample size and MDE for a revenue test")
    assert ask_pwr["analysis"]["methodology"]["method_id"] == "experiment_power_planner"

    ask_rc = ask_isaac(proj_id, ds["id"], "Calibrate our clean room reach saturation curve and marginal cost per reach")
    assert ask_rc["analysis"]["methodology"]["method_id"] == "clean_room_reach_curve"
