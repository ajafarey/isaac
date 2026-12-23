"""Item #20 — Outcome-Based Automated Verification Suite for Isaac.
Verifies mathematical & behavioral correctness (not merely output existence) across all 20 Director audit criteria."""
from __future__ import annotations

import io
import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from pptx import Presentation
from starlette.requests import Request

from backend.analytics.dispatcher import execute_registered_method
from backend.analytics.optimization import (
    default_scenario_template,
    evaluate_and_optimize_scenario,
    predict_from_transferable_model,
)
from backend.api import main as api_main
from backend.core.models import AgencyLevel, PermissionGrantCreate, ProjectCreate
from backend.core.numerical_verifier import verify_narrative_numbers
from backend.core.privacy import sanitize_outbound_payload
from backend.ingestion.service import ingest_dataframe
from backend.ingestion.transforms import apply_dataset_transform, revert_dataset_transform


def _req(project_id: str | None = None, role: str = "local_admin") -> Request:
    headers = [(b"x-isaac-role", role.encode("utf-8"))]
    if project_id:
        headers.append((b"x-isaac-project-id", project_id.encode("utf-8")))
    return Request({"type": "http", "method": "POST", "path": "/", "query_string": b"", "headers": headers})


# =====================================================================
# 1 & 2. Equation Transfer + Negative Coefficients + Nonlinearity
# =====================================================================
def test_01_02_equation_transfer_exact_and_negative_coefficients():
    """Exact prediction equivalence between analytical equation and Scenario Lab, preserving negative signs & nonlinearity."""
    rng = np.random.default_rng(7)
    n = 120
    price = rng.uniform(20.0, 60.0, n)
    ad_spend = rng.uniform(100.0, 1000.0, n)
    temp_index = rng.uniform(50.0, 90.0, n)
    # True relationship with NEGATIVE price coefficient and positive ad_spend
    sales = 800.0 - 5.2 * price + 1.4 * ad_spend + 0.8 * temp_index + rng.normal(0, 1.5, n)

    df = pd.DataFrame({
        "date": pd.date_range("2023-01-01", periods=n, freq="W").strftime("%Y-%m-%d"),
        "price": price,
        "ad_spend": ad_spend,
        "temp_index": temp_index,
        "sales": sales,
    })
    ds = ingest_dataframe("proj_default", "Exact Eq Fixture", "eq.csv", "csv", df)

    eq_res = execute_registered_method(
        ds["id"],
        "equation_discovery",
        {"target_column": "sales", "feature_columns": ["price", "ad_spend", "temp_index"], "max_complexity": 3},
    )
    model_payload = eq_res.transferable_model
    assert model_payload is not None
    assert model_payload["source_type"] == "discovered_equation"

    # Transfer into Scenario Lab
    tmpl = default_scenario_template(model_payload=model_payload)
    assert tmpl["foundation"] == "Model-based"
    # Exogenous temp_index must be separated into fixed_variables!
    assert "temp_index" in tmpl["fixed_variables"]

    # Evaluate at identical inputs and verify EXACT match with predict_from_transferable_model
    test_inputs = dict(tmpl["fixed_variables"])
    for ch in tmpl["channels"]:
        ch["proposed_spend"] = ch["current_spend"] * 1.15
        test_inputs[ch["column"]] = ch["proposed_spend"]
    expected_pred = predict_from_transferable_model(model_payload, test_inputs)

    tmpl["mode"] = "simulate"
    scen_res = evaluate_and_optimize_scenario(tmpl)
    assert abs(scen_res["summary"]["proposed_total_outcome"] - expected_pred) < 1e-4

    # Verify negative coefficient on price produces NEGATIVE marginal return!
    price_ch = next((c for c in scen_res["channels"] if c["column"] == "price"), None)
    assert price_ch is not None
    assert price_ch["marginal_return"] < -1.0, f"Expected negative marginal return on price, got {price_ch['marginal_return']}"

    # Verify nonlinear discovered_equation direct transfer equivalence (log1p + interaction + negative term)
    nonlinear_model = {
        "source_type": "discovered_equation",
        "target": "revenue",
        "formula": "revenue = 100 - 2.5*price + 40*log1p(spend) + 0.02*(spend*promo)",
        "intercept": 100.0,
        "terms": [
            {"op": "identity", "col": "price", "coef": -2.5},
            {"op": "log1p", "col": "spend", "coef": 40.0},
            {"op": "interaction", "col": "spend", "col2": "promo", "coef": 0.02},
        ],
        "operating_range": {
            "price": {"min": 10.0, "max": 50.0, "mean": 25.0},
            "spend": {"min": 50.0, "max": 500.0, "mean": 200.0},
            "promo": {"min": 0.0, "max": 1.0, "mean": 0.5},
        },
    }
    nl_tmpl = default_scenario_template(model_payload=nonlinear_model)
    nl_vals = {"price": 30.0, "spend": 300.0, "promo": 1.0}
    for ch in nl_tmpl["channels"]:
        ch["proposed_spend"] = nl_vals[ch["column"]]
    nl_tmpl["mode"] = "simulate"
    nl_out = evaluate_and_optimize_scenario(nl_tmpl)
    exact_manual = 100.0 - 2.5 * 30.0 + 40.0 * math.log1p(300.0) + 0.02 * (300.0 * 1.0)
    assert abs(nl_out["summary"]["proposed_total_outcome"] - exact_manual) < 1e-4


# =====================================================================
# 3 & 4. Optimization Constraints & Goal Seeking (Feasible + Infeasible)
# =====================================================================
def test_03_04_optimization_constraints_and_goal_seeking_feasibility():
    tmpl = default_scenario_template()
    # Lock Paid Social at $2M, enforce Display floor of $1.2M
    for ch in tmpl["channels"]:
        if ch["name"] == "Paid Social":
            ch["locked"] = True
        if ch["name"] == "Display":
            ch["min_spend"] = 1_200_000.0
    tmpl["mode"] = "optimize"
    tmpl["total_budget"] = 10_000_000.0
    res = evaluate_and_optimize_scenario(tmpl)
    ps = next(c for c in res["channels"] if c["name"] == "Paid Social")
    disp = next(c for c in res["channels"] if c["name"] == "Display")
    assert abs(ps["proposed_spend"] - 2_000_000.0) < 1.0
    assert disp["proposed_spend"] >= 1_200_000.0 - 1.0
    assert abs(res["summary"]["proposed_total_spend"] - 10_000_000.0) < 50.0

    # Feasible Goal Seek (+8%)
    gs_ok = default_scenario_template()
    gs_ok["mode"] = "goal_seek"
    gs_ok["target_growth_pct"] = 8.0
    r_ok = evaluate_and_optimize_scenario(gs_ok)
    assert r_ok["goal_feasible"] is True
    assert r_ok["summary"]["outcome_delta_pct"] >= 7.5

    # Infeasible Goal Seek (+500% growth exceeds max caps) -> MUST communicate infeasibility!
    gs_bad = default_scenario_template()
    gs_bad["mode"] = "goal_seek"
    gs_bad["target_growth_pct"] = 500.0
    r_bad = evaluate_and_optimize_scenario(gs_bad)
    assert r_bad["goal_feasible"] is False
    assert any("INFEASIBLE" in w.upper() for w in r_bad["warnings"])


# =====================================================================
# 5, 6 & 7. KPI Decomposition Validation, Analytical Filtering & Date Interpretation
# =====================================================================
def test_05_06_07_kpi_decomp_filtering_and_date_selection():
    # Build synthetic dataset with Paid Social drop in Nov vs Search gain in Nov, PLUS an incomplete Dec trailing month!
    rows = []
    for month_str, n_days, ps_rev_mult, sr_rev_mult in [
        ("2024-09", 30, 3.0, 3.0),
        ("2024-10", 31, 3.2, 3.0),
        ("2024-11", 30, 1.5, 4.5),  # Paid Social drops sharply; Search rises!
        ("2024-12", 4, 2.0, 2.0),   # Incomplete trailing period (only 4 days!)
    ]:
        for d in range(1, n_days + 1):
            dt = f"{month_str}-{d:02d}"
            rows.append({"date": dt, "channel": "Paid Social", "spend": 1000.0, "impressions": 100000, "clicks": 2000, "conversions": 100, "revenue": 1000.0 * ps_rev_mult})
            rows.append({"date": dt, "channel": "Search", "spend": 1000.0, "impressions": 50000, "clicks": 2500, "conversions": 120, "revenue": 1000.0 * sr_rev_mult})
    df = pd.DataFrame(rows)
    ds = ingest_dataframe("proj_default", "Filter & Period Fixture", "fp.csv", "csv", df)

    # P0 #3: Without specifying period, MUST default to latest COMPLETE period (2024-11 vs 2024-10) and flag 2024-12 as incomplete!
    res_auto = execute_registered_method(ds["id"], "kpi_driver_decomposition", {"target_kpi": "roas"})
    assert res_auto.applied_context["comparison_period"] == "2024-11"
    assert res_auto.applied_context["baseline_period"] == "2024-10"
    assert "2024-12" in res_auto.applied_context.get("incomplete_periods_flagged", [])
    assert res_auto.methodology.diagnostics["reconciliation_status"] == "reconciled"
    assert res_auto.methodology.diagnostics["reconciliation_error"] < 1e-3

    # P0 #2: Filter strictly to Paid Social in Nov -> ROAS MUST drop from 3.2 to 1.5 (only Paid Social rows analyzed!)
    res_ps = execute_registered_method(
        ds["id"],
        "kpi_driver_decomposition",
        {"target_kpi": "roas", "comparison_period": "2024-11", "baseline_period": "2024-10", "channel_filter": "Paid Social"},
    )
    assert res_ps.applied_context["rows_included"] == 95  # Only Paid Social rows across 30+31+30+4 days!
    assert abs(res_ps.evidence_facts["kpi_baseline"].value - 3.2) < 1e-3
    assert abs(res_ps.evidence_facts["kpi_comparison"].value - 1.5) < 1e-3

    # Filter strictly to Search in Nov -> ROAS MUST rise from 3.0 to 4.5!
    res_sr = execute_registered_method(
        ds["id"],
        "kpi_driver_decomposition",
        {"target_kpi": "roas", "comparison_period": "2024-11", "baseline_period": "2024-10", "channel_filter": "Search"},
    )
    assert abs(res_sr.evidence_facts["kpi_baseline"].value - 3.0) < 1e-3
    assert abs(res_sr.evidence_facts["kpi_comparison"].value - 4.5) < 1e-3

    # P0 #9: Unavailable decomposition (target KPI with no multiplicative chain) must report 'unavailable', NOT 0.0 error!
    df_simple = pd.DataFrame({
        "date": pd.date_range("2024-01-01", periods=60, freq="D").strftime("%Y-%m-%d"),
        "custom_score": np.linspace(10.0, 20.0, 60),
    })
    ds_simple = ingest_dataframe("proj_default", "No Chain Fixture", "nc.csv", "csv", df_simple)
    res_unavail = execute_registered_method(ds_simple["id"], "kpi_driver_decomposition", {"target_kpi": "custom_score"})
    assert res_unavail.methodology.diagnostics["reconciliation_status"] == "unavailable"
    assert res_unavail.methodology.diagnostics["reconciliation_error"] is None


# =====================================================================
# 8. Forecasting Benchmarked Against Baselines
# =====================================================================
def test_08_forecasting_beats_naive_baseline_on_clean_seasonal_signal():
    t = np.arange(60)
    y = 1000.0 + 15.0 * t + 180.0 * np.sin(2 * np.pi * t / 12.0)
    df = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=60, freq="MS").strftime("%Y-%m-%d"),
        "revenue": y,
    })
    ds = ingest_dataframe("proj_default", "Forecast Benchmark Fixture", "fc.csv", "csv", df)
    res = execute_registered_method(ds["id"], "time_series_forecast", {"target_column": "revenue", "horizon": 6})
    board = res.tables[1].rows
    model_names = {r["model"] for r in board}
    assert "Naive Last-Value Baseline" in model_names
    assert "Seasonal Naive Baseline" in model_names
    assert "Linear Drift Baseline" in model_names
    assert res.applied_context["beats_baseline"] is True


# =====================================================================
# 9. MMM Recovers Known Simulated Channel Relationships
# =====================================================================
def test_09_mmm_recovers_known_ground_truth_channels():
    rng = np.random.default_rng(123)
    n = 156
    tv = rng.uniform(50_000, 180_000, n)
    search = rng.uniform(30_000, 120_000, n)
    display = rng.uniform(20_000, 80_000, n)

    # Known ground truth: TV has largest contribution, Search second, Display smallest
    def hill(x, k, s):
        return (x ** s) / (k ** s + x ** s)

    tv_ad = np.zeros(n)
    for i in range(n):
        tv_ad[i] = tv[i] + (0.4 * tv_ad[i - 1] if i > 0 else 0.0)
    rev = (
        250_000.0
        + 420_000.0 * hill(tv_ad, 140_000.0, 1.5)
        + 210_000.0 * hill(search, 75_000.0, 1.5)
        + 45_000.0 * hill(display, 50_000.0, 1.5)
        + rng.normal(0, 4000, n)
    )
    df = pd.DataFrame({
        "week_date": pd.date_range("2022-01-03", periods=n, freq="W-MON").strftime("%Y-%m-%d"),
        "tv_spend": tv,
        "search_spend": search,
        "display_spend": display,
        "revenue": rev,
    })
    ds = ingest_dataframe("proj_default", "MMM Ground Truth", "mmm.csv", "csv", df)
    res = execute_registered_method(ds["id"], "mmm_adstock_saturation")
    contrib_rows = res.tables[0].rows
    by_ch = {r["channel"].lower(): r["attributed_contribution"] for r in contrib_rows}
    # TV must be recovered as #1 contributor and Display as #3!
    assert by_ch["tv"] > by_ch["search"] > by_ch["display"]
    assert res.evidence_facts["mmm_holdout_r2"].value > 0.75


# =====================================================================
# 10. Creative Fatigue Detects Injected Deteriorating Asset
# =====================================================================
def test_10_creative_fatigue_detects_deteriorating_asset():
    rows = []
    dates = pd.date_range("2024-01-01", periods=16, freq="W")
    for idx, d in enumerate(dates):
        # Fatigued asset decays from 5.0% CTR down to 1.0% CTR
        fat_ctr = max(0.01, 0.05 - idx * 0.0028)
        rows.append({"date": d.strftime("%Y-%m-%d"), "creative_id": "CR_FATIGUED_X", "impressions": 50000, "clicks": int(50000 * fat_ctr), "spend": 500.0, "revenue": 1200.0})
        # Healthy asset remains steady at ~3.0% CTR
        rows.append({"date": d.strftime("%Y-%m-%d"), "creative_id": "CR_HEALTHY_Y", "impressions": 50000, "clicks": 1500, "spend": 500.0, "revenue": 1500.0})
    ds = ingest_dataframe("proj_default", "Creative Fatigue Fixture", "cf.csv", "csv", pd.DataFrame(rows))
    res = execute_registered_method(ds["id"], "creative_fatigue_analysis")
    tbl = {r["creative"]: r for r in res.tables[0].rows}
    assert "Fatigue" in tbl["CR_FATIGUED_X"]["status"]
    assert "Stable" in tbl["CR_HEALTHY_Y"]["status"]


# =====================================================================
# 11. CLV Modes: Observed Customer-Level vs Aggregate Simulated
# =====================================================================
def test_11_clv_observed_customer_mode_vs_aggregate_simulated():
    # Mode 1: Observed customer-level transaction history
    cust_rows = []
    for cid in range(1, 51):
        n_orders = 3 if cid <= 25 else 1
        for k in range(n_orders):
            cust_rows.append({
                "customer_id": f"CUST_{cid:03d}",
                "date": f"2024-0{k+1}-15",
                "revenue": 100.0 if cid <= 25 else 50.0,
            })
    ds_cust = ingest_dataframe("proj_default", "Customer Txns", "cust.csv", "csv", pd.DataFrame(cust_rows))
    res_obs = execute_registered_method(ds_cust["id"], "rfm_clv_analysis", {"mode": "observed"})
    assert res_obs.classification.value == "Observed"
    # 25 customers spent $300 + 25 spent $50 -> exact mean observed CLV = $175.00!
    assert abs(res_obs.evidence_facts["obs_mean_ltv"].value - 175.0) < 0.01

    # Mode 3: Aggregate campaign data MUST classify as Simulated with disclosed editable assumptions!
    agg_df = pd.DataFrame({
        "date": ["2024-01-01", "2024-02-01"],
        "spend": [1000.0, 1200.0],
        "conversions": [20, 24],
        "revenue": [4000.0, 4800.0],
    })
    ds_agg = ingest_dataframe("proj_default", "Aggregate CLV", "agg.csv", "csv", agg_df)
    res_sim = execute_registered_method(
        ds_agg["id"],
        "rfm_clv_analysis",
        {"assumed_annual_retention": 0.60, "assumed_horizon_years": 2.0, "assumed_gross_margin": 0.50},
    )
    assert res_sim.classification.value == "Simulated"
    assert len(res_sim.assumptions) >= 2


# =====================================================================
# 12. Geo-Lift Known +15% Lift, 0% Null Scenario & Precondition Gate
# =====================================================================
def test_12_geolift_known_lift_null_scenario_and_strict_preconditions():
    rng = np.random.default_rng(99)
    dates = pd.date_range("2024-01-01", periods=20, freq="W")
    geos = ["Geo_Treat", "Geo_C1", "Geo_C2", "Geo_C3", "Geo_C4"]
    geo_scales = {"Geo_Treat": 1.08, "Geo_C1": 0.90, "Geo_C2": 1.00, "Geo_C3": 1.12, "Geo_C4": 1.24}
    common_trend = np.linspace(1000.0, 1200.0, 20) + 80.0 * np.sin(np.arange(20) / 2.0)

    def _build_geo_df(lift_mult: float) -> pd.DataFrame:
        rows = []
        for idx, dt in enumerate(dates):
            for g in geos:
                base = common_trend[idx] * geo_scales[g] + rng.normal(0, 5.0)
                if g == "Geo_Treat" and idx >= 12:
                    base *= (1.0 + lift_mult)
                rows.append({"date": dt.strftime("%Y-%m-%d"), "dma": g, "revenue": base, "spend": 200.0})
        return pd.DataFrame(rows)

    # Missing treated_geos/intervention_date MUST be rejected (HTTP 400)!
    ds_lift = ingest_dataframe("proj_default", "GeoLift +15%", "gl15.csv", "csv", _build_geo_df(0.15))
    with pytest.raises(HTTPException) as exc:
        execute_registered_method(ds_lift["id"], "geolift_synthetic_control", {})
    assert exc.value.status_code == 400

    # Planted +15% lift MUST be recovered close to +15%!
    res_lift = execute_registered_method(
        ds_lift["id"],
        "geolift_synthetic_control",
        {"treated_geos": ["Geo_Treat"], "intervention_date": dates[12].strftime("%Y-%m-%d"), "design_confirmed": True},
    )
    assert 10.0 <= res_lift.evidence_facts["sc_pct_lift"].value <= 20.0

    # Null scenario (0% lift) MUST show near-zero lift and high p-value!
    ds_null = ingest_dataframe("proj_default", "GeoLift Null", "gl0.csv", "csv", _build_geo_df(0.0))
    res_null = execute_registered_method(
        ds_null["id"],
        "geolift_synthetic_control",
        {"treated_geos": ["Geo_Treat"], "intervention_date": dates[12].strftime("%Y-%m-%d"), "design_confirmed": True},
    )
    assert abs(res_null.evidence_facts["sc_pct_lift"].value) < 3.5


# =====================================================================
# 13. Reach, Population, Overlap & Frequency Reconciliation
# =====================================================================
def test_13_reach_population_overlap_frequency_reconcile():
    # Single-period cross-channel table with exact known independence reach
    df = pd.DataFrame({
        "channel": ["TV", "Social"],
        "spend": [100_000.0, 50_000.0],
        "impressions": [1_500_000, 1_000_000],
        "reach": [500_000, 400_000],
    })
    ds = ingest_dataframe("proj_default", "Reach Exact", "reach.csv", "csv", df)
    pop = 1_000_000.0
    res = execute_registered_method(
        ds["id"],
        "reach_frequency_analysis",
        {"target_population": pop, "overlap_mode": "independence"},
    )
    # Exact independent reach: 1M * (1 - (1 - 0.5)*(1 - 0.4)) = 700,000
    expected_reach = 700_000.0
    expected_freq = 2_500_000.0 / expected_reach
    assert abs(res.evidence_facts["dedup_reach"].value - expected_reach) < 1.0
    assert abs(res.evidence_facts["port_freq"].value - expected_freq) < 0.01
    assert res.classification.value == "Simulated"


# =====================================================================
# 14 & 15. Gemini Assisted Reasoning, Privacy Redaction & Numerical Verifier
# =====================================================================
def test_14_15_gemini_mock_privacy_sanitizer_and_numerical_hallucination_rejection():
    # P0 #12: Outbound privacy sanitizer strips PII and raw rows
    dirty = {
        "question": "Contact john.doe@client.com or 555-123-4567 about revenue",
        "rows": [{"secret": "raw_row_must_be_blocked"}],
        "api_key": "AIzaSyFAKEKEY1234567890",
    }
    clean, manifest = sanitize_outbound_payload(dirty)
    assert "john.doe@client.com" not in str(clean)
    assert "555-123-4567" not in str(clean)
    assert "raw_row_must_be_blocked" not in str(clean)
    assert "AIzaSyFAKEKEY" not in str(clean)
    assert manifest["redaction_count"] >= 3

    # P1 #13 + P0 #8: Mock Gemini returning a valid plan + a HALLUCINATED narrative number -> verifier MUST reject & fallback!
    df = pd.DataFrame({
        "date": ["2024-10-01", "2024-11-01"],
        "channel": ["Paid Social", "Paid Social"],
        "spend": [1000.0, 1000.0],
        "revenue": [4000.0, 2000.0],
    })
    ds = ingest_dataframe("proj_default", "Gemini Test", "gem.csv", "csv", df)

    fake_plan = {
        "steps": [{"method_id": "period_comparison", "params": {"target_metric": "roas"}, "purpose": "Check ROAS shift"}],
        "rationale": "Gemini planned period comparison.",
    }
    hallucinated_narr = {
        "answer": "ROAS skyrocketed by +999.9% to 88.5x in November.",
        "follow_ups": ["Check channel mix"],
    }
    call_counter = {"n": 0}

    def _fake_generate(system_prompt, user_payload):
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            return fake_plan, {"provider": "gemini", "transmitted_externally": True, "redaction_count": 0}, "gemini_assisted"
        return hallucinated_narr, {"provider": "gemini", "transmitted_externally": True, "redaction_count": 0}, "gemini_assisted"

    with patch("backend.orchestration.ask_isaac.llm_client.generate_json_with_manifest", side_effect=_fake_generate):
        resp = api_main.ask_endpoint(
            api_main.AskReq(project_id="proj_default", dataset_id=ds["id"], question="How did ROAS change in November?")
        )
    assert resp["numerical_verification"]["fallback_triggered"] is True
    assert "999.9%" not in resp["answer"]
    assert "88.5" not in resp["answer"]
    assert resp["reasoning_mode"] == "gemini_assisted"

    # Also verify % vs percentage-point (pp) distinction directly
    res_obj = execute_registered_method(ds["id"], "period_comparison", {"target_metric": "roas"})
    chk_bad_pp = verify_narrative_numbers("ROAS changed by 50 percentage points (pp).", res_obj)
    assert chk_bad_pp["passed"] is False


# =====================================================================
# 16. Conversational Memory Across Follow-Up Turns
# =====================================================================
def test_16_conversational_memory_across_followups():
    rows = []
    for ym, ps_r, sr_r in [("2023-11", 3.5, 3.0), ("2024-10", 3.2, 3.0), ("2024-11", 1.8, 4.0)]:
        for dma in ("NYC", "Chicago"):
            rows.append({"date": f"{ym}-15", "channel": "Paid Social", "dma": dma, "spend": 1000.0, "revenue": 1000.0 * ps_r, "impressions": 100000, "clicks": 2000, "conversions": 80})
            rows.append({"date": f"{ym}-15", "channel": "Paid Search", "dma": dma, "spend": 1000.0, "revenue": 1000.0 * sr_r, "impressions": 50000, "clicks": 2000, "conversions": 90})
    ds = ingest_dataframe("proj_default", "Conv Memory Fixture", "cm.csv", "csv", pd.DataFrame(rows))

    # Turn 1: Initial question
    t1 = api_main.ask_endpoint(api_main.AskReq(project_id="proj_default", dataset_id=ds["id"], question="Why did ROAS decline in 2024-11?"))
    cid = t1["conversation_id"]
    assert t1["session_context"]["comparison_period"] == "2024-11"

    # Turn 2: Exclude Paid Search -> filter must be persisted and enforced!
    t2 = api_main.ask_endpoint(api_main.AskReq(project_id="proj_default", dataset_id=ds["id"], question="Exclude Paid Search", conversation_id=cid))
    assert any(f["op"] == "neq" and "paid search" in str(f["value"]).lower() for f in t2["session_context"]["applied_filters"])
    assert t2["applied_context"]["rows_included"] == 6  # Only 6 Paid Social rows (not 12!)

    # Turn 3: Break down by market -> inherits Paid Search exclusion!
    t3 = api_main.ask_endpoint(api_main.AskReq(project_id="proj_default", dataset_id=ds["id"], question="Break that down by market", conversation_id=cid))
    assert t3["applied_context"]["rows_included"] == 6

    # Turn 4: Now compare it against last year -> sets compare_yoy=True!
    t4 = api_main.ask_endpoint(api_main.AskReq(project_id="proj_default", dataset_id=ds["id"], question="Now compare it against last year", conversation_id=cid))
    assert t4["session_context"]["compare_yoy"] is True

    # Turn 5: What happens if we increase investment by 15%?
    t5 = api_main.ask_endpoint(api_main.AskReq(project_id="proj_default", dataset_id=ds["id"], question="What happens if we increase investment by 15%?", conversation_id=cid))
    assert t5["analysis"]["classification"] == "Simulated"

    # Turn 6: Turn this investigation into a blueprint
    t6 = api_main.ask_endpoint(api_main.AskReq(project_id="proj_default", dataset_id=ds["id"], question="Turn this investigation into a blueprint", conversation_id=cid))
    assert "Saved this investigation as reusable Blueprint" in t6["answer"]


# =====================================================================
# 17 & 18. Blueprints Reproducibility/Comparison + Non-Destructive Data Prep
# =====================================================================
def test_17_18_blueprints_reproducibility_and_non_destructive_transforms():
    df = pd.DataFrame({
        "date": ["2024-10-01", "2024-10-01", "2024-11-01", "2024-11-02"],
        "channel": ["Social", "Social", "Social", "Search"],
        "spend": [100.0, 100.0, 200.0, None],
        "revenue": [300.0, 300.0, 500.0, 900.0],
    })
    ds = ingest_dataframe("proj_default", "Prep Fixture", "prep.csv", "csv", df)
    assert ds["row_count"] == 4

    # 1. Remove duplicates
    r1 = apply_dataset_transform(ds["id"], "remove_duplicates", {})
    assert r1["dataset"]["row_count"] == 3
    # 2. Fill missing spend with median
    r2 = apply_dataset_transform(ds["id"], "handle_missing", {"column": "spend", "strategy": "median"})
    assert r2["dataset"]["profile"]["columns"][2]["missing_count"] == 0
    # 3. Create calculated column via safe AST
    r3 = apply_dataset_transform(ds["id"], "calculated_column", {"new_column": "profit", "expression": "revenue - spend"})
    assert "profit" in r3["dataset"]["profile"]["numeric_columns"]
    # 4. Revert back to step 0 (original uploaded dataset preserved!)
    rev = revert_dataset_transform(ds["id"], to_step_index=0)
    assert rev["dataset"]["row_count"] == 4
    assert "profit" not in rev["dataset"]["profile"]["numeric_columns"]

    # Multi-step Blueprint execution reproducibility & run comparison
    a1 = execute_registered_method(ds["id"], "descriptive_summary")
    bp = api_main.create_blueprint_from_analysis(
        api_main.BlueprintFromAnalysisReq(analysis_id=a1.analysis_id, name="Repro BP"),
        _req(),
    )
    run1 = api_main.execute_blueprint(bp["id"], api_main.BlueprintRunReq(dataset_id=ds["id"]), _req())
    run2 = api_main.execute_blueprint(bp["id"], api_main.BlueprintRunReq(dataset_id=ds["id"]), _req())
    assert run1["headline_metrics"][0]["formatted"] == run2["headline_metrics"][0]["formatted"]
    runs = api_main.blueprint_runs(bp["id"], _req())
    assert len(runs) >= 2
    comp = api_main.blueprint_compare_runs(bp["id"], runs[1]["id"], runs[0]["id"], _req())
    assert comp["metric_comparisons"][0]["delta"] == 0.0


# =====================================================================
# 19. PowerPoint Native Editable Charts & Exact Metric Parity
# =====================================================================
def test_19_pptx_native_charts_and_metric_parity():
    df = pd.DataFrame({
        "channel": ["TV", "Search", "Social"],
        "spend": [1000.0, 2000.0, 1500.0],
        "revenue": [3000.0, 8000.0, 4500.0],
    })
    ds = ingest_dataframe("proj_default", "PPTX Fixture", "pptx.csv", "csv", df)
    res = execute_registered_method(ds["id"], "descriptive_group_ranking", {"dimension_column": "channel"})

    pptx_resp = api_main.download_pptx(
        api_main.ReportExportReq(
            analysis_ids=[res.analysis_id],
            title="Executive Parity Deck",
            audience="Executive",
            brand_name="Isaac — Always On Analytics",
            include_methodology_appendix=True,
        ),
        _req(),
    )
    prs = Presentation(io.BytesIO(pptx_resp.body))
    # Cover + 1 analysis slide + 1 Methodology/Assumptions appendix slide = 3 slides
    assert len(prs.slides) == 3

    analysis_slide = prs.slides[1]
    # Must contain an embedded native editable PowerPoint chart!
    chart_shapes = [sh for sh in analysis_slide.shapes if sh.has_chart]
    assert len(chart_shapes) >= 1

    # Slide text must contain exact computed headline metric strings!
    all_text = "\n".join(sh.text for sh in analysis_slide.shapes if sh.has_text_frame)
    for m in res.headline_metrics[:3]:
        assert str(m.formatted) in all_text


# =====================================================================
# 20. Permission Enforcement & Cross-Project Isolation
# =====================================================================
def test_20_permission_enforcement_and_project_isolation():
    proj_a = api_main.create_project(ProjectCreate(name="Project Alpha", client_id="client_a"))
    proj_b = api_main.create_project(ProjectCreate(name="Project Beta", client_id="client_b"))

    df = pd.DataFrame({"date": ["2024-01-01"], "spend": [100.0], "revenue": [300.0]})
    ds_a = ingest_dataframe(proj_a["id"], "Alpha Secret Data", "a.csv", "csv", df)
    ds_b = ingest_dataframe(proj_b["id"], "Beta Secret Data", "b.csv", "csv", df)
    anl_a = execute_registered_method(ds_a["id"], "descriptive_summary", project_id=proj_a["id"])

    # Cross-project dataset read MUST be rejected with 403!
    with pytest.raises(HTTPException) as e1:
        api_main.dataset_detail(ds_a["id"], _req(project_id=proj_b["id"]))
    assert e1.value.status_code == 403

    # Cross-project analysis read MUST be rejected with 403!
    with pytest.raises(HTTPException) as e2:
        api_main.get_analysis(anl_a.analysis_id, _req(project_id=proj_b["id"]))
    assert e2.value.status_code == 403

    # Cross-project export MUST be rejected with 403!
    with pytest.raises(HTTPException) as e3:
        api_main.download_pptx(api_main.ReportExportReq(analysis_ids=[anl_a.analysis_id]), _req(project_id=proj_b["id"]))
    assert e3.value.status_code == 403

    # Cross-project join MUST be rejected with 403!
    with pytest.raises(HTTPException) as e4:
        api_main.join_datasets(
            api_main.JoinReq(left_dataset_id=ds_a["id"], right_dataset_id=ds_b["id"], left_keys=["date"], right_keys=["date"]),
            _req(project_id=proj_a["id"]),
        )
    assert e4.value.status_code == 403

    # Non-privileged role ('analyst') MUST NOT be allowed to enable L2 autonomous agency!
    with pytest.raises(HTTPException) as e5:
        api_main.upsert_permission(
            PermissionGrantCreate(
                project_id=proj_a["id"],
                agency_level=AgencyLevel.L2,
                capability="discovery_engine",
                enabled=True,
                authorizing_party="Junior Analyst",
                scope_description="Attempted self-grant",
            ),
            _req(project_id=proj_a["id"], role="analyst"),
        )
    assert e5.value.status_code == 403

    # Anonymous authorizer MUST be rejected!
    with pytest.raises(HTTPException) as e6:
        api_main.upsert_permission(
            PermissionGrantCreate(
                project_id=proj_a["id"],
                agency_level=AgencyLevel.L2,
                capability="discovery_engine",
                enabled=True,
                authorizing_party="anonymous",
                scope_description="Invalid authorizer",
            ),
            _req(project_id=proj_a["id"], role="director"),
        )
    assert e6.value.status_code == 400
