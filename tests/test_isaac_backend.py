"""Comprehensive automated verification suite for Isaac (§16):
Covers ingestion (52k+ rows), profiling, semantic mapping, ratio aggregation accuracy,
join inflation warnings, Explore & Discovery Engine, KPI Driver Decomposition exact reconciliation,
Regression/Curve Fitting, Equation Discovery -> Scenario Lab transfer, Forecasting, ML, Clustering,
MMM, Synthetic Control, A/B SRM gate, Ask Isaac, Blueprints, XLSX/PPTX/Validation exports, and L0-L5 permissions."""
from __future__ import annotations

import io
import json
import openpyxl
import pytest
from fastapi import HTTPException

from backend.api import main as api_main
from backend.core.models import AgencyLevel, PermissionGrantCreate


@pytest.fixture(scope="module")
def loaded_datasets() -> dict[str, dict]:
    wk = api_main.load_sample_dataset("proj_default", sample="weekly_media_sales_3yr")
    d50 = api_main.load_sample_dataset("proj_default", sample="daily_campaign_50k")
    dma = api_main.load_sample_dataset("proj_default", sample="dma_market_reference")
    return {"weekly": wk, "daily_50k": d50, "dma_ref": dma}


def test_health_and_four_registries():
    body = api_main.health()
    assert body["status"] == "ok"
    assert body["registries"]["semantic_concepts"] >= 20
    assert body["registries"]["metrics"] >= 15
    assert body["registries"]["business_questions"] >= 15
    assert body["registries"]["methodologies"] >= 20

    regs = api_main.get_registries()
    assert "kpi_driver_decomposition" in regs["methodologies"]
    assert "equation_discovery" in regs["methodologies"]


def test_50k_ingestion_profiling_and_pagination(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]
    assert d50["row_count"] >= 50000
    prof = d50["profile"]
    # Must detect planted duplicate rows, missing values, missing date gaps, and outliers
    assert prof["duplicate_rows"] == 120
    assert prof["time_profile"]["missing_periods_count"] == 3
    assert len(prof["quality_warnings"]) >= 4

    # Server-side DuckDB pagination & sorting
    p_data = api_main.dataset_rows(d50["id"], offset=0, limit=25, sort_by="revenue", sort_dir="desc")
    assert p_data["total_rows"] == d50["row_count"]
    assert len(p_data["rows"]) == 25
    assert p_data["rows"][0]["revenue"] >= p_data["rows"][-1]["revenue"]


def test_audited_join_clean_and_inflation_warning(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]
    dma = loaded_datasets["dma_ref"]

    # Clean N:1 join should have 0 inflation
    j_clean = api_main.join_datasets(
        api_main.JoinReq(
            left_dataset_id=d50["id"],
            right_dataset_id=dma["id"],
            left_keys=["dma"],
            right_keys=["dma"],
            join_type="left",
            materialize=False,
        )
    )
    assert j_clean["cardinality"] == "N:1"
    assert j_clean["has_inflation_risk"] is False
    assert j_clean["result_rows"] == d50["row_count"]

    # Intentional N:M inflating join (joining dma_ref against daily_50k without pre-aggregation!)
    j_bad = api_main.join_datasets(
        api_main.JoinReq(
            left_dataset_id=dma["id"],
            right_dataset_id=d50["id"],
            left_keys=["dma"],
            right_keys=["dma"],
            join_type="left",
            aggregate_right_before_join=False,
            materialize=False,
        )
    )
    assert j_bad["has_inflation_risk"] is True
    assert len(j_bad["inflation_warnings"]) >= 1


def test_explore_and_discovery_engine_and_permission_enforcement(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]
    e_data = api_main.explore_dataset(d50["id"])
    assert len(e_data["headline_kpis"]) >= 6
    assert len(e_data["eligibility"]["available"]) >= 10
    assert len(e_data["suggested_questions"]) >= 4

    # User-initiated Discovery (L0) MUST succeed
    disc = api_main.discover_dataset(d50["id"], api_main.DiscoverReq(autonomous=False))
    assert disc["discovery_count"] >= 3

    # Autonomous Discovery (L2) MUST be blocked by default (§8 Permissioned Agency)!
    with pytest.raises(HTTPException) as exc_info:
        api_main.discover_dataset(d50["id"], api_main.DiscoverReq(autonomous=True))
    assert exc_info.value.status_code == 403

    # Authorizing L2 explicitly with authorizing_party + scope unlocks it, and revoking blocks it again!
    grant = api_main.upsert_permission(
        PermissionGrantCreate(
            agency_level=AgencyLevel.L2,
            capability="discovery_engine",
            enabled=True,
            authorizing_party="Product Director",
            scope_description="Synthetic dataset autonomous discovery test",
        )
    )
    gid = grant["id"]
    disc_l2_ok = api_main.discover_dataset(d50["id"], api_main.DiscoverReq(autonomous=True))
    assert disc_l2_ok["mode"] == "autonomous_L2"

    api_main.revoke_permission(gid)
    with pytest.raises(HTTPException) as exc_info2:
        api_main.discover_dataset(d50["id"], api_main.DiscoverReq(autonomous=True))
    assert exc_info2.value.status_code == 403


def test_flagship_kpi_driver_decomposition_exact_reconciliation(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]
    res = api_main.run_analysis(
        api_main.RunAnalysisReq(
            dataset_id=d50["id"],
            method_id="kpi_driver_decomposition",
            params={"target_kpi": "roas", "comparison_period": "2025-11", "baseline_period": "2025-10"},
        )
    )
    # Exact LMDI reconciliation error must be < 0.001 (zero double-counting!)
    assert res["methodology"]["diagnostics"]["reconciliation_error"] < 1e-3
    # Planted November ROAS drop must show negative delta
    comp_metric = res["evidence_facts"]["kpi_comparison"]
    assert comp_metric["delta"] < 0


def test_equation_discovery_and_scenario_lab_transfer_and_optimization(loaded_datasets):
    wk = loaded_datasets["weekly"]

    # 1. Run Equation Discovery
    eq_res = api_main.run_analysis(
        api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="equation_discovery", params={"max_complexity": 4})
    )
    assert eq_res["transferable_model"] is not None
    assert eq_res["transferable_model"]["source_type"] == "discovered_equation"

    # 2. Transfer to Scenario Lab template
    spec = api_main.scenario_template(api_main.ScenarioTemplateReq(analysis_id=eq_res["analysis_id"]))
    assert spec["foundation"] == "Model-based"
    assert len(spec["channels"]) >= 2

    # 3. Run Constrained Nonlinear Optimization + Monte Carlo on §11 $10M template with TV locked
    default_tmpl = api_main.scenario_template(api_main.ScenarioTemplateReq())
    default_tmpl["channels"][0]["locked"] = True  # Lock Television at $3M
    default_tmpl["mode"] = "optimize"
    opt_res = api_main.scenario_evaluate(default_tmpl)
    tv_row = next(c for c in opt_res["channels"] if c["name"] == "Television")
    assert abs(tv_row["proposed_spend"] - 3_000_000.0) < 1.0
    assert abs(opt_res["summary"]["proposed_total_spend"] - 10_000_000.0) < 50.0
    assert opt_res["summary"]["proposed_total_outcome"] >= opt_res["summary"]["current_total_outcome"]

    # 4. Goal seek +10% growth
    gs_tmpl = api_main.scenario_template(api_main.ScenarioTemplateReq())
    gs_tmpl["mode"] = "goal_seek"
    gs_tmpl["target_growth_pct"] = 10.0
    gs_res = api_main.scenario_evaluate(gs_tmpl)
    assert gs_res["summary"]["outcome_delta_pct"] >= 9.0


def test_mmm_forecast_ml_clustering_creative_fatigue_and_ab_srm(loaded_datasets):
    wk = loaded_datasets["weekly"]
    d50 = loaded_datasets["daily_50k"]

    # MMM on 3-year weekly dataset
    mmm = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="mmm_adstock_saturation"))
    assert mmm["transferable_model"]["source_type"] == "mmm_response_curves"

    # Multi-model regression & response curve fitting
    reg = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="model_comparison_regression"))
    assert len(reg["tables"][0]["rows"]) >= 4

    rc = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="response_curve_fitting", params={"spend_column": "paid_social_spend"}))
    assert rc["transferable_model"]["source_type"] == "response_curve"

    # Time-series forecast & seasonal decomposition
    fc = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="time_series_forecast", params={"horizon": 8}))
    assert len(fc["tables"][0]["rows"]) == 8
    sd = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="seasonal_decomposition"))
    assert sd["evidence_facts"]["seasonal_var_share"]["value"] > 0

    # ML Modeling + Permutation Feature Importance
    ml = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="ml_regression_forecast"))
    assert len(ml["tables"]) == 2

    # Creative fatigue on 50k daily dataset (must flag CR_SOC_014)
    fat = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=d50["id"], method_id="creative_fatigue_analysis"))
    assert fat["evidence_facts"]["fatigued_assets"]["value"] >= 1

    # Clustering + PCA & CLV/Retention
    cl = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=d50["id"], method_id="audience_clustering"))
    assert cl["evidence_facts"]["n_clusters"]["value"] >= 2
    clv = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=d50["id"], method_id="rfm_clv_analysis"))
    assert clv["evidence_facts"]["pred_clv"]["value"] > 0

    # Geo-Lift Synthetic Control & Reach/Frequency
    sc = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=d50["id"], method_id="geolift_synthetic_control", params={"treated_geos": ["Austin", "Seattle-Tacoma"]}))
    assert "sc_p_value" in sc["evidence_facts"]
    rf = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=d50["id"], method_id="reach_frequency_analysis"))
    assert rf["evidence_facts"]["port_freq"]["value"] > 1.0

    # A/B Test SRM Check on weekly promo_flag (intentionally skewed ~20/80 vs 50/50 -> SRM gate must flag!)
    ab = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="ab_test_evaluation", params={"treatment_column": "promo_flag", "expected_split": 0.5}))
    assert ab["status"] == "partial"


def test_ask_isaac_blueprints_and_xlsx_pptx_validation_exports(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]

    # Ask Isaac natural-language question
    ask_data = api_main.ask_endpoint(
        api_main.AskReq(project_id="proj_default", dataset_id=d50["id"], question="Why did ROAS decline in November?")
    )
    aid = ask_data["analysis"]["analysis_id"]
    assert ask_data["analysis"]["methodology"]["method_id"] == "kpi_driver_decomposition"

    # Follow-up conversational turn preserving conversation_id
    ask2 = api_main.ask_endpoint(
        api_main.AskReq(
            project_id="proj_default",
            dataset_id=d50["id"],
            question="Are our campaigns experiencing creative fatigue?",
            conversation_id=ask_data["conversation_id"],
        )
    )
    assert ask2["analysis"]["methodology"]["method_id"] == "creative_fatigue_analysis"

    # Save Analysis & Save as Blueprint -> Rerun Blueprint
    assert api_main.save_analysis(aid)["saved"] is True
    bp = api_main.create_blueprint_from_analysis(
        api_main.BlueprintFromAnalysisReq(analysis_id=aid, name="Monthly ROAS Diagnostic Playbook", description="Reusable ROAS check")
    )
    bp_run = api_main.execute_blueprint(bp["id"], api_main.BlueprintRunReq(dataset_id=d50["id"]))
    assert bp_run["methodology"]["method_id"] == "kpi_driver_decomposition"

    # Excel export with live formulas
    xlsx_resp = api_main.download_xlsx(api_main.ReportExportReq(analysis_ids=[aid], title="Q4 Review", audience="Executive"))
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_resp.body), data_only=False)
    assert "Executive Summary" in wb.sheetnames
    assert len(wb.sheetnames) >= 2
    # Verify live Excel formula exists in data sheet
    data_ws = wb[wb.sheetnames[1]]
    last_row_vals = [data_ws.cell(row=data_ws.max_row, column=c).value for c in range(1, data_ws.max_column + 1)]
    assert any(isinstance(v, str) and v.startswith("=") for v in last_row_vals)

    # PowerPoint export
    pptx_resp = api_main.download_pptx(api_main.ReportExportReq(analysis_ids=[aid], title="Q4 Review", audience="Executive"))
    assert len(pptx_resp.body) > 5000

    # Validation Handoff Package (Newton Research compatible) & Common Ground Brief
    val_resp = api_main.validation_package(aid)
    pkg = json.loads(val_resp.body.decode("utf-8"))
    assert pkg["schema_version"] == "isaac.validation_package.v1"
    assert pkg["methodology"]["provenance_hash"] != ""

    cg_brief = api_main.common_ground_brief("proj_default", aid)
    assert cg_brief["schema"] == "isaac.common_ground.brief.v1"
