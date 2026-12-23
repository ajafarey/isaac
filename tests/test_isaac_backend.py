"""Core integration test suite for Isaac (§16):
Updated for P0/P1 tightened analytical integrity contracts (explicit Geo-Lift design,
explicit Reach population/overlap, project isolation request context, and v2 validation package)."""
from __future__ import annotations

import io
import json
import openpyxl
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend.api import main as api_main
from backend.core.models import AgencyLevel, PermissionGrantCreate


def make_req(project_id: str | None = None, role: str = "local_admin") -> Request:
    headers = [(b"x-isaac-role", role.encode("utf-8"))]
    if project_id:
        headers.append((b"x-isaac-project-id", project_id.encode("utf-8")))
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/",
        "query_string": b"",
        "headers": headers,
    }
    return Request(scope)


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
    assert body["registries"]["business_questions"] >= 35
    assert body["registries"]["methodologies"] >= 20

    regs = api_main.get_registries()
    assert "kpi_driver_decomposition" in regs["methodologies"]
    assert "equation_discovery" in regs["methodologies"]


def test_50k_ingestion_profiling_and_pagination(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]
    assert d50["row_count"] >= 50000
    prof = d50["profile"]
    assert prof["duplicate_rows"] == 120
    assert prof["time_profile"]["missing_periods_count"] == 3
    assert len(prof["quality_warnings"]) >= 4

    p_data = api_main.dataset_rows(d50["id"], make_req(), offset=0, limit=25, sort_by="revenue", sort_dir="desc")
    assert p_data["total_rows"] == d50["row_count"]
    assert len(p_data["rows"]) == 25
    assert p_data["rows"][0]["revenue"] >= p_data["rows"][-1]["revenue"]


def test_audited_join_clean_and_inflation_warning(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]
    dma = loaded_datasets["dma_ref"]

    j_clean = api_main.join_datasets(
        api_main.JoinReq(
            left_dataset_id=d50["id"],
            right_dataset_id=dma["id"],
            left_keys=["dma"],
            right_keys=["dma"],
            join_type="left",
            materialize=False,
        ),
        make_req(),
    )
    assert j_clean["cardinality"] == "N:1"
    assert j_clean["has_inflation_risk"] is False
    assert j_clean["result_rows"] == d50["row_count"]

    j_bad = api_main.join_datasets(
        api_main.JoinReq(
            left_dataset_id=dma["id"],
            right_dataset_id=d50["id"],
            left_keys=["dma"],
            right_keys=["dma"],
            join_type="left",
            aggregate_right_before_join=False,
            materialize=False,
        ),
        make_req(),
    )
    assert j_bad["has_inflation_risk"] is True
    assert len(j_bad["inflation_warnings"]) >= 1


def test_explore_and_discovery_engine_and_permission_enforcement(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]
    e_data = api_main.explore_dataset(d50["id"], make_req())
    assert len(e_data["headline_kpis"]) >= 6
    assert len(e_data["eligibility"]["available"]) >= 10
    assert len(e_data["suggested_questions"]) >= 4

    disc = api_main.discover_dataset(d50["id"], api_main.DiscoverReq(autonomous=False), make_req())
    assert disc["discovery_count"] >= 3

    with pytest.raises(HTTPException) as exc_info:
        api_main.discover_dataset(d50["id"], api_main.DiscoverReq(autonomous=True), make_req())
    assert exc_info.value.status_code == 403

    grant = api_main.upsert_permission(
        PermissionGrantCreate(
            agency_level=AgencyLevel.L2,
            capability="discovery_engine",
            enabled=True,
            authorizing_party="Product Director",
            scope_description="Synthetic dataset autonomous discovery test",
        ),
        make_req(role="director"),
    )
    gid = grant["id"]
    disc_l2_ok = api_main.discover_dataset(d50["id"], api_main.DiscoverReq(autonomous=True), make_req())
    assert disc_l2_ok["mode"] == "autonomous_L2"

    api_main.revoke_permission(gid, make_req())
    with pytest.raises(HTTPException) as exc_info2:
        api_main.discover_dataset(d50["id"], api_main.DiscoverReq(autonomous=True), make_req())
    assert exc_info2.value.status_code == 403


def test_flagship_kpi_driver_decomposition_exact_reconciliation(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]
    res = api_main.run_analysis(
        api_main.RunAnalysisReq(
            dataset_id=d50["id"],
            method_id="kpi_driver_decomposition",
            params={"target_kpi": "roas", "comparison_period": "2025-11", "baseline_period": "2025-10"},
        ),
        make_req(),
    )
    assert res["methodology"]["diagnostics"]["reconciliation_status"] == "reconciled"
    assert res["methodology"]["diagnostics"]["reconciliation_error"] < 1e-3
    comp_metric = res["evidence_facts"]["kpi_comparison"]
    assert comp_metric["delta"] < 0


def test_equation_discovery_and_scenario_lab_transfer_and_optimization(loaded_datasets):
    wk = loaded_datasets["weekly"]

    eq_res = api_main.run_analysis(
        api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="equation_discovery", params={"max_complexity": 4}),
        make_req(),
    )
    assert eq_res["transferable_model"] is not None
    assert eq_res["transferable_model"]["source_type"] == "discovered_equation"

    spec = api_main.scenario_template(api_main.ScenarioTemplateReq(analysis_id=eq_res["analysis_id"]), make_req())
    assert spec["foundation"] == "Model-based"
    assert len(spec["channels"]) >= 2

    default_tmpl = api_main.scenario_template(api_main.ScenarioTemplateReq(), make_req())
    default_tmpl["channels"][0]["locked"] = True
    default_tmpl["mode"] = "optimize"
    opt_res = api_main.scenario_evaluate(default_tmpl)
    tv_row = next(c for c in opt_res["channels"] if c["name"] == "Television")
    assert abs(tv_row["proposed_spend"] - 3_000_000.0) < 1.0
    assert abs(opt_res["summary"]["proposed_total_spend"] - 10_000_000.0) < 50.0
    assert opt_res["summary"]["proposed_total_outcome"] >= opt_res["summary"]["current_total_outcome"]

    gs_tmpl = api_main.scenario_template(api_main.ScenarioTemplateReq(), make_req())
    gs_tmpl["mode"] = "goal_seek"
    gs_tmpl["target_growth_pct"] = 10.0
    gs_res = api_main.scenario_evaluate(gs_tmpl)
    assert gs_res["goal_feasible"] is True
    assert gs_res["summary"]["outcome_delta_pct"] >= 9.0


def test_mmm_forecast_ml_clustering_creative_fatigue_and_ab_srm(loaded_datasets):
    wk = loaded_datasets["weekly"]
    d50 = loaded_datasets["daily_50k"]

    mmm = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="mmm_adstock_saturation"), make_req())
    assert mmm["transferable_model"]["source_type"] == "mmm_response_curves"

    reg = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="model_comparison_regression"), make_req())
    assert len(reg["tables"][0]["rows"]) >= 4

    rc = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="response_curve_fitting", params={"spend_column": "paid_social_spend"}), make_req())
    assert rc["transferable_model"]["source_type"] == "response_curve"

    fc = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="time_series_forecast", params={"horizon": 8}), make_req())
    assert len(fc["tables"][0]["rows"]) == 8
    sd = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="seasonal_decomposition"), make_req())
    assert sd["evidence_facts"]["seasonal_var_share"]["value"] > 0

    ml = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=wk["id"], method_id="ml_regression_forecast"), make_req())
    assert len(ml["tables"]) == 2

    fat = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=d50["id"], method_id="creative_fatigue_analysis"), make_req())
    assert fat["evidence_facts"]["fatigued_assets"]["value"] >= 1

    cl = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=d50["id"], method_id="audience_clustering"), make_req())
    assert cl["evidence_facts"]["n_clusters"]["value"] >= 2
    clv = api_main.run_analysis(api_main.RunAnalysisReq(dataset_id=d50["id"], method_id="rfm_clv_analysis"), make_req())
    assert clv["classification"] == "Simulated"
    assert len(clv["assumptions"]) >= 2

    # Geo-Lift requires explicit intervention_date (P0 #7)
    sc = api_main.run_analysis(
        api_main.RunAnalysisReq(
            dataset_id=d50["id"],
            method_id="geolift_synthetic_control",
            params={"treated_geos": ["Austin", "Seattle-Tacoma"], "intervention_date": "2025-10-01"},
        ),
        make_req(),
    )
    assert "sc_p_value" in sc["evidence_facts"]

    # Reach & Frequency with explicit population denominator (P0 #6)
    rf = api_main.run_analysis(
        api_main.RunAnalysisReq(
            dataset_id=d50["id"],
            method_id="reach_frequency_analysis",
            params={"target_population": 80_000_000, "assumed_overlap_pct": 25.0},
        ),
        make_req(),
    )
    assert rf["evidence_facts"]["port_freq"]["value"] >= 1.0

    # A/B Test SRM Check on weekly promo_flag
    ab = api_main.run_analysis(
        api_main.RunAnalysisReq(
            dataset_id=wk["id"],
            method_id="ab_test_evaluation",
            params={"treatment_column": "promo_flag", "expected_split": 0.5, "design_confirmed": True},
        ),
        make_req(),
    )
    assert ab["status"] == "partial"


def test_ask_isaac_blueprints_and_xlsx_pptx_validation_exports(loaded_datasets):
    d50 = loaded_datasets["daily_50k"]

    ask_data = api_main.ask_endpoint(
        api_main.AskReq(project_id="proj_default", dataset_id=d50["id"], question="Why did ROAS decline in November?")
    )
    aid = ask_data["analysis"]["analysis_id"]
    assert ask_data["analysis"]["methodology"]["method_id"] == "kpi_driver_decomposition"

    ask2 = api_main.ask_endpoint(
        api_main.AskReq(
            project_id="proj_default",
            dataset_id=d50["id"],
            question="Are our campaigns experiencing creative fatigue?",
            conversation_id=ask_data["conversation_id"],
        )
    )
    assert ask2["analysis"]["methodology"]["method_id"] == "creative_fatigue_analysis"

    assert api_main.save_analysis(aid, make_req())["saved"] is True
    bp = api_main.create_blueprint_from_analysis(
        api_main.BlueprintFromAnalysisReq(analysis_id=aid, name="Monthly ROAS Diagnostic Playbook", description="Reusable ROAS check"),
        make_req(),
    )
    bp_run = api_main.execute_blueprint(bp["id"], api_main.BlueprintRunReq(dataset_id=d50["id"]), make_req())
    assert bp_run["methodology"]["method_id"] == "kpi_driver_decomposition"

    xlsx_resp = api_main.download_xlsx(api_main.ReportExportReq(analysis_ids=[aid], title="Q4 Review", audience="Executive"), make_req())
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_resp.body), data_only=False)
    assert "Executive Summary" in wb.sheetnames
    assert "Methodology & Assumptions" in wb.sheetnames
    assert len(wb.sheetnames) >= 3
    data_ws = wb[wb.sheetnames[2]]
    last_row_vals = [data_ws.cell(row=data_ws.max_row, column=c).value for c in range(1, data_ws.max_column + 1)]
    assert any(isinstance(v, str) and v.startswith("=") for v in last_row_vals)

    pptx_resp = api_main.download_pptx(api_main.ReportExportReq(analysis_ids=[aid], title="Q4 Review", audience="Executive"), make_req())
    assert len(pptx_resp.body) > 5000

    val_resp = api_main.validation_package(aid, make_req())
    pkg = json.loads(val_resp.body.decode("utf-8"))
    assert pkg["schema_version"] == "isaac.validation_package.v2"
    assert pkg["methodology"]["provenance_hash"] != ""

    cg_brief = api_main.common_ground_brief("proj_default", aid, make_req())
    assert cg_brief["schema"] == "isaac.common_ground.brief.v1"
