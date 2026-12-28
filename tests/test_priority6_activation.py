"""Outcome-Based Verification Suite — Priority 6: L5 Digital Activation & Investment Execution Hub (16 Platforms)."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend.activation.engine import (
    compile_activation_request,
    list_activation_catalog,
    propose_activation,
    propose_activations_from_scenario,
)
from backend.api.main import (
    ActivationApproveReq,
    ActivationProposeReq,
    activations_approve,
    activations_execute,
    activations_list,
    activations_propose,
    activations_rollback,
)
from backend.core.models import AgencyLevel, PermissionGrantCreate, utc_now_iso
from backend.core.permissions import permissions
from backend.storage.database import db


def _make_request(project_id: str | None = None, extra_headers: dict[str, str] | None = None) -> Request:
    headers = []
    if project_id:
        headers.append((b"x-isaac-project-id", project_id.encode("utf-8")))
    for k, v in (extra_headers or {}).items():
        headers.append((k.lower().encode("utf-8"), v.encode("utf-8")))
    return Request({"type": "http", "method": "POST", "path": "/", "headers": headers})


def _create_temp_project(name: str) -> str:
    pid = db.new_id("proj")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, business_context_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (pid, name, "Priority 6 activation test project", "{}", now, now),
        )
    return pid


def test_p6_catalog_and_request_compilation_across_all_16_platforms():
    """Verify all 16 activation & investment platforms exist and compile valid official HTTP requests + rollback snapshots."""
    catalog = list_activation_catalog()
    ids = {t["target_id"] for t in catalog}
    expected = {
        # 5 Paid Media
        "meta_ads_activate", "google_ads_activate", "tiktok_ads_activate", "linkedin_ads_activate", "amazon_ads_activate",
        # 2 Programmatic DSP
        "dv360_activate", "ttd_activate",
        # 4 Owned & Lifecycle
        "klaviyo_activate", "braze_activate", "attentive_activate", "sfmc_activate",
        # 5 Investment Planning & Agency Contracts
        "bigquery_investment_mart", "google_sheets_flowchart", "workflow_webhook", "ecosystem_mediaos_push", "agency_io_contract",
    }
    assert ids == expected
    assert len(list_activation_catalog("paid_media")) == 5
    assert len(list_activation_catalog("programmatic_dsp")) == 2
    assert len(list_activation_catalog("owned_lifecycle")) == 4
    assert len(list_activation_catalog("investment_planning")) == 5

    # Compile first supported action for every single one of the 16 platforms!
    for spec in catalog:
        first_act = spec["supported_actions"][0]
        req, rb = compile_activation_request(
            spec["target_id"],
            first_act["action_type"],
            {"entity_id": "ent_100", "account_id": "99887766", "current_budget": 50_000.0, "proposed_budget": 58_000.0, "channel": "CTV"},
        )
        assert req["method"] in ("POST", "PUT", "PATCH")
        assert req["url"].startswith("http")
        assert isinstance(req["body"], (dict, list))
        if first_act.get("reversible") and spec["target_id"] != "google_sheets_flowchart":
            assert rb, f"Expected rollback snapshot for reversible action {spec['target_id']}:{first_act['action_type']}"

    # Verify exact platform unit conversions: Meta cents, Google Ads micros, DV360 micros
    meta_req, meta_rb = compile_activation_request("meta_ads_activate", "budget_update", {"entity_id": "123", "current_budget": 50_000, "proposed_budget": 58_000})
    assert meta_req["body"]["daily_budget"] == 5_800_000
    assert meta_rb["body"]["daily_budget"] == 5_000_000

    gads_req, _ = compile_activation_request("google_ads_activate", "budget_update", {"account_id": "123-456-7890", "entity_id": "77", "current_budget": 50_000, "proposed_budget": 58_000})
    assert gads_req["body"]["operations"][0]["update"]["amountMicros"] == "58000000000"

    dv_req, _ = compile_activation_request("dv360_activate", "io_budget_update", {"account_id": "999", "entity_id": "88", "current_budget": 100_000, "proposed_budget": 115_000})
    assert dv_req["method"] == "PATCH"
    assert dv_req["body"]["budget"]["budgetSegments"][0]["budgetAmountMicros"] == "115000000000"


def test_p6_human_in_the_loop_spend_guardrails_l5_gate_and_rollback():
    """Verify spend guardrails, Analyst RBAC block, Director approval requirement, L5 grant/revocation enforcement, rollback & 403 project isolation."""
    proj_a = _create_temp_project("P6 Governance A")
    proj_b = _create_temp_project("P6 Governance B")

    req_analyst = _make_request(proj_a, {"X-Isaac-User-Email": "analyst@wpp.com", "X-Isaac-User-Role": "analyst"})
    req_director = _make_request(proj_a, {"X-Isaac-User-Email": "director@wpp.com", "X-Isaac-User-Role": "director"})

    # 1) Analyst proposes a +40% Meta budget shift (exceeds +/-25% spend guardrail!)
    prop = activations_propose(
        ActivationProposeReq(
            project_id=proj_a,
            target_id="meta_ads_activate",
            action_type="budget_update",
            title="Meta Q4 Scale-Up",
            payload={"entity_id": "cmp_meta_1", "current_budget": 50_000, "proposed_budget": 70_000},
            execution_mode="dry_run_sandbox",
        ),
        request=req_analyst,
    )
    assert prop["status"] == "proposed"
    assert prop["budget_delta_pct"] == 40.0
    assert prop["guardrail_passed"] is False

    # 2) Direct execution before approval MUST fail (403)
    with pytest.raises(HTTPException) as exc_pre:
        activations_execute(prop["id"], request=req_director)
    assert exc_pre.value.status_code == 403

    # 3) Analyst cannot self-approve (403 RBAC)
    with pytest.raises(HTTPException) as exc_self:
        activations_approve(prop["id"], ActivationApproveReq(guardrail_override_reason="Self"), request=req_analyst)
    assert exc_self.value.status_code == 403

    # 4) Director cannot approve guardrail breach without explicit override reason (400)
    with pytest.raises(HTTPException) as exc_gr:
        activations_approve(prop["id"], ActivationApproveReq(guardrail_override_reason=""), request=req_director)
    assert exc_gr.value.status_code == 400

    # 5) Director approves WITH explicit override reason -> status == approved
    approved = activations_approve(
        prop["id"],
        ActivationApproveReq(guardrail_override_reason="Approved Q4 holiday peak budget expansion per CFO sign-off."),
        request=req_director,
    )
    assert approved["status"] == "approved"
    assert approved["approved_by"] == "director@wpp.com"

    # 6) Executing WITHOUT an active L5 grant MUST be blocked (403)
    with pytest.raises(HTTPException) as exc_l5:
        activations_execute(prop["id"], request=req_director)
    assert exc_l5.value.status_code == 403

    # 7) Authorize L5 grant -> Execute succeeds -> Rollback restores prior budget!
    l5_grant = permissions.upsert_grant(
        PermissionGrantCreate(
            project_id=proj_a,
            agency_level=AgencyLevel.L5,
            capability="*",
            enabled=True,
            authorizing_party="VP Investment",
            scope_description="Authorized L5 dry-run activation testing",
        ),
        authenticated=True,
        actor_role="director",
        active_project_id=proj_a,
    )
    executed = activations_execute(prop["id"], request=req_director)
    assert executed["status"] == "executed"
    assert executed["execution_result"]["mode"] == "dry_run_sandbox"

    rolled = activations_rollback(prop["id"], request=req_director)
    assert rolled["status"] == "rolled_back"
    assert rolled["execution_result"]["rollback"]["restored_payload"]["daily_budget"] == 5_000_000

    # 8) Revoke L5 grant -> next approved execution is immediately blocked (403)!
    permissions.revoke_grant(l5_grant["id"], active_project_id=proj_a)
    prop2 = propose_activation(
        proj_a,
        "ttd_activate",
        "frequency_cap_update",
        "TTD Freq Cap 4/wk",
        {"entity_id": "ttd_1", "current_freq_cap": 8, "proposed_freq_cap": 4},
        active_project_id=proj_a,
    )
    activations_approve(prop2["id"], ActivationApproveReq(), request=req_director)
    with pytest.raises(HTTPException) as exc_rev:
        activations_execute(prop2["id"], request=req_director)
    assert exc_rev.value.status_code == 403

    # 9) Cross-project isolation (403)
    with pytest.raises(HTTPException) as exc_iso:
        activations_list(request=_make_request(proj_b), project_id=proj_a)
    assert exc_iso.value.status_code == 403


def test_p6_live_http_execution_and_scenario_lab_batch_mapping():
    """Verify mocked live HTTP write execution injects env tokens only at send time & Scenario Lab auto-maps 5 channels + BigQuery + Slack."""
    proj_id = _create_temp_project("P6 Live & Scenario Batch")
    req_director = _make_request(proj_id, {"X-Isaac-User-Email": "director@wpp.com", "X-Isaac-User-Role": "director"})

    permissions.upsert_grant(
        PermissionGrantCreate(
            project_id=proj_id,
            agency_level=AgencyLevel.L5,
            capability="*",
            enabled=True,
            authorizing_party="Managing Director",
            scope_description="Live API mock verification",
        ),
        authenticated=True,
        actor_role="director",
        active_project_id=proj_id,
    )

    # 1) Live API execution for Meta Ads (mocked httpx)
    p_live = propose_activation(
        project_id=proj_id,
        target_id="meta_ads_activate",
        action_type="creative_pause",
        title="Pause Fatigued Meta Asset",
        payload={"entity_id": "ad_fatigued_99", "previous_status": "ACTIVE"},
        execution_mode="live_api",
        active_project_id=proj_id,
    )
    # Secret must NEVER appear in compiled_request stored in SQLite
    assert "live_meta_secret_xyz" not in str(p_live["compiled_request"])
    activations_approve(p_live["id"], ActivationApproveReq(), request=req_director)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"success": True, "id": "ad_fatigued_99"}
    with patch.dict("os.environ", {"ISAAC_CONN_META_ACCESS_TOKEN": "live_meta_secret_xyz"}, clear=False), \
         patch("backend.activation.engine.httpx.Client") as mock_cli_cls:
        mock_cli = mock_cli_cls.return_value.__enter__.return_value
        mock_cli.request.return_value = mock_resp
        ex = activations_execute(p_live["id"], request=req_director)
        # Verify real bearer token was injected ONLY into the outgoing HTTP header
        sent_headers = mock_cli.request.call_args.kwargs["headers"]
        assert sent_headers["Authorization"] == "Bearer live_meta_secret_xyz"

    assert ex["status"] == "executed"
    assert ex["execution_result"]["platform_response"]["success"] is True

    # 2) Scenario Lab -> Batch Proposal Auto-Mapping across Paid + DSP + Owned + BigQuery + Slack
    scen_res = {
        "summary": {"proposed_total_spend": 10_000_000, "outcome_delta_pct": 6.4},
        "channels": [
            {"name": "Paid Social", "current_spend": 2_000_000, "proposed_spend": 2_250_000, "spend_delta_pct": 12.5},
            {"name": "Paid Search", "current_spend": 2_000_000, "proposed_spend": 2_150_000, "spend_delta_pct": 7.5},
            {"name": "CTV", "current_spend": 2_000_000, "proposed_spend": 2_200_000, "spend_delta_pct": 10.0},
            {"name": "Display", "current_spend": 2_000_000, "proposed_spend": 1_400_000, "spend_delta_pct": -30.0},
            {"name": "Email", "current_spend": 500_000, "proposed_spend": 550_000, "spend_delta_pct": 10.0},
        ],
    }
    batch = propose_activations_from_scenario(
        project_id=proj_id,
        scenario_result=scen_res,
        scenario_name="Q4 Optimal Reallocation",
        include_bigquery_mart=True,
        include_approval_webhook=True,
        active_project_id=proj_id,
    )
    targets_created = {b["target_id"] for b in batch}
    assert {
        "meta_ads_activate",
        "google_ads_activate",
        "dv360_activate",
        "ttd_activate",
        "klaviyo_activate",
        "bigquery_investment_mart",
        "workflow_webhook",
    }.issubset(targets_created)
    # Display (-30%) MUST automatically trip the +/-25% spend guardrail!
    disp_prop = next(b for b in batch if b["target_id"] == "ttd_activate")
    assert disp_prop["guardrail_passed"] is False
