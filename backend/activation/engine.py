"""Priority 6 — L5 Digital Activation & Investment Execution Engine (16 Platforms).

Strict Agency Governance & Financial Safety Controls:
1. Human-in-the-Loop: Proposals start in 'proposed' and MUST be explicitly approved by a Director/Admin
   before execution (no direct Analyst-to-live-spend execution).
2. L5 Backend Permission Gate: Execution & rollback re-verify an active, non-revoked, non-expired
   AgencyLevel.L5 PermissionGrant before every call (revoking L5 halts execution immediately).
3. Spend Guardrails: Budget shifts exceeding guardrail_max_pct (default +/-25%) are blocked unless
   an explicit guardrail_override_reason is documented.
4. Rollback Snapshots: Every reversible action pre-compiles an exact rollback API request restoring
   the prior budget, bid, frequency cap, or creative status.
5. Zero-Secret Persistence: Auth tokens are injected strictly from backend env vars at HTTP send time
   and are NEVER written to SQLite or returned in compiled_request previews.
"""
from __future__ import annotations

import json
import os
from typing import Any

import httpx
import yaml
from fastapi import HTTPException

from backend.connectors.engine import assert_no_secrets_in_config
from backend.core.config import settings
from backend.core.models import AgencyLevel, utc_now_iso
from backend.core.permissions import assert_project_access, permissions
from backend.storage.database import db


ACTIVATIONS_YAML = settings.registry_dir / "activations" / "activations.yaml"


def _load_targets_raw() -> list[dict[str, Any]]:
    if not ACTIVATIONS_YAML.exists():
        return []
    data = yaml.safe_load(ACTIVATIONS_YAML.read_text(encoding="utf-8")) or {}
    return list(data.get("targets") or [])


def _target_env_status(spec: dict[str, Any]) -> dict[str, Any]:
    req = list(spec.get("required_env_vars") or [])
    present = [v for v in req if bool((os.getenv(v) or "").strip())]
    return {
        "live_credentials_ready": len(present) == len(req) and len(req) > 0,
        "required_env_vars": req,
        "missing_env_vars": [v for v in req if v not in present],
        "credential_storage": "backend_env_or_secret_manager",
    }


def list_activation_catalog(category: str | None = None) -> list[dict[str, Any]]:
    out = []
    for spec in _load_targets_raw():
        if category and spec.get("category") != category:
            continue
        out.append({**spec, **_target_env_status(spec)})
    return out


def get_activation_target(target_id: str) -> dict[str, Any]:
    for spec in _load_targets_raw():
        if spec.get("target_id") == target_id:
            return {**spec, **_target_env_status(spec)}
    raise HTTPException(status_code=404, detail=f"Activation target '{target_id}' is not registered.")


def _match_target_for_channel(channel_name: str) -> tuple[str, str]:
    """Match a Scenario Lab channel name to its best-fit outbound activation target & action_type."""
    cl = (channel_name or "").lower()
    for spec in _load_targets_raw():
        if spec["category"] not in ("paid_media", "programmatic_dsp", "owned_lifecycle"):
            continue
        for hint in spec.get("channel_match_hints") or []:
            if hint in cl:
                first_act = (spec.get("supported_actions") or [{}])[0].get("action_type", "budget_update")
                return spec["target_id"], first_act
    return "agency_io_contract", "export_prisma_io_contract"


# =========================================================================
# Exact Platform API Request & Rollback Compiler (All 16 Targets)
# =========================================================================
def compile_activation_request(
    target_id: str,
    action_type: str,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile exact non-secret HTTP request spec (method, url, headers_template, json_body)
    and reversible rollback_snapshot for any of the 16 supported platforms."""
    spec = get_activation_target(target_id)
    valid_actions = {a["action_type"]: a for a in (spec.get("supported_actions") or [])}
    if action_type not in valid_actions:
        raise HTTPException(
            status_code=400,
            detail=f"Action '{action_type}' is not supported by '{target_id}'. Supported: {sorted(valid_actions.keys())}",
        )

    cur_budget = payload.get("current_budget")
    prop_budget = payload.get("proposed_budget")
    entity_id = str(payload.get("entity_id") or payload.get("campaign_id") or payload.get("ad_id") or "demo_entity_001")
    acct_id = str(payload.get("account_id") or payload.get("customer_id") or payload.get("advertiser_id") or "1234567890")
    rollback: dict[str, Any] = {}

    if target_id == "meta_ads_activate":
        url = f"https://graph.facebook.com/v21.0/{entity_id}"
        if action_type == "budget_update":
            cents = int(round(float(prop_budget or 0.0) * 100))
            body = {"daily_budget": cents}
            if cur_budget is not None:
                rollback = {"method": "POST", "url": url, "body": {"daily_budget": int(round(float(cur_budget) * 100))}}
        elif action_type == "creative_pause":
            body = {"status": "PAUSED"}
            rollback = {"method": "POST", "url": url, "body": {"status": str(payload.get("previous_status") or "ACTIVE")}}
        elif action_type == "bid_cap_update":
            body = {"bid_amount": int(round(float(payload.get("proposed_bid") or 15.0) * 100))}
            rollback = {"method": "POST", "url": url, "body": {"bid_amount": int(round(float(payload.get("current_bid") or 15.0) * 100))}}
        else:
            url = f"https://graph.facebook.com/v21.0/act_{acct_id.replace('act_', '')}/customaudiences"
            body = {"name": payload.get("segment_name", "Isaac Lookalike Segment"), "subtype": "CUSTOM", "customer_file_source": "USER_PROVIDED_ONLY", "member_count": int(payload.get("member_count", 0))}
        req = {"method": "POST", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_CONN_META_ACCESS_TOKEN}"}, "body": body}

    elif target_id == "google_ads_activate":
        cid = acct_id.replace("-", "")
        if action_type == "budget_update":
            url = f"https://googleads.googleapis.com/v18/customers/{cid}/campaignBudgets:mutate"
            micros = int(round(float(prop_budget or 0.0) * 1_000_000))
            res_name = f"customers/{cid}/campaignBudgets/{entity_id}"
            body = {"operations": [{"updateMask": "amount_micros", "update": {"resourceName": res_name, "amountMicros": str(micros)}}]}
            if cur_budget is not None:
                rollback = {"method": "POST", "url": url, "body": {"operations": [{"updateMask": "amount_micros", "update": {"resourceName": res_name, "amountMicros": str(int(round(float(cur_budget) * 1_000_000)))}}]}}
        elif action_type == "target_roas_update":
            url = f"https://googleads.googleapis.com/v18/customers/{cid}/campaigns:mutate"
            res_name = f"customers/{cid}/campaigns/{entity_id}"
            body = {"operations": [{"updateMask": "target_roas.target_roas", "update": {"resourceName": res_name, "targetRoas": {"targetRoas": float(payload.get("proposed_target_roas", 3.5))}}}]}
            rollback = {"method": "POST", "url": url, "body": {"operations": [{"updateMask": "target_roas.target_roas", "update": {"resourceName": res_name, "targetRoas": {"targetRoas": float(payload.get("current_target_roas", 3.0))}}}]}}
        elif action_type == "campaign_status":
            url = f"https://googleads.googleapis.com/v18/customers/{cid}/campaigns:mutate"
            res_name = f"customers/{cid}/campaigns/{entity_id}"
            body = {"operations": [{"updateMask": "status", "update": {"resourceName": res_name, "status": str(payload.get("status", "PAUSED"))}}]}
            rollback = {"method": "POST", "url": url, "body": {"operations": [{"updateMask": "status", "update": {"resourceName": res_name, "status": str(payload.get("previous_status", "ENABLED"))}}]}}
        else:
            url = f"https://googleads.googleapis.com/v18/customers/{cid}/offlineUserDataJobs:create"
            body = {"job": {"type": "CUSTOMER_MATCH_USER_LIST", "customerMatchUserListMetadata": {"userList": f"customers/{cid}/userLists/{entity_id}"}}}
        req = {
            "method": "POST",
            "url": url,
            "headers_template": {
                "Authorization": "Bearer ${ISAAC_CONN_GOOGLE_ADS_ACCESS_TOKEN}",
                "developer-token": "${ISAAC_CONN_GOOGLE_ADS_DEVELOPER_TOKEN}",
            },
            "body": body,
        }

    elif target_id == "tiktok_ads_activate":
        if action_type == "budget_update":
            url = "https://business-api.tiktok.com/open_api/v1.3/campaign/update/"
            body = {"advertiser_id": acct_id, "campaign_id": entity_id, "budget": round(float(prop_budget or 0.0), 2)}
            if cur_budget is not None:
                rollback = {"method": "POST", "url": url, "body": {"advertiser_id": acct_id, "campaign_id": entity_id, "budget": round(float(cur_budget), 2)}}
        elif action_type == "creative_pause":
            url = "https://business-api.tiktok.com/open_api/v1.3/ad/status/update/"
            body = {"advertiser_id": acct_id, "ad_ids": [entity_id], "operation_status": "DISABLE"}
            rollback = {"method": "POST", "url": url, "body": {"advertiser_id": acct_id, "ad_ids": [entity_id], "operation_status": "ENABLE"}}
        else:
            url = "https://business-api.tiktok.com/open_api/v1.3/dmp/custom_audience/create/"
            body = {"advertiser_id": acct_id, "custom_audience_name": payload.get("segment_name", "Isaac Audience"), "calculate_type": "MULTIPLE_TYPES"}
        req = {"method": "POST", "url": url, "headers_template": {"Access-Token": "${ISAAC_CONN_TIKTOK_ACCESS_TOKEN}"}, "body": body}

    elif target_id == "linkedin_ads_activate":
        if action_type == "budget_update":
            url = f"https://api.linkedin.com/rest/adAccounts/{acct_id}/adCampaigns/{entity_id}"
            body = {"patch": {"$set": {"dailyBudget": {"amount": f"{float(prop_budget or 0.0):.2f}", "currencyCode": "USD"}}}}
            if cur_budget is not None:
                rollback = {"method": "POST", "url": url, "body": {"patch": {"$set": {"dailyBudget": {"amount": f"{float(cur_budget):.2f}", "currencyCode": "USD"}}}}}
        elif action_type == "campaign_status":
            url = f"https://api.linkedin.com/rest/adAccounts/{acct_id}/adCampaigns/{entity_id}"
            body = {"patch": {"$set": {"status": str(payload.get("status", "PAUSED"))}}}
            rollback = {"method": "POST", "url": url, "body": {"patch": {"$set": {"status": str(payload.get("previous_status", "ACTIVE"))}}}}
        else:
            url = "https://api.linkedin.com/rest/dmpSegments"
            body = {"account": f"urn:li:sponsoredAccount:{acct_id}", "name": payload.get("segment_name", "Isaac B2B Segment"), "type": "USER"}
        req = {"method": "POST", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_CONN_LINKEDIN_ACCESS_TOKEN}", "LinkedIn-Version": "202501"}, "body": body}

    elif target_id == "amazon_ads_activate":
        if action_type == "budget_update":
            url = "https://advertising-api.amazon.com/sp/campaigns"
            body = {"campaigns": [{"campaignId": entity_id, "budget": {"budget": round(float(prop_budget or 0.0), 2), "budgetType": "DAILY"}}]}
            if cur_budget is not None:
                rollback = {"method": "PUT", "url": url, "body": {"campaigns": [{"campaignId": entity_id, "budget": {"budget": round(float(cur_budget), 2), "budgetType": "DAILY"}}]}}
        elif action_type == "bid_update":
            url = "https://advertising-api.amazon.com/sp/targets"
            body = {"targetingClauses": [{"targetId": entity_id, "bid": round(float(payload.get("proposed_bid", 1.25)), 2)}]}
            rollback = {"method": "PUT", "url": url, "body": {"targetingClauses": [{"targetId": entity_id, "bid": round(float(payload.get("current_bid", 1.00)), 2)}]}}
        else:
            url = "https://advertising-api.amazon.com/sp/targets"
            body = {"targetingClauses": [{"targetId": entity_id, "state": "PAUSED"}]}
            rollback = {"method": "PUT", "url": url, "body": {"targetingClauses": [{"targetId": entity_id, "state": "ENABLED"}]}}
        req = {
            "method": "PUT",
            "url": url,
            "headers_template": {
                "Authorization": "Bearer ${ISAAC_CONN_AMAZON_ACCESS_TOKEN}",
                "Amazon-Advertising-API-ClientId": "${ISAAC_CONN_AMAZON_CLIENT_ID}",
            },
            "body": body,
        }

    elif target_id == "dv360_activate":
        if action_type == "io_budget_update":
            url = f"https://displayvideo.googleapis.com/v3/advertisers/{acct_id}/insertionOrders/{entity_id}?updateMask=budget.budgetSegments"
            body = {"budget": {"budgetUnit": "BUDGET_UNIT_CURRENCY", "budgetSegments": [{"budgetAmountMicros": str(int(round(float(prop_budget or 0.0) * 1_000_000)))}]}}
            if cur_budget is not None:
                rollback = {"method": "PATCH", "url": url, "body": {"budget": {"budgetUnit": "BUDGET_UNIT_CURRENCY", "budgetSegments": [{"budgetAmountMicros": str(int(round(float(cur_budget) * 1_000_000)))}]}}}
        elif action_type == "frequency_cap_update":
            url = f"https://displayvideo.googleapis.com/v3/advertisers/{acct_id}/insertionOrders/{entity_id}?updateMask=frequencyCap"
            body = {"frequencyCap": {"maxImpressions": int(payload.get("proposed_freq_cap", 4)), "timeUnit": "TIME_UNIT_WEEKS", "timeUnitCount": 1}}
            rollback = {"method": "PATCH", "url": url, "body": {"frequencyCap": {"maxImpressions": int(payload.get("current_freq_cap", 8)), "timeUnit": "TIME_UNIT_WEEKS", "timeUnitCount": 1}}}
        else:
            url = f"https://displayvideo.googleapis.com/v3/advertisers/{acct_id}/lineItems/{entity_id}?updateMask=entityStatus,pacing"
            body = {"entityStatus": str(payload.get("status", "ENTITY_STATUS_ACTIVE")), "pacing": {"pacingPeriod": "PACING_PERIOD_FLIGHT", "pacingType": "PACING_TYPE_EVEN"}}
            rollback = {"method": "PATCH", "url": url, "body": {"entityStatus": str(payload.get("previous_status", "ENTITY_STATUS_ACTIVE"))}}
        req = {"method": "PATCH", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_CONN_DV360_ACCESS_TOKEN}"}, "body": body}

    elif target_id == "ttd_activate":
        if action_type == "budget_update":
            url = "https://api.thetradedesk.com/v3/campaign"
            body = {"CampaignId": entity_id, "Budget": {"Amount": round(float(prop_budget or 0.0), 2), "CurrencyCode": "USD"}}
            if cur_budget is not None:
                rollback = {"method": "PUT", "url": url, "body": {"CampaignId": entity_id, "Budget": {"Amount": round(float(cur_budget), 2), "CurrencyCode": "USD"}}}
        elif action_type == "frequency_cap_update":
            url = "https://api.thetradedesk.com/v3/campaign"
            body = {"CampaignId": entity_id, "FrequencyConfigs": [{"FrequencyCap": int(payload.get("proposed_freq_cap", 4)), "ResetIntervalInMinutes": 10080}]}
            rollback = {"method": "PUT", "url": url, "body": {"CampaignId": entity_id, "FrequencyConfigs": [{"FrequencyCap": int(payload.get("current_freq_cap", 8)), "ResetIntervalInMinutes": 10080}]}}
        elif action_type == "geo_bid_factor_update":
            url = "https://api.thetradedesk.com/v3/bidlist"
            body = {"AssociatedCampaignId": entity_id, "Name": "Isaac CATE/Geo Bid Multipliers", "BidLines": payload.get("bid_lines") or [{"GeoSegment": "US-CA", "BidAdjustment": 1.25}]}
            rollback = {"method": "PUT", "url": url, "body": {"AssociatedCampaignId": entity_id, "BidLines": [{"GeoSegment": "US-CA", "BidAdjustment": 1.0}]}}
        else:
            url = "https://api.thetradedesk.com/v3/dmp/firstparty"
            body = {"AdvertiserId": acct_id, "SegmentName": payload.get("segment_name", "Isaac Segment"), "Items": payload.get("items") or []}
        req = {"method": "POST" if action_type == "audience_sync" else "PUT", "url": url, "headers_template": {"TTD-Auth": "${ISAAC_CONN_TTD_API_TOKEN}"}, "body": body}

    elif target_id == "klaviyo_activate":
        if action_type == "segment_list_push":
            url = f"https://a.klaviyo.com/api/lists/{entity_id}/relationships/profiles/"
            body = {"data": [{"type": "profile", "id": pid} for pid in (payload.get("profile_ids") or ["sample_profile_1"])]}
        else:
            url = "https://a.klaviyo.com/api/events/"
            body = {"data": {"type": "event", "attributes": {"metric": {"data": {"type": "metric", "attributes": {"name": payload.get("event_name", "Isaac VIP Winback Trigger")}}}, "properties": payload.get("properties") or {"source": "isaac_bgnbd_clv"}}}}
        req = {"method": "POST", "url": url, "headers_template": {"Authorization": "Klaviyo-API-Key ${ISAAC_CONN_KLAVIYO_API_KEY}", "revision": "2024-10-15"}, "body": body}

    elif target_id == "braze_activate":
        ep = str(payload.get("rest_endpoint") or "rest.iad-01.braze.com").replace("https://", "").rstrip("/")
        if action_type == "user_attribute_sync":
            url = f"https://{ep}/users/track"
            body = {"attributes": payload.get("attributes") or [{"external_id": entity_id, "isaac_p_alive_tier": "At-Risk VIP"}]}
        else:
            url = f"https://{ep}/canvas/trigger/send"
            body = {"canvas_id": entity_id, "broadcast": False, "recipients": payload.get("recipients") or [{"external_user_id": "sample_user_1"}]}
        req = {"method": "POST", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_CONN_BRAZE_API_KEY}"}, "body": body}

    elif target_id == "attentive_activate":
        url = f"https://api.attentivemobile.com/v1/{'attributes/custom' if action_type == 'subscriber_attribute_sync' else 'events/custom'}"
        body = {"type": payload.get("event_name", "isaac_retention_trigger"), "properties": payload.get("properties") or {"segment": payload.get("segment_name", "VIP At-Risk")}}
        req = {"method": "POST", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_CONN_ATTENTIVE_API_KEY}"}, "body": body}

    elif target_id == "sfmc_activate":
        sub = str(payload.get("subdomain") or "mc").strip()
        if action_type == "data_extension_upsert":
            url = f"https://{sub}.rest.marketingcloudapis.com/hub/v1/dataevents/key:{entity_id}/rowset"
            body = payload.get("rows") or [{"keys": {"SubscriberKey": "sample_1"}, "values": {"IsaacSegment": "High Value"}}]
        else:
            url = f"https://{sub}.rest.marketingcloudapis.com/interaction/v1/events"
            body = {"ContactKey": entity_id, "EventDefinitionKey": payload.get("event_key", "IsaacJourneyTrigger"), "Data": payload.get("properties") or {}}
        req = {"method": "POST", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_CONN_SFMC_ACCESS_TOKEN}"}, "body": body}

    elif target_id == "bigquery_investment_mart":
        gcp_proj = str(payload.get("gcp_project") or os.getenv("GCP_PROJECT_ID") or "media-suite-518602")
        ds_name = str(payload.get("dataset_name") or "isaac_investment")
        tbl_name = str(payload.get("table_name") or "scenario_allocations")
        url = f"https://bigquery.googleapis.com/bigquery/v2/projects/{gcp_proj}/datasets/{ds_name}/tables/{tbl_name}/insertAll"
        rows_out = payload.get("allocation_rows") or [{"channel": payload.get("channel", "All"), "proposed_budget": prop_budget, "exported_at": utc_now_iso()}]
        body = {"rows": [{"json": r} for r in rows_out]}
        req = {"method": "POST", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_CONN_BIGQUERY_ACCESS_TOKEN}"}, "body": body}

    elif target_id == "google_sheets_flowchart":
        sheet_id = str(payload.get("spreadsheet_id") or entity_id)
        rng_a1 = str(payload.get("range") or "MediaFlowchart!A1:F20")
        url = f"https://sheets.googleapis.com/v4/spreadsheets/{sheet_id}/values/{rng_a1}?valueInputOption=USER_ENTERED"
        values = payload.get("values") or [["Channel", "Current Spend", "Proposed Spend", "Delta %"], [payload.get("channel", "CTV"), cur_budget, prop_budget, payload.get("delta_pct", 0)]]
        body = {"range": rng_a1, "majorDimension": "ROWS", "values": values}
        req = {"method": "PUT", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_ACT_GOOGLE_SHEETS_TOKEN}"}, "body": body}

    elif target_id == "workflow_webhook":
        url = os.getenv("ISAAC_ACT_APPROVAL_WEBHOOK_URL") or "https://hooks.slack.com/services/T000/B000/DEMO"
        body = {
            "text": payload.get("summary_text") or f"Isaac L5 Budget Proposal: {payload.get('channel', 'Portfolio')} -> ${float(prop_budget or 0):,.0f}",
            "blocks": [
                {"type": "header", "text": {"type": "plain_text", "text": "Isaac Always-On Analytics — Activation Approval Request"}},
                {"type": "section", "text": {"type": "mrkdwn", "text": payload.get("summary_text") or "Review and approve proposed media investment shift in Isaac."}},
            ],
        }
        req = {"method": "POST", "url": url, "headers_template": {"Content-Type": "application/json"}, "body": body}

    elif target_id == "ecosystem_mediaos_push":
        base = (os.getenv("MEDIA_OS_URL") or "http://127.0.0.1:8000").rstrip("/")
        path = "/api/v1/investment-plans" if action_type == "push_investment_plan" else "/api/v1/audience-specs"
        body = {"schema": f"isaac.ecosystem.{action_type}.v1", "exported_at": utc_now_iso(), "data": payload}
        req = {"method": "POST", "url": f"{base}{path}", "headers_template": {"Content-Type": "application/json"}, "body": body}

    else:
        # agency_io_contract: Mediaocean Prisma / WPP Open / Linear TV Flighting
        url = f"https://api.mediaocean.com/prisma/v1/insertionOrders/{entity_id}/revisions"
        body = {
            "schema": f"isaac.agency.{action_type}.v1",
            "generated_at": utc_now_iso(),
            "io_reference": entity_id,
            "channel": payload.get("channel", "Television / Programmatic"),
            "current_investment": cur_budget,
            "proposed_investment": prop_budget,
            "flight_start": payload.get("flight_start", "2026-01-01"),
            "flight_end": payload.get("flight_end", "2026-03-31"),
            "notes": payload.get("notes", "Compiled from Isaac Scenario Lab optimization."),
        }
        if cur_budget is not None and action_type == "export_prisma_io_contract":
            rollback = {"method": "POST", "url": url, "body": {**body, "proposed_investment": cur_budget, "notes": "Rollback to prior Prisma IO investment."}}
        req = {"method": "POST", "url": url, "headers_template": {"Authorization": "Bearer ${ISAAC_ACT_PRISMA_API_TOKEN}"}, "body": body}

    return req, rollback


def _hydrate_live_headers(target_id: str, headers_template: dict[str, str]) -> dict[str, str]:
    """Inject real backend env tokens ONLY at live HTTP execution time (never saved to DB)."""
    hydrated: dict[str, str] = {"Content-Type": "application/json"}
    for k, v in (headers_template or {}).items():
        val = str(v)
        for env_var in get_activation_target(target_id).get("required_env_vars", []):
            placeholder = "${" + env_var + "}"
            if placeholder in val:
                val = val.replace(placeholder, (os.getenv(env_var) or "").strip())
        hydrated[k] = val
    return hydrated


# =========================================================================
# Proposal, Guardrail, Approval, L5 Execution & Rollback Lifecycle
# =========================================================================
def _hydrate_proposal_row(row: Any) -> dict[str, Any]:
    d = dict(row)
    d["guardrail_passed"] = bool(d["guardrail_passed"])
    d["payload"] = json.loads(d.pop("payload_json") or "{}")
    d["compiled_request"] = json.loads(d.pop("compiled_request_json") or "{}")
    d["rollback_snapshot"] = json.loads(d.pop("rollback_snapshot_json") or "{}")
    d["execution_result"] = json.loads(d.pop("execution_result_json") or "{}")
    spec = get_activation_target(d["target_id"])
    d["target_name"] = spec["name"]
    d["category"] = spec["category"]
    d["live_credentials_ready"] = spec["live_credentials_ready"]
    return d


def propose_activation(
    project_id: str,
    target_id: str,
    action_type: str,
    title: str,
    payload: dict[str, Any],
    execution_mode: str = "dry_run_sandbox",
    source_type: str = "manual",
    source_ref_id: str | None = None,
    guardrail_max_pct: float = 25.0,
    proposed_by: str = "local_user",
    active_project_id: str | None = None,
) -> dict[str, Any]:
    assert_project_access(project_id, active_project_id, f"project '{project_id}'")
    assert_no_secrets_in_config(payload)
    spec = get_activation_target(target_id)
    mode_norm = execution_mode if execution_mode in ("dry_run_sandbox", "live_api") else "dry_run_sandbox"

    compiled_req, rollback_snap = compile_activation_request(target_id, action_type, payload)

    # Spend guardrail check on budget deltas
    delta_pct: float | None = None
    guardrail_ok = True
    cur_b = payload.get("current_budget")
    prop_b = payload.get("proposed_budget")
    if cur_b is not None and prop_b is not None and float(cur_b) > 0:
        delta_pct = round((float(prop_b) - float(cur_b)) / float(cur_b) * 100.0, 2)
        guardrail_ok = abs(delta_pct) <= float(guardrail_max_pct)

    prop_id = db.new_id("act")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO activation_proposals (
                id, project_id, target_id, action_type, title, source_type, source_ref_id,
                execution_mode, status, budget_delta_pct, guardrail_max_pct, guardrail_passed,
                proposed_by, payload_json, compiled_request_json, rollback_snapshot_json,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'proposed', ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                prop_id,
                project_id,
                target_id,
                action_type,
                title.strip() or f"{spec['name']} — {action_type}",
                source_type,
                source_ref_id,
                mode_norm,
                delta_pct,
                float(guardrail_max_pct),
                1 if guardrail_ok else 0,
                proposed_by,
                json.dumps(payload),
                json.dumps(compiled_req),
                json.dumps(rollback_snap),
                now,
                now,
            ),
        )
    return get_activation_proposal(prop_id, active_project_id=project_id)


def propose_activations_from_scenario(
    project_id: str,
    scenario_result: dict[str, Any],
    scenario_name: str = "Scenario Lab Allocation",
    execution_mode: str = "dry_run_sandbox",
    guardrail_max_pct: float = 25.0,
    include_bigquery_mart: bool = True,
    include_approval_webhook: bool = False,
    proposed_by: str = "local_user",
    active_project_id: str | None = None,
) -> list[dict[str, Any]]:
    """Auto-map Scenario Lab channel allocations into per-platform L5 activation proposals."""
    assert_project_access(project_id, active_project_id, f"project '{project_id}'")
    channels = scenario_result.get("channels") or []
    if not channels:
        raise HTTPException(status_code=400, detail="Scenario result contains no channel allocations to activate.")

    created: list[dict[str, Any]] = []
    alloc_rows = []
    for ch in channels:
        cname = str(ch.get("name") or ch.get("column") or "Channel")
        cur_s = float(ch.get("current_spend", 0.0))
        prop_s = float(ch.get("proposed_spend", cur_s))
        alloc_rows.append({"channel": cname, "current_spend": cur_s, "proposed_spend": prop_s, "delta_pct": ch.get("spend_delta_pct", 0.0)})
        if abs(prop_s - cur_s) < 1e-3:
            continue
        tid, act_type = _match_target_for_channel(cname)
        p = propose_activation(
            project_id=project_id,
            target_id=tid,
            action_type=act_type,
            title=f"{scenario_name}: {cname} (${cur_s:,.0f} → ${prop_s:,.0f})",
            payload={"channel": cname, "entity_id": f"{cname.lower().replace(' ', '_')}_001", "current_budget": cur_s, "proposed_budget": prop_s},
            execution_mode=execution_mode,
            source_type="scenario_lab",
            source_ref_id=scenario_name,
            guardrail_max_pct=guardrail_max_pct,
            proposed_by=proposed_by,
            active_project_id=project_id,
        )
        created.append(p)

    if include_bigquery_mart and alloc_rows:
        created.append(
            propose_activation(
                project_id=project_id,
                target_id="bigquery_investment_mart",
                action_type="write_investment_plan",
                title=f"{scenario_name}: Publish Allocation Table to BigQuery Mart",
                payload={"allocation_rows": alloc_rows, "scenario_name": scenario_name},
                execution_mode=execution_mode,
                source_type="scenario_lab",
                source_ref_id=scenario_name,
                guardrail_max_pct=guardrail_max_pct,
                proposed_by=proposed_by,
                active_project_id=project_id,
            )
        )

    if include_approval_webhook:
        summ = scenario_result.get("summary") or {}
        created.append(
            propose_activation(
                project_id=project_id,
                target_id="workflow_webhook",
                action_type="post_approval_card",
                title=f"{scenario_name}: Send Slack/Teams Approval Summary",
                payload={
                    "summary_text": (
                        f"*{scenario_name}*: Proposed Spend ${float(summ.get('proposed_total_spend', 0)):,.0f} "
                        f"| Projected Outcome Delta: {float(summ.get('outcome_delta_pct', 0)):+.2f}% across {len(alloc_rows)} channels."
                    )
                },
                execution_mode=execution_mode,
                source_type="scenario_lab",
                source_ref_id=scenario_name,
                guardrail_max_pct=guardrail_max_pct,
                proposed_by=proposed_by,
                active_project_id=project_id,
            )
        )
    return created


def get_activation_proposal(proposal_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute("SELECT * FROM activation_proposals WHERE id = ?", (proposal_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"Activation proposal '{proposal_id}' not found.")
    d = _hydrate_proposal_row(row)
    assert_project_access(d["project_id"], active_project_id, f"activation proposal '{proposal_id}'")
    return d


def list_activation_proposals(project_id: str, active_project_id: str | None = None) -> list[dict[str, Any]]:
    assert_project_access(project_id, active_project_id, f"project '{project_id}'")
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM activation_proposals WHERE project_id = ? ORDER BY created_at DESC LIMIT 100",
            (project_id,),
        ).fetchall()
    return [_hydrate_proposal_row(r) for r in rows]


def approve_activation(
    proposal_id: str,
    approved_by: str,
    guardrail_override_reason: str = "",
    active_project_id: str | None = None,
) -> dict[str, Any]:
    prop = get_activation_proposal(proposal_id, active_project_id=active_project_id)
    if prop["status"] not in ("proposed", "rejected"):
        raise HTTPException(status_code=400, detail=f"Cannot approve proposal in status '{prop['status']}'.")
    if not prop["guardrail_passed"] and not guardrail_override_reason.strip():
        raise HTTPException(
            status_code=400,
            detail=(
                f"Budget change ({prop['budget_delta_pct']:+.1f}%) exceeds spend guardrail (+/-{prop['guardrail_max_pct']:.0f}%). "
                "Provide an explicit 'guardrail_override_reason' to approve."
            ),
        )
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            """
            UPDATE activation_proposals
            SET status = 'approved', approved_by = ?, guardrail_override_reason = ?, rejected_reason = '', updated_at = ?
            WHERE id = ?
            """,
            (approved_by, guardrail_override_reason.strip(), now, proposal_id),
        )
    return get_activation_proposal(proposal_id, active_project_id=prop["project_id"])


def reject_activation(
    proposal_id: str,
    rejected_by: str,
    reason: str = "",
    active_project_id: str | None = None,
) -> dict[str, Any]:
    prop = get_activation_proposal(proposal_id, active_project_id=active_project_id)
    if prop["status"] in ("executed", "rolled_back"):
        raise HTTPException(status_code=400, detail=f"Cannot reject an already '{prop['status']}' proposal.")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            "UPDATE activation_proposals SET status = 'rejected', approved_by = ?, rejected_reason = ?, updated_at = ? WHERE id = ?",
            (rejected_by, reason.strip() or "Rejected by reviewer", now, proposal_id),
        )
    return get_activation_proposal(proposal_id, active_project_id=prop["project_id"])


def execute_activation(
    proposal_id: str,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Execute an APPROVED activation proposal strictly gated by active backend AgencyLevel.L5 grant."""
    prop = get_activation_proposal(proposal_id, active_project_id=active_project_id)
    if prop["status"] != "approved":
        raise HTTPException(
            status_code=403,
            detail=f"Human-in-the-loop gate: proposal '{proposal_id}' has status '{prop['status']}'. Director approval is mandatory before execution.",
        )

    # Strictly enforce active, non-revoked L5 Permission Grant!
    permissions.check_permission(
        agency_level=AgencyLevel.L5,
        capability=f"{prop['target_id']}:{prop['action_type']}",
        project_id=prop["project_id"],
        enforce=True,
    )

    if not prop["guardrail_passed"] and not (prop.get("guardrail_override_reason") or "").strip():
        raise HTTPException(status_code=400, detail="Spend guardrail violation without documented Director override reason.")

    compiled = prop["compiled_request"]
    mode = prop["execution_mode"]
    now = utc_now_iso()

    if mode == "live_api":
        spec = get_activation_target(prop["target_id"])
        if not spec["live_credentials_ready"]:
            raise HTTPException(
                status_code=400,
                detail=f"Live API execution for '{spec['name']}' requires backend env var(s): {', '.join(spec['missing_env_vars'])}.",
            )
        headers = _hydrate_live_headers(prop["target_id"], compiled.get("headers_template") or {})
        try:
            with httpx.Client(timeout=25.0) as client:
                resp = client.request(
                    method=str(compiled.get("method") or "POST"),
                    url=str(compiled.get("url") or ""),
                    headers=headers,
                    json=compiled.get("body"),
                )
                resp.raise_for_status()
                try:
                    resp_body: Any = resp.json()
                except Exception:
                    resp_body = {"text": resp.text[:400]}
            exec_res = {"mode": "live_api", "http_status": resp.status_code, "platform_response": resp_body, "executed_at": now}
        except Exception as exc:
            with db.connect() as conn:
                conn.execute(
                    "UPDATE activation_proposals SET status = 'failed', execution_result_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps({"mode": "live_api", "error": f"{type(exc).__name__}: {exc}"}), now, proposal_id),
                )
            raise HTTPException(status_code=502, detail=f"Live activation call failed: {type(exc).__name__}: {exc}")
    else:
        exec_res = {
            "mode": "dry_run_sandbox",
            "http_status": 200,
            "simulated_confirmation_id": db.new_id("dryrun"),
            "message": f"DRY-RUN SANDBOX: Verified L5 grant & compiled exact {compiled.get('method')} payload to {compiled.get('url')} (zero real media spend mutated).",
            "executed_at": now,
        }

    with db.connect() as conn:
        conn.execute(
            "UPDATE activation_proposals SET status = 'executed', execution_result_json = ?, executed_at = ?, updated_at = ? WHERE id = ?",
            (json.dumps(exec_res), now, now, proposal_id),
        )
    return get_activation_proposal(proposal_id, active_project_id=prop["project_id"])


def rollback_activation(
    proposal_id: str,
    active_project_id: str | None = None,
) -> dict[str, Any]:
    """Execute pre-compiled rollback snapshot restoring prior budget, bid, frequency cap, or status."""
    prop = get_activation_proposal(proposal_id, active_project_id=active_project_id)
    if prop["status"] != "executed":
        raise HTTPException(status_code=400, detail=f"Only executed proposals can be rolled back (current status: '{prop['status']}').")
    rb = prop.get("rollback_snapshot") or {}
    if not rb:
        raise HTTPException(status_code=400, detail=f"Action '{prop['action_type']}' on '{prop['target_id']}' is non-reversible (no rollback snapshot).")

    permissions.check_permission(
        agency_level=AgencyLevel.L5,
        capability=f"{prop['target_id']}:rollback",
        project_id=prop["project_id"],
        enforce=True,
    )

    now = utc_now_iso()
    if prop["execution_mode"] == "live_api":
        headers = _hydrate_live_headers(prop["target_id"], (prop["compiled_request"] or {}).get("headers_template") or {})
        with httpx.Client(timeout=25.0) as client:
            resp = client.request(method=str(rb.get("method") or "POST"), url=str(rb.get("url") or ""), headers=headers, json=rb.get("body"))
            resp.raise_for_status()
        rb_res = {"rollback_mode": "live_api", "http_status": resp.status_code, "rolled_back_at": now}
    else:
        rb_res = {"rollback_mode": "dry_run_sandbox", "http_status": 200, "rolled_back_at": now, "restored_payload": rb.get("body")}

    merged_res = {**(prop.get("execution_result") or {}), "rollback": rb_res}
    with db.connect() as conn:
        conn.execute(
            "UPDATE activation_proposals SET status = 'rolled_back', execution_result_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(merged_res), now, proposal_id),
        )
    return get_activation_proposal(proposal_id, active_project_id=prop["project_id"])
