"""Outcome-Based Verification Suite — Priority 3: 17-Platform Live & Sandbox Data Connectors."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend.analytics.dispatcher import execute_registered_method
from backend.api.main import (
    ConnectionCreateReq,
    connectors_create,
    connectors_delete,
    connectors_list,
    connectors_sync,
    connectors_test,
)
from backend.connectors.engine import (
    assert_no_secrets_in_config,
    create_connection,
    list_connector_catalog,
    list_sync_runs,
    sync_connection,
    test_connection as run_test_connection,
    validate_readonly_sql,
)
from backend.core.models import utc_now_iso
from backend.ingestion.engineer import execute_engineer_pipeline, suggest_join_plan
from backend.ingestion.service import get_dataset_mappings_dict
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


def _make_request(project_id: str | None = None) -> Request:
    headers = []
    if project_id:
        headers.append((b"x-isaac-project-id", project_id.encode("utf-8")))
    return Request({"type": "http", "method": "POST", "path": "/", "headers": headers})


def _create_temp_project(name: str) -> str:
    pid = db.new_id("proj")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO projects (id, name, description, business_context_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (pid, name, "Priority 3 connector test project", "{}", now, now),
        )
    return pid


def test_p3_connector_catalog_17_platforms_and_metrics_completeness():
    """Verify all 17 warehouses, paid media, and owned/commerce connectors have complete API metric metadata."""
    catalog = list_connector_catalog()
    ids = {c["connector_id"] for c in catalog}
    expected = {
        # 3 Warehouses
        "bigquery", "snowflake", "databricks",
        # 8 Paid Media
        "meta_ads", "google_ads", "dv360", "cm360", "tiktok_ads", "linkedin_ads", "amazon_ads", "the_trade_desk",
        # 6 Owned & Commerce
        "klaviyo", "braze", "sfmc", "attentive", "shopify", "ga4",
    }
    assert expected == ids, f"Catalog mismatch: missing={expected - ids}, extra={ids - expected}"

    for spec in catalog:
        assert len(spec["public_api_metrics"]) >= 2, f"{spec['connector_id']} missing public_api_metrics"
        assert len(spec["public_api_dimensions"]) >= 1, f"{spec['connector_id']} missing public_api_dimensions"
        assert len(spec["restricted_or_unavailable"]) >= 1, f"{spec['connector_id']} missing restriction disclosure"
        assert len(spec["canonical_mapping"]) >= 4, f"{spec['connector_id']} missing canonical_mapping"
        assert spec["credential_storage"] == "backend_env_or_secret_manager"

    assert len(list_connector_catalog("warehouse")) == 3
    assert len(list_connector_catalog("paid_media")) == 8
    assert len(list_connector_catalog("owned_commerce")) == 6


def test_p3_security_readonly_sql_credential_hygiene_and_project_isolation():
    """Verify read-only warehouse SQL guard, zero-secret config enforcement, and 403 project isolation."""
    # 1) Read-only SQL guard
    assert validate_readonly_sql("SELECT date, spend FROM `proj.ds.tbl` LIMIT 100;").startswith("SELECT")
    assert validate_readonly_sql("WITH base AS (SELECT 1 AS a) SELECT * FROM base").startswith("WITH")

    for bad_sql in [
        "DROP TABLE marketing.sales",
        "DELETE FROM marketing.sales WHERE 1=1",
        "UPDATE marketing.sales SET spend = 0",
        "INSERT INTO marketing.sales VALUES (1, 2)",
        "TRUNCATE TABLE marketing.sales",
        "SELECT 1; DROP TABLE marketing.sales",
    ]:
        with pytest.raises(HTTPException) as exc:
            validate_readonly_sql(bad_sql)
        assert exc.value.status_code == 400

    # 2) Zero-secret SQLite config guard
    for bad_cfg in [
        {"api_key": "pk_live_123456"},
        {"access_token": "EAAB_secret"},
        {"shop_domain": "shpat_1234567890abcdef"},
        {"account_id": "AQ.Ab8RN6I-secret"},
    ]:
        with pytest.raises(HTTPException) as exc:
            assert_no_secrets_in_config(bad_cfg)
        assert exc.value.status_code == 400

    # 3) Cross-project isolation (403)
    proj_a = _create_temp_project("P3 Isolation A")
    proj_b = _create_temp_project("P3 Isolation B")
    conn_a = connectors_create(
        ConnectionCreateReq(project_id=proj_a, connector_id="bigquery", name="BQ A", mode="sandbox_demo"),
        request=_make_request(proj_a),
    )

    with pytest.raises(HTTPException) as exc_list:
        connectors_list(request=_make_request(proj_b), project_id=proj_a)
    assert exc_list.value.status_code == 403

    with pytest.raises(HTTPException) as exc_test:
        connectors_test(conn_a["id"], request=_make_request(proj_b))
    assert exc_test.value.status_code == 403

    with pytest.raises(HTTPException) as exc_sync:
        connectors_sync(conn_a["id"], request=_make_request(proj_b))
    assert exc_sync.value.status_code == 403

    with pytest.raises(HTTPException) as exc_del:
        connectors_delete(conn_a["id"], request=_make_request(proj_b))
    assert exc_del.value.status_code == 403


def test_p3_live_api_drivers_bigquery_meta_and_klaviyo():
    """Verify mocked live HTTP API syncs for BigQuery, Meta Ads v21, and Klaviyo parse & map exact figures."""
    proj_id = _create_temp_project("P3 Live Drivers")

    # 1) BigQuery REST Live Sync
    bq_conn = create_connection(
        project_id=proj_id,
        connector_id="bigquery",
        name="WPP BigQuery Mart",
        mode="live_api",
        config={"gcp_project": "media-suite-518602", "dataset_name": "mart", "sql_query": "SELECT date, channel, spend, revenue FROM `media-suite-518602.mart.daily`"},
        active_project_id=proj_id,
    )
    bq_mock_resp = MagicMock()
    bq_mock_resp.raise_for_status.return_value = None
    bq_mock_resp.json.return_value = {
        "schema": {"fields": [{"name": "date"}, {"name": "channel"}, {"name": "spend"}, {"name": "revenue"}]},
        "rows": [
            {"f": [{"v": "2025-05-01"}, {"v": "CTV"}, {"v": "25000"}, {"v": "95000"}]},
            {"f": [{"v": "2025-05-08"}, {"v": "Paid Search"}, {"v": "15000"}, {"v": "72000"}]},
        ],
    }
    with patch.dict("os.environ", {"ISAAC_CONN_BIGQUERY_ACCESS_TOKEN": "test_bq_token"}, clear=False), \
         patch("backend.connectors.engine.httpx.Client") as mock_cli_cls:
        mock_cli_cls.return_value.__enter__.return_value.post.return_value = bq_mock_resp
        assert run_test_connection(bq_conn["id"], active_project_id=proj_id)["ok"] is True
        bq_sync = sync_connection(bq_conn["id"], active_project_id=proj_id)

    assert bq_sync["mode"] == "live_api"
    assert bq_sync["rows_ingested"] == 2
    bq_df = parquet_store.read_dataframe(bq_sync["dataset"]["parquet_path"])
    assert abs(float(bq_df["spend"].sum()) - 40_000.0) < 0.01
    assert abs(float(bq_df["revenue"].sum()) - 167_000.0) < 0.01

    # 2) Meta Ads Marketing API v21 Live Sync
    meta_conn = create_connection(
        project_id=proj_id,
        connector_id="meta_ads",
        name="Meta Live Account",
        mode="live_api",
        config={"ad_account_id": "act_99887766", "date_preset": "last_30d"},
        active_project_id=proj_id,
    )
    meta_mock_resp = MagicMock()
    meta_mock_resp.raise_for_status.return_value = None
    meta_mock_resp.json.return_value = {
        "data": [
            {
                "date_start": "2025-05-01",
                "campaign_name": "Prospecting_Reels",
                "ad_name": "Video_A",
                "spend": "1250.50",
                "impressions": "100000",
                "reach": "48000",
                "inline_link_clicks": "1850",
                "actions": [{"action_type": "purchase", "value": "42"}],
                "action_values": [{"action_type": "purchase", "value": "4820.00"}],
            }
        ]
    }
    with patch.dict("os.environ", {"ISAAC_CONN_META_ACCESS_TOKEN": "test_meta_token"}, clear=False), \
         patch("backend.connectors.engine.httpx.Client") as mock_cli_cls:
        mock_cli_cls.return_value.__enter__.return_value.get.return_value = meta_mock_resp
        meta_sync = sync_connection(meta_conn["id"], active_project_id=proj_id)

    assert meta_sync["rows_ingested"] == 1
    meta_df = parquet_store.read_dataframe(meta_sync["dataset"]["parquet_path"])
    assert abs(float(meta_df["spend"].iloc[0]) - 1250.50) < 0.01
    assert abs(float(meta_df["purchases"].iloc[0]) - 42.0) < 0.01
    assert abs(float(meta_df["purchase_value"].iloc[0]) - 4820.00) < 0.01
    meta_maps = get_dataset_mappings_dict(meta_sync["dataset"]["id"])
    assert meta_maps.get("spend") == "spend"
    assert meta_maps.get("purchase_value") == "revenue"

    # 3) Klaviyo Reporting API Live Sync
    klav_conn = create_connection(
        project_id=proj_id,
        connector_id="klaviyo",
        name="Klaviyo Live CRM",
        mode="live_api",
        config={},
        active_project_id=proj_id,
    )
    klav_mock_resp = MagicMock()
    klav_mock_resp.raise_for_status.return_value = None
    klav_mock_resp.json.return_value = {
        "data": {
            "attributes": {
                "results": [
                    {
                        "groupings": {"send_time": "2025-05-05T10:00:00Z", "send_channel": "email", "campaign_id": "CMP_SPRING"},
                        "statistics": {
                            "recipients": 50000,
                            "delivered": 49100,
                            "opens_unique": 19500,
                            "clicks_unique": 2400,
                            "unsubscribes": 110,
                            "bounced": 900,
                            "conversions": 220,
                            "conversion_value": 24500.0,
                        },
                    }
                ]
            }
        }
    }
    with patch.dict("os.environ", {"ISAAC_CONN_KLAVIYO_API_KEY": "test_klav_key"}, clear=False), \
         patch("backend.connectors.engine.httpx.Client") as mock_cli_cls:
        mock_cli_cls.return_value.__enter__.return_value.post.return_value = klav_mock_resp
        klav_sync = sync_connection(klav_conn["id"], active_project_id=proj_id)

    assert klav_sync["rows_ingested"] == 1
    assert any("Apple Mail Privacy Protection" in w for w in klav_sync["warnings"])
    klav_maps = get_dataset_mappings_dict(klav_sync["dataset"]["id"])
    assert klav_maps.get("recipients") == "sends"
    assert klav_maps.get("conversion_value") == "revenue"


def test_p3_cross_platform_sandbox_sync_into_engineer_unification():
    """End-to-end: Sync Meta Ads (Paid) + Klaviyo (Owned) + Shopify (Commerce) -> Unify in Priority 1 Engineer with 0% inflation."""
    proj_id = _create_temp_project("P3 Paid+Owned+Commerce E2E")

    c_meta = create_connection(proj_id, "meta_ads", "Meta Ads Sandbox", "sandbox_demo", {}, active_project_id=proj_id)
    c_klav = create_connection(proj_id, "klaviyo", "Klaviyo Sandbox", "sandbox_demo", {}, active_project_id=proj_id)
    c_shop = create_connection(proj_id, "shopify", "Shopify Sandbox", "sandbox_demo", {}, active_project_id=proj_id)

    s_meta = sync_connection(c_meta["id"], active_project_id=proj_id)
    s_klav = sync_connection(c_klav["id"], active_project_id=proj_id)
    s_shop = sync_connection(c_shop["id"], active_project_id=proj_id)

    assert s_meta["dataset"]["lineage"]["sync_mode"] == "sandbox_demo"
    assert len(list_sync_runs(proj_id, active_project_id=proj_id)) == 3

    # Suggest & Execute Priority 1 Engineer multi-dataset unification across Shopify + Meta + Klaviyo!
    ds_ids = [s_shop["dataset"]["id"], s_meta["dataset"]["id"], s_klav["dataset"]["id"]]
    plan = suggest_join_plan(ds_ids, base_dataset_id=s_shop["dataset"]["id"], goal_hint="Unify Shopify orders, Meta paid social, and Klaviyo email/SMS by week and state", active_project_id=proj_id)
    assert len(plan["steps"]) == 2

    unified = execute_engineer_pipeline(
        plan,
        materialize=True,
        output_name="Unified Shopify + Meta + Klaviyo",
        save_recipe=True,
        recipe_name="Shopify + Meta + Klaviyo Weekly",
        active_project_id=proj_id,
    )
    assert unified["has_inflation_risk"] is False, f"Unexpected inflation: {unified['inflation_warnings']}"
    assert unified["materialized_dataset"] is not None

    # Verify downstream Isaac analytics run cleanly on the unified cross-platform table
    desc = execute_registered_method(unified["materialized_dataset"]["id"], "descriptive_summary", {})
    assert desc.status == "completed"
    assert desc.methodology.row_count_used == unified["final_rows"]
