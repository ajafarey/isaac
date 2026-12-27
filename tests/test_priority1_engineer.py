"""Priority 1 — Outcome-Based Automated Verification Suite for Engineer (Multi-Dataset Unification & Joining)."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from backend.api import main as api_main
from backend.core.models import ProjectCreate
from backend.ingestion.engineer import execute_engineer_pipeline, list_join_recipes, run_join_recipe, suggest_join_plan
from backend.ingestion.service import ingest_dataframe
from backend.storage.parquet_store import parquet_store


def _req(project_id: str | None = None) -> Request:
    headers = []
    if project_id:
        headers.append((b"x-isaac-project-id", project_id.encode("utf-8")))
    return Request({"type": "http", "method": "POST", "path": "/", "query_string": b"", "headers": headers})


def test_p1_engineer_three_disparate_sources_grain_alignment_and_zero_inflation():
    """Join 3 disparate datasets at different grains & key conventions:
    1) Weekly Sales by State Name (base)
    2) Daily Paid Media by US State Abbreviation (NY, CA, TX) -> must roll up daily->weekly AND normalize NY->New York!
    3) Daily Owned Email/SMS by lowercase state name -> must prefix overlapping columns & zero-inflate base revenue!"""
    # Dataset 1: Weekly Sales (base) — 4 weeks x 3 states = 12 rows, exact total sales = $120,000
    weeks = ["2025-01-06", "2025-01-13", "2025-01-20", "2025-01-27"]
    sales_rows = []
    for wk in weeks:
        for st in ("New York", "California", "Texas"):
            sales_rows.append({"week_date": wk, "state": st, "revenue": 10_000.0, "orders": 100})
    ds_sales = ingest_dataframe("proj_default", "Weekly POS Sales", "sales.csv", "csv", pd.DataFrame(sales_rows))

    # Dataset 2: Daily Paid Media (28 days x 3 state abbreviations = 84 rows, $100/day -> $700/wk/state = $8,400 total)
    media_rows = []
    for dt in pd.date_range("2025-01-06", periods=28, freq="D"):
        for abbr in ("NY", "CA", "TX"):
            media_rows.append({"date": dt.strftime("%Y-%m-%d"), "region": abbr, "spend": 100.0, "impressions": 5000})
    ds_media = ingest_dataframe("proj_default", "Meta Paid Media", "meta.csv", "csv", pd.DataFrame(media_rows))

    # Dataset 3: Daily Owned Klaviyo Email (28 days x 3 lowercase states, $10/day -> $70/wk/state, overlapping 'spend' column!)
    email_rows = []
    for dt in pd.date_range("2025-01-06", periods=28, freq="D"):
        for st_low in ("new york", "california", "texas"):
            email_rows.append({"send_date": dt.strftime("%Y-%m-%d"), "state_name": st_low, "spend": 10.0, "sends": 2000, "opens": 600})
    ds_email = ingest_dataframe("proj_default", "Klaviyo Owned Email", "klaviyo.csv", "csv", pd.DataFrame(email_rows))

    # 1. Auto-discover join plan across all 3 disparate datasets!
    plan = suggest_join_plan([ds_sales["id"], ds_media["id"], ds_email["id"]], base_dataset_id=ds_sales["id"])
    assert plan["base_dataset_id"] == ds_sales["id"]
    assert plan["target_date_grain"] == "week"
    assert len(plan["steps"]) == 2
    # Must detect state normalization for Meta Paid Media (NY -> New York)!
    media_step = next(s for s in plan["steps"] if s["right_dataset_id"] == ds_media["id"])
    assert media_step["normalize_keys"] == "state_to_name"
    assert len(media_step["left_keys"]) == 2  # Composite key: date + geography!

    # 2. Execute full pipeline + materialize + save reusable recipe
    res = execute_engineer_pipeline(
        plan,
        materialize=True,
        output_name="Unified Omnichannel Weekly",
        save_recipe=True,
        recipe_name="Omnichannel Weekly Recipe",
    )
    assert res["final_rows"] == 12
    assert res["has_inflation_risk"] is False
    for sa in res["step_audits"]:
        assert sa["match_rate_pct"] == 100.0
        assert sa["cardinality"] in ("1:1", "N:1")

    # Verify exact mathematical preservation: base revenue MUST remain exactly $120,000, Meta spend $8,400, Email sends 168,000!
    mat = res["materialized_dataset"]
    assert mat is not None
    df_uni = parquet_store.read_dataframe(mat["parquet_path"])
    assert abs(float(df_uni["revenue"].sum()) - 120_000.0) < 1e-4
    assert abs(float(df_uni["impressions"].sum()) - 420_000.0) < 1e-4
    assert abs(float(df_uni["sends"].sum()) - 168_000.0) < 1e-4

    # 3. Verify saved join recipe can be listed and re-run cleanly!
    recipes = list_join_recipes("proj_default")
    assert any(r["id"] == res["saved_recipe"]["id"] for r in recipes)
    rerun = run_join_recipe(res["saved_recipe"]["id"], materialize=True)
    assert rerun["final_rows"] == 12
    assert rerun["has_inflation_risk"] is False


def test_p1_engineer_detects_inflation_when_pre_agg_disabled_and_enforces_project_isolation():
    df_l = pd.DataFrame({"dma": ["Austin", "Seattle"], "revenue": [1000.0, 2000.0]})
    df_r = pd.DataFrame({"dma": ["Austin", "Austin", "Seattle"], "impressions": [500, 500, 800]})
    ds_l = ingest_dataframe("proj_default", "Left Base", "l.csv", "csv", df_l)
    ds_r = ingest_dataframe("proj_default", "Right Multi", "r.csv", "csv", df_r)

    # Without pre-aggregation -> MUST flag metric inflation!
    bad_spec = {
        "base_dataset_id": ds_l["id"],
        "steps": [{
            "right_dataset_id": ds_r["id"],
            "left_keys": ["dma"],
            "right_keys": ["dma"],
            "join_type": "left",
            "aggregate_before_join": False,
        }],
    }
    res_bad = execute_engineer_pipeline(bad_spec, materialize=False)
    assert res_bad["has_inflation_risk"] is True
    assert res_bad["final_rows"] == 3

    # Project isolation: cannot unify datasets across different projects!
    other_proj = api_main.create_project(ProjectCreate(name="Other Client Proj", client_id="other_c"))
    ds_other = ingest_dataframe(other_proj["id"], "Other Client File", "o.csv", "csv", df_r)
    with pytest.raises(HTTPException) as exc:
        suggest_join_plan([ds_l["id"], ds_other["id"]], active_project_id="proj_default")
    assert exc.value.status_code == 403


def test_p1_ask_isaac_natural_language_joining():
    """Verify Ask Isaac natural-language 'Join X and Y by dma' materializes an audited unified dataset."""
    df_a = pd.DataFrame({"date": ["2025-05-01", "2025-05-02"], "dma": ["Austin", "Chicago"], "revenue": [5000.0, 6000.0], "spend": [1000.0, 1200.0]})
    df_b = pd.DataFrame({"dma": ["Austin", "Chicago"], "population": [2_300_000, 9_500_000]})
    ds_a = ingest_dataframe("proj_default", "Campaign Sales NL", "nl_a.csv", "csv", df_a)
    ds_b = ingest_dataframe("proj_default", "Census Pop NL", "nl_b.csv", "csv", df_b)

    resp = api_main.ask_endpoint(
        api_main.AskReq(
            project_id="proj_default",
            dataset_id=ds_a["id"],
            question="Join Campaign Sales NL and Census Pop NL by dma",
        )
    )
    assert resp["analysis"]["methodology"]["method_id"] == "engineer_unification"
    assert resp["applied_context"]["unified_dataset_id"].startswith("ds_")
    assert resp["analysis"]["evidence_facts"]["eng_inflation"]["value"] == 0
