"""Outcome-Based Verification Suite — Priority 2: Clustering, Classification, PCA & Bidirectional SyntheticUSA Bridge."""
from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from adapters.ecosystem import (
    export_for_common_ground,
    export_for_synthetic_usa,
    export_synthetic_usa_1pd_csv,
    get_project_synthetic_usa_denominators,
    harmonize_to_synthetic_usa_spine,
    ingest_common_ground_context,
    ingest_synthetic_usa_denominators,
    push_to_synthetic_usa,
)
from backend.analytics.dispatcher import execute_registered_method
from backend.api.main import (
    SyntheticUsaIngestReq,
    synthetic_usa_export_json,
    synthetic_usa_ingest,
)
from backend.ingestion.service import ingest_dataframe
from backend.orchestration.ask_isaac import ask_isaac
from backend.storage.database import db
from backend.core.models import utc_now_iso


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
            (pid, name, "Priority 2 test project", "{}", now, now),
        )
    return pid


def _build_audience_dataset() -> pd.DataFrame:
    """Synthetic 1PD audience dataset with:
    - 3 cleanly separated behavioral clusters (Premium, Core, At-Risk)
    - 2 strong orthogonal latent factors across 6 numeric columns (for PCA)
    - Demographic columns matching SyntheticUSA spine harmonization (age, income, state, zip)
    """
    rng = np.random.default_rng(2026)
    rows = []
    specs = [
        # (segment, n, f1_center, f2_center, age_mu, inc_mu, state_choices)
        ("Premium", 60, 10.0, 8.0, 46, 175_000, ["NY", "California", "MA"]),
        ("Core", 60, 0.0, 0.0, 34, 82_000, ["TX", "IL", "FL"]),
        ("At-Risk", 60, -10.0, -8.0, 23, 34_000, ["OH", "PA", "GA"]),
    ]
    idx = 0
    for seg, n, c1, c2, age_mu, inc_mu, states in specs:
        f1 = rng.normal(c1, 0.9, size=n)
        f2 = rng.normal(c2, 0.9, size=n)
        for i in range(n):
            idx += 1
            rows.append({
                "customer_id": f"CUST_{idx:04d}",
                "loyalty_tier": seg,
                "state": states[i % len(states)],
                "zip": f"{10001 + (idx % 500):05d}",
                "age": int(np.clip(rng.normal(age_mu, 3.0), 19, 78)),
                "household_income": round(float(max(18_000, rng.normal(inc_mu, 8_000))), 0),
                # Factor 1 driven metrics (purchase velocity & spend intensity)
                "spend_intensity": round(float(50 + 4.0 * f1[i] + rng.normal(0, 0.3)), 3),
                "order_frequency": round(float(25 + 2.0 * f1[i] + rng.normal(0, 0.2)), 3),
                "basket_depth": round(float(30 + 3.0 * f1[i] + rng.normal(0, 0.25)), 3),
                # Factor 2 driven metrics (digital engagement)
                "email_open_rate": round(float(40 + 3.0 * f2[i] + rng.normal(0, 0.25)), 3),
                "app_sessions": round(float(35 + 2.5 * f2[i] + rng.normal(0, 0.2)), 3),
                "web_recency_score": round(float(45 + 3.5 * f2[i] + rng.normal(0, 0.25)), 3),
                "revenue": round(float(max(50.0, 500 + 35.0 * f1[i] + 20.0 * f2[i] + rng.normal(0, 12.0))), 2),
            })
    return pd.DataFrame(rows)


def test_optimal_k_clustering_and_pca_factor_analysis():
    """Verify auto_k clustering recovers k=3 with high silhouette & PCA captures the 2 latent factors."""
    proj_id = _create_temp_project("P2 Clustering & PCA")
    df = _build_audience_dataset()
    ds = ingest_dataframe(proj_id, "P2 Audience 1PD", "p2_audience.csv", "csv", df)
    feat_cols = [
        "spend_intensity", "order_frequency", "basket_depth",
        "email_open_rate", "app_sessions", "web_recency_score",
    ]

    # 1) Optimal-k Clustering
    clust_res = execute_registered_method(
        ds["id"],
        "audience_clustering",
        {"algorithm": "kmeans", "auto_k": True, "entity_column": "customer_id", "feature_columns": feat_cols},
    )
    assert clust_res.evidence_facts["n_clusters"].value == 3
    assert float(clust_res.evidence_facts["silhouette"].value) > 0.60
    table_ids = {t.table_id for t in clust_res.tables}
    assert {"cluster_profiles", "cluster_pca_loadings", "cluster_k_tuning"}.issubset(table_ids)
    assert any(c.chart_id == "cluster_optimal_k" for c in clust_res.charts)
    su_prof = clust_res.applied_context.get("synthetic_usa_audience_profile")
    assert su_prof is not None
    assert su_prof["n_clusters"] == 3
    assert len(su_prof["pca_loadings"]) == 6

    # 2) Dedicated PCA Factor Analysis
    pca_res = execute_registered_method(
        ds["id"],
        "pca_factor_analysis",
        {"feature_columns": feat_cols, "n_components": 4},
    )
    top2_var = float(pca_res.evidence_facts["pca_top2_var"].value)
    assert top2_var >= 90.0, f"Expected top 2 PCs to capture >=90% variance of 2-factor data, got {top2_var}"
    assert int(pca_res.evidence_facts["pca_dims_80"].value) <= 2
    assert {t.table_id for t in pca_res.tables} >= {"pca_factors", "pca_loadings"}
    assert "synthetic_usa_pca_profile" in pca_res.applied_context


def test_multiclass_lookalike_classification_categorical_and_numeric():
    """Verify multi-class classifier beats baseline on both categorical target and auto-tiered numeric KPI."""
    proj_id = _create_temp_project("P2 Lookalike Classifier")
    df = _build_audience_dataset()
    ds = ingest_dataframe(proj_id, "P2 Lookalike 1PD", "p2_lookalike.csv", "csv", df)
    feat_cols = [
        "spend_intensity", "order_frequency", "basket_depth",
        "email_open_rate", "app_sessions", "web_recency_score",
    ]

    # Case A: Explicit 3-class categorical target
    clf_cat = execute_registered_method(
        ds["id"],
        "lookalike_classification",
        {"target_column": "loyalty_tier", "feature_columns": feat_cols},
    )
    assert float(clf_cat.evidence_facts["clf_accuracy"].value) >= 0.85
    assert clf_cat.applied_context["beats_baseline"] is True
    assert clf_cat.evidence_facts["clf_classes"].value == 3
    assert {t.table_id for t in clf_cat.tables} >= {"clf_leaderboard", "clf_class_profiles", "clf_confusion"}
    assert "synthetic_usa_lookalike_profile" in clf_cat.applied_context
    assert clf_cat.applied_context["synthetic_usa_lookalike_profile"]["binned_from_numeric"] is False

    # Case B: Auto-tiered numeric KPI target ('revenue')
    clf_num = execute_registered_method(
        ds["id"],
        "lookalike_classification",
        {"target_column": "revenue", "feature_columns": feat_cols, "n_tiers": 3},
    )
    assert clf_num.applied_context["beats_baseline"] is True
    assert clf_num.applied_context["synthetic_usa_lookalike_profile"]["binned_from_numeric"] is True
    assert float(clf_num.evidence_facts["clf_accuracy"].value) >= 0.70


def test_bidirectional_synthetic_usa_bridge_and_reach_reconciliation():
    """Verify outbound spine harmonization + live/fallback push + inbound Census TAM auto-grounding in Reach & Frequency."""
    proj_a = _create_temp_project("P2 SyntheticUSA Project A")
    proj_b = _create_temp_project("P2 SyntheticUSA Project B")

    # 1) Outbound Spine Harmonization unit check
    sample_1pd = pd.DataFrame([
        {"age": 29, "household_income": 125_000, "state": "NY", "zip": 10001, "revenue": 420.0},
        {"age": 68, "household_income": 45_000, "state": "California", "zip": 90210, "revenue": 190.0},
        {"age": 42, "household_income": 275_000, "state": "TX", "zip": 75201, "revenue": 950.0},
    ])
    spine_df, mapped = harmonize_to_synthetic_usa_spine(sample_1pd)
    assert spine_df["state_fips"].tolist() == ["36", "06", "48"]
    assert spine_df["age_tier"].tolist() == ["25-34", "65-74", "35-44"]
    assert spine_df["hh_income_tier"].tolist() == ["100k-150k", "25k-50k", "250k+"]
    assert spine_df["zip"].tolist() == ["10001", "90210", "75201"]
    assert {"state_fips", "age_tier", "hh_income_tier", "zip"}.issubset(set(mapped.keys()))

    # 2) Outbound Audience Bridge JSON + 1PD CSV + Push (Offline Fallback & Mocked Live API)
    df_aud = _build_audience_dataset()
    ds_aud = ingest_dataframe(proj_a, "P2 Bridge Audience", "p2_bridge.csv", "csv", df_aud)
    clust_res = execute_registered_method(ds_aud["id"], "audience_clustering", {"auto_k": True, "entity_column": "customer_id"})

    bridge_pkg = export_for_synthetic_usa(ds_aud["id"], analysis_id=clust_res.analysis_id, active_project_id=proj_a)
    assert bridge_pkg["schema"] == "isaac.synthetic_usa.audience_bridge.v1"
    assert bridge_pkg["synthetic_usa_spine_version"] == "1.0.0"
    assert "synthetic_usa_audience_profile" in bridge_pkg["analytical_profiles"]
    assert bridge_pkg["mapped_spine_fields"]["state_fips"] == "state"

    csv_bytes = export_synthetic_usa_1pd_csv(ds_aud["id"], active_project_id=proj_a)
    parsed_csv = pd.read_csv(io.BytesIO(csv_bytes), dtype={"state_fips": str, "zip": str})
    assert {"state_fips", "age_tier", "hh_income_tier"}.issubset(set(parsed_csv.columns))
    assert len(parsed_csv) == len(df_aud)

    # Offline fallback when SYNTHETIC_USA_URL is unset
    with patch.dict("os.environ", {"SYNTHETIC_USA_URL": ""}, clear=False):
        push_off = push_to_synthetic_usa(ds_aud["id"], analysis_id=clust_res.analysis_id, active_project_id=proj_a)
        assert push_off["mode"] == "file_handoff_fallback"
        assert push_off["pushed_live"] is False

    # Mocked Live API push
    mock_resp = MagicMock()
    mock_resp.json.return_value = {"status": "scored", "matched_segments": 42}
    mock_resp.raise_for_status.return_value = None
    with patch("adapters.ecosystem.httpx.Client") as mock_client_cls:
        mock_client = mock_client_cls.return_value.__enter__.return_value
        mock_client.post.return_value = mock_resp
        push_live = push_to_synthetic_usa(
            ds_aud["id"],
            analysis_id=clust_res.analysis_id,
            target_url="http://synthetic-usa.internal:8000",
            active_project_id=proj_a,
        )
        assert push_live["mode"] == "live_api"
        assert push_live["pushed_live"] is True
        assert push_live["synthetic_usa_response"]["matched_segments"] == 42

    # 3) Inbound SyntheticUSA Matrix JSON -> Persists TAM Denominators & Materializes Dataset
    matrix_payload = {
        "kpis": {"total_tam_pop": 5_000_000, "headroom_pop": 3_400_000},
        "macro_personas": [
            {"macro_persona": "Affluent Metro Families", "denominator_pop": 2_200_000, "headroom_pop": 1_500_000},
            {"macro_persona": "Digital-First Young Pros", "denominator_pop": 2_800_000, "headroom_pop": 1_900_000},
        ],
        "segments": [
            {"segment_id": "SEG_1", "modal_state_name": "California", "denominator_pop": 2_000_000, "headroom_pop": 1_400_000},
            {"segment_id": "SEG_2", "modal_state_name": "New York", "denominator_pop": 1_500_000, "headroom_pop": 1_000_000},
            {"segment_id": "SEG_3", "modal_state_name": "Texas", "denominator_pop": 1_500_000, "headroom_pop": 1_000_000},
        ],
    }
    ingested = ingest_synthetic_usa_denominators(
        project_id=proj_a,
        payload=matrix_payload,
        materialize_dataset=True,
        active_project_id=proj_a,
    )
    assert ingested["denominators"]["total_tam_pop"] == 5_000_000
    assert ingested["denominators"]["states_count"] == 3
    assert ingested["materialized_dataset"] is not None
    stored = get_project_synthetic_usa_denominators(proj_a)
    assert stored is not None and stored["total_tam_pop"] == 5_000_000

    # 4) Reach & Frequency AUTOMATICALLY uses synced SyntheticUSA 5,000,000 TAM denominator!
    rf_df = pd.DataFrame([
        {"channel": "CTV", "impressions": 4_000_000, "reach": 1_000_000, "spend": 120_000},
        {"channel": "Paid Social", "impressions": 6_000_000, "reach": 1_500_000, "spend": 90_000},
    ])
    ds_rf = ingest_dataframe(proj_a, "P2 Reach Media", "p2_reach.csv", "csv", rf_df)
    rf_res = execute_registered_method(ds_rf["id"], "reach_frequency_analysis", {})

    assert rf_res.applied_context["deduplication_method"] == "sainsbury_independence_synthetic_usa"
    # Exact Sainsbury formula with pop=5,000,000, r1=1M (20%), r2=1.5M (30%):
    # P(unreached) = 0.8 * 0.7 = 0.56 => Dedup Reach = 5,000,000 * 0.44 = 2,200,000
    expected_reach = 5_000_000 * (1.0 - (1.0 - 1_000_000 / 5_000_000) * (1.0 - 1_500_000 / 5_000_000))
    expected_freq = 10_000_000 / expected_reach
    assert abs(float(rf_res.evidence_facts["dedup_reach"].value) - expected_reach) < 1.0
    assert abs(float(rf_res.evidence_facts["port_freq"].value) - expected_freq) < 0.005
    assert any(a["source"] == "synthetic_usa_census_denominator" for a in rf_res.assumptions)

    # 5) Inbound Parquet file upload parses denominator_pop directly
    pq_buf = io.BytesIO()
    pd.DataFrame([
        {"segment_id": "P1", "modal_state_name": "Florida", "denominator_pop": 1_250_000, "headroom_pop": 900_000},
        {"segment_id": "P2", "modal_state_name": "Illinois", "denominator_pop": 750_000, "headroom_pop": 500_000},
    ]).to_parquet(pq_buf, index=False)
    pq_ing = ingest_synthetic_usa_denominators(
        project_id=proj_b,
        file_bytes=pq_buf.getvalue(),
        filename="synthetic_usa_export.parquet",
        materialize_dataset=False,
        active_project_id=proj_b,
    )
    assert pq_ing["denominators"]["total_tam_pop"] == 2_000_000

    # 6) Cross-project isolation (403) on SyntheticUSA bridge endpoints
    with pytest.raises(HTTPException) as exc_exp:
        synthetic_usa_export_json(ds_aud["id"], request=_make_request(proj_b))
    assert exc_exp.value.status_code == 403

    with pytest.raises(HTTPException) as exc_ing:
        synthetic_usa_ingest(
            proj_a,
            SyntheticUsaIngestReq(payload=matrix_payload, materialize_dataset=False),
            request=_make_request(proj_b),
        )
    assert exc_ing.value.status_code == 403


def test_common_ground_bidirectional_and_ask_isaac_p2_routing():
    """Verify Common Ground ClientCompany ingestion/FeedContribution export & Ask Isaac routing to PCA + Lookalike."""
    proj_id = _create_temp_project("P2 Common Ground & Ask")

    # Common Ground ClientCompany schema (mirrors commonground/types/commonground.ts)
    cg_company = {
        "name": "Acme Retail Group",
        "vertical": "Retail & Commerce",
        "quarterly": {
            "strategicPriorities": ["Expand high-LTV loyalty tier", "Improve CTV incremental reach"],
            "pressurePoints": ["Rising paid social CPMs"],
        },
        "opportunities": [
            {"title": "Loyalty Lookalike Expansion", "posture": "Offense", "recommendedPlay": "Sync Isaac clusters to SyntheticUSA"},
        ],
    }
    merged = ingest_common_ground_context(proj_id, cg_company)
    assert merged["client_name"] == "Acme Retail Group"
    assert merged["industry"] == "Retail & Commerce"
    assert any("Expand high-LTV loyalty tier" in o for o in merged["business_objectives"])
    assert len(merged["common_ground_opportunities"]) == 1

    # Ask Isaac natural-language routing to PCA & Lookalike Classification
    df = _build_audience_dataset()
    ds = ingest_dataframe(proj_id, "P2 NL Audience", "p2_nl.csv", "csv", df)

    ask_pca = ask_isaac(proj_id, ds["id"], "Run PCA factor analysis to inspect principal component loadings")
    assert ask_pca["analysis"]["methodology"]["method_id"] == "pca_factor_analysis"

    ask_clf = ask_isaac(proj_id, ds["id"], "Build a lookalike classification model to classify loyalty_tier propensity")
    assert ask_clf["analysis"]["methodology"]["method_id"] == "lookalike_classification"

    # Common Ground outbound FeedContribution payload
    cg_brief = export_for_common_ground(proj_id, ask_clf["analysis"]["analysis_id"])
    assert cg_brief["client"] == "Acme Retail Group"
    assert cg_brief["feed_contribution"]["type"] == "Solution"
    assert cg_brief["feed_contribution"]["vertical"] == "Retail & Commerce"
