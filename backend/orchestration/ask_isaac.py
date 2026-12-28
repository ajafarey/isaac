"""Mode 2 — Ask Isaac conversational analytics orchestrator.
Implements P0 #2 (centralized filters), P0 #8 (deterministic post-LLM numerical verification),
P0 #12 (privacy-filtered LLM calls), P1 #13 (explicit Gemini vs deterministic reasoning mode),
P1 #14 (multi-step analytical reasoning), and P1 #15 (persistent inspectable conversational memory)."""
from __future__ import annotations

import json
import re
from typing import Any

from fastapi import HTTPException

from backend.analytics.common import compute_provenance_hash, persist_analysis_result
from backend.analytics.dispatcher import execute_registered_method
from backend.analytics.explore_and_discovery import run_discovery_engine
from backend.analytics.optimization import default_scenario_template, evaluate_and_optimize_scenario
from backend.core.filtering import extract_filters_from_question
from backend.core.models import (
    AgencyLevel,
    AnalysisResult,
    EvidentiaryClass,
    MethodologyLayer,
    QualityCheck,
    QuestionCategory,
    TableData,
    VerifiedMetric,
    utc_now_iso,
)
from backend.core.numerical_verifier import verify_narrative_numbers
from backend.core.permissions import assert_project_access, permissions, verify_conversation_project
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict
from backend.orchestration.llm_provider import llm_client
from backend.registry_engine import registry
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


PLANNER_SYSTEM_PROMPT = """You are Isaac, an expert marketing science and analytics orchestrator.
Given a user's business question, dataset schema metadata (never raw rows), business context, active conversational memory,
and the list of eligible registered analytical methodologies, plan 1 to 4 registered analytical steps to answer the question thoroughly.
You are NOT limited to a fixed list of questions—compose any valid sequence of eligible methods.
NEVER compute numbers yourself. Return strictly valid JSON:
{
  "steps": [
    {"method_id": "<eligible_method_id>", "params": {...}, "purpose": "<1-sentence why this step runs>"}
  ],
  "filters": [{"column": "<col>", "op": "eq|neq|in|not_in", "value": "<val_or_list>"}],
  "group_by": "<optional dimension column>",
  "comparison_period": "<optional YYYY-MM or month name>",
  "baseline_period": "<optional YYYY-MM>",
  "compare_yoy": false,
  "rationale": "<1-sentence overall plan>"
}"""

NARRATOR_SYSTEM_PROMPT = """You are Isaac's analytical communicator.
Given the user's question, business context, applied filters/periods, and VERIFIED computed results,
write a clear, executive-ready answer using ONLY the exact verified numbers provided—never invent, extrapolate, or alter any number,
and never confuse percentage change (%) with percentage points (pp).
Return strictly valid JSON:
{"answer": "<2-5 clear sentences grounded strictly in the verified facts>", "follow_ups": ["<q1>", "<q2>", "<q3>"]}"""


DEFAULT_SESSION_CONTEXT: dict[str, Any] = {
    "active_dataset_id": None,
    "selected_metrics": [],
    "applied_filters": [],
    "comparison_period": None,
    "baseline_period": None,
    "compare_yoy": False,
    "group_by": None,
    "business_objective": None,
    "previous_method_ids": [],
    "previous_analysis_id": None,
    "previous_findings_summary": None,
    "model_params": {},
    "scenario_assumptions": {},
    "investigation_steps": [],
}


def _load_session_context(conversation_id: str) -> dict[str, Any]:
    with db.connect() as conn:
        row = conn.execute("SELECT session_context_json, dataset_id FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    if not row:
        return dict(DEFAULT_SESSION_CONTEXT)
    raw = json.loads(row["session_context_json"] or "{}")
    merged = {**DEFAULT_SESSION_CONTEXT, **raw}
    if not merged.get("active_dataset_id"):
        merged["active_dataset_id"] = row["dataset_id"]
    return merged


def _save_session_context(conversation_id: str, ctx: dict[str, Any]) -> None:
    with db.connect() as conn:
        conn.execute(
            "UPDATE conversations SET session_context_json = ?, updated_at = ? WHERE id = ?",
            (json.dumps(ctx), utc_now_iso(), conversation_id),
        )


def get_conversation_context(conversation_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    verify_conversation_project(conversation_id, active_project_id)
    return {"conversation_id": conversation_id, "session_context": _load_session_context(conversation_id)}


def update_conversation_context(
    conversation_id: str,
    updates: dict[str, Any],
    active_project_id: str | None = None,
) -> dict[str, Any]:
    verify_conversation_project(conversation_id, active_project_id)
    ctx = _load_session_context(conversation_id)
    for k, v in updates.items():
        if k in DEFAULT_SESSION_CONTEXT:
            ctx[k] = v
    _save_session_context(conversation_id, ctx)
    return {"conversation_id": conversation_id, "session_context": ctx}


def reset_conversation_context(conversation_id: str, active_project_id: str | None = None) -> dict[str, Any]:
    verify_conversation_project(conversation_id, active_project_id)
    ctx = _load_session_context(conversation_id)
    fresh = {**DEFAULT_SESSION_CONTEXT, "active_dataset_id": ctx.get("active_dataset_id")}
    _save_session_context(conversation_id, fresh)
    return {"conversation_id": conversation_id, "session_context": fresh}


def _extract_month_hint(question: str) -> str | None:
    q = question.lower()
    m_iso = re.search(r"(20\d{2}-\d{2})", q)
    if m_iso:
        return m_iso.group(1)
    for m_name in ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"):
        if re.search(rf"\b{m_name}\b", q) or re.search(rf"\b{m_name[:3]}\b", q):
            return m_name
    return None


def _extract_kpi_hint(question: str) -> str | None:
    q = question.lower()
    for kpi in ("roas", "cpa", "cpc", "cpm", "ctr", "cvr", "aov", "cac", "mer", "profit", "revenue", "sales", "conversions", "open_rate", "unsubscribe_rate"):
        if re.search(rf"\b{kpi.replace('_', ' ')}\b", q) or re.search(rf"\b{kpi}\b", q):
            return "revenue" if kpi == "sales" else kpi
    return None


def _extract_pct_shift(question: str) -> tuple[float | None, str | None]:
    """Detect what-if investment shifts like 'increase investment by 15%' or 'reduce television by 20%'."""
    q = question.lower()
    m = re.search(r"(increase|raise|grow|add|boost|reduce|cut|decrease|lower)\s+([a-z0-9_ ]{2,25}?)\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*%", q)
    if not m:
        m2 = re.search(r"(\+|\-)?(\d+(?:\.\d+)?)\s*%\s*(increase|decrease|reduction|more|less)\s+(?:in\s+)?([a-z0-9_ ]{2,25})", q)
        if not m2:
            return None, None
        pct = float(m2.group(2))
        if m2.group(1) == "-" or m2.group(3) in ("decrease", "reduction", "less"):
            pct = -pct
        return pct, m2.group(4).strip()
    verb, target_txt, num = m.group(1), m.group(2).strip(), float(m.group(3))
    pct = -num if verb in ("reduce", "cut", "decrease", "lower") else num
    return pct, target_txt


def _merge_filters(existing: list[dict[str, Any]], incoming: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge conversational filters, letting new rules on the same column+op override older ones."""
    merged = list(existing)
    for nf in incoming:
        # Remove conflicting identical (column, op) or exact opposite include on same value
        merged = [
            f for f in merged
            if not (f.get("column") == nf.get("column") and f.get("op") == nf.get("op") and nf.get("op") in ("eq", "in"))
        ]
        if nf not in merged:
            merged.append(nf)
    return merged


def _build_deterministic_steps(
    question: str,
    profile: dict[str, Any],
    mappings: dict[str, str],
    eligible_ids: set[str],
    ctx: dict[str, Any],
    extracted_filters: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Deterministic multi-step planner honoring conversational memory and all analytical filters."""
    q_low = question.lower().strip()
    new_ctx = dict(ctx)

    # Reset filters if user explicitly says "reset filters" or "all channels"
    if any(tok in q_low for tok in ("clear filters", "reset filters", "all channels", "all data", "remove filter")):
        new_ctx["applied_filters"] = []
    elif extracted_filters:
        new_ctx["applied_filters"] = _merge_filters(new_ctx.get("applied_filters", []), extracted_filters)

    month_hint = _extract_month_hint(q_low)
    kpi_hint = _extract_kpi_hint(q_low)
    if month_hint:
        new_ctx["comparison_period"] = month_hint
    if kpi_hint:
        new_ctx["selected_metrics"] = [kpi_hint]

    # YoY follow-up detection ("compare it against last year", "year over year", "YoY")
    is_yoy_followup = any(tok in q_low for tok in ("last year", "year over year", "yoy", "prior year", "same month last year"))
    if is_yoy_followup:
        new_ctx["compare_yoy"] = True

    # Detect breakdown / group_by follow-ups ("break that down by market", "by channel", "prioritize markets")
    group_by_dim = None
    m_by = re.search(r"(?:break\s+(?:that|it|this)\s+down\s+by|group\s+by|split\s+by|by)\s+(market|markets|dma|region|state|geography|channel|channels|campaign|campaigns|creative|publisher|product|category)", q_low)
    if m_by:
        group_by_dim = m_by.group(1).rstrip("s")
        new_ctx["group_by"] = group_by_dim

    # Build base params inherited from context
    base_params: dict[str, Any] = {"question": question}
    if new_ctx.get("applied_filters"):
        base_params["filters"] = list(new_ctx["applied_filters"])
    if new_ctx.get("comparison_period"):
        base_params["comparison_period"] = new_ctx["comparison_period"]
    if new_ctx.get("baseline_period"):
        base_params["baseline_period"] = new_ctx["baseline_period"]
    if new_ctx.get("compare_yoy"):
        base_params["compare_yoy"] = True
    if new_ctx.get("selected_metrics"):
        base_params["target_kpi"] = new_ctx["selected_metrics"][0]
        base_params["target_metric"] = new_ctx["selected_metrics"][0]

    # Direct column match hints
    for col in profile.get("numeric_columns", []):
        if col.lower().replace("_", " ") in q_low or col.lower() in q_low:
            if "spend" in col.lower():
                base_params.setdefault("spend_column", col)
                base_params.setdefault("predictor_column", col)
            else:
                base_params.setdefault("target_column", col)

    # 1. Contextual follow-up: "Break that down by market/channel" or "Which of those markets should we prioritize?"
    if group_by_dim or any(tok in q_low for tok in ("which of those markets", "prioritize", "which markets should we")):
        dim = group_by_dim or "geography"
        if dim in ("market", "dma", "region", "state", "geography") and "geographic_opportunity" in eligible_ids:
            return (
                [{"method_id": "geographic_opportunity", "params": base_params, "purpose": "Prioritize markets with inherited filters and efficiency indexing."}],
                new_ctx,
                "Applied inherited context to Geographic Opportunity prioritization.",
            )
        if "descriptive_group_ranking" in eligible_ids:
            p = {**base_params, "dimension_column": dim}
            return (
                [{"method_id": "descriptive_group_ranking", "params": p, "purpose": f"Break down filtered performance by {dim}."}],
                new_ctx,
                f"Applied inherited filters to break down performance by {dim}.",
            )

    # 2. Contextual follow-up: pure filter refinement ("Exclude paid search", "Only display", "Now compare it against last year")
    is_pure_filter_or_yoy = (
        (bool(extracted_filters) or is_yoy_followup)
        and len(q_low.split()) <= 10
        and bool(ctx.get("previous_method_ids"))
    )
    if is_pure_filter_or_yoy:
        prev_m = ctx["previous_method_ids"][0]
        if is_yoy_followup and prev_m not in ("period_comparison", "kpi_driver_decomposition") and "period_comparison" in eligible_ids:
            prev_m = "period_comparison"
        if prev_m in eligible_ids:
            return (
                [{"method_id": prev_m, "params": base_params, "purpose": f"Re-ran '{prev_m}' with updated conversational context."}],
                new_ctx,
                f"Updated conversational memory and re-executed '{prev_m}'.",
            )

    # 3. Multi-step compound diagnostic (P1 #14): e.g. "Why did revenue decline in November despite an increase in media investment, and which channels should we investigate first?"
    is_compound_diag = (
        any(tok in q_low for tok in ("why", "decline", "drop", "fell", "diagnose"))
        and (
            any(tok in q_low for tok in ("despite", "investigate first", "which channel", "and which", "mix", "higher spend", "increase in"))
            or len(q_low.split()) >= 14
        )
    )
    if is_compound_diag and "kpi_driver_decomposition" in eligible_ids:
        steps: list[dict[str, Any]] = []
        if "period_comparison" in eligible_ids:
            steps.append({"method_id": "period_comparison", "params": {**base_params, "target_metric": base_params.get("target_kpi", "revenue")}, "purpose": "Verify observed period-over-period shift in target KPI, revenue, and spend."})
        steps.append({"method_id": "kpi_driver_decomposition", "params": base_params, "purpose": "Decompose exact mathematical component drivers and dimension mix shifts."})
        if "descriptive_group_ranking" in eligible_ids:
            steps.append({"method_id": "descriptive_group_ranking", "params": base_params, "purpose": "Rank channels/segments to identify where to investigate first."})
        if "anomaly_detection" in eligible_ids:
            steps.append({"method_id": "anomaly_detection", "params": base_params, "purpose": "Scan for anomalous periods or structural breaks."})
        return steps, new_ctx, f"Planned {len(steps)}-step diagnostic investigation (period comparison, KPI decomposition, channel triage, anomaly scan)."

    # 4. Single-focus high-priority intents
    if any(tok in q_low for tok in ("why", "decline", "drop", "fell", "diagnose", "driver")) and "kpi_driver_decomposition" in eligible_ids:
        return [{"method_id": "kpi_driver_decomposition", "params": base_params, "purpose": "Reconcile exact mathematical and mix-shift KPI drivers."}], new_ctx, "Selected Automated KPI Driver Decomposition."

    if any(tok in q_low for tok in ("fatigue", "wearout", "creative")) and "creative_fatigue_analysis" in eligible_ids:
        return [{"method_id": "creative_fatigue_analysis", "params": base_params, "purpose": "Measure creative CTR decay over flight tenure."}], new_ctx, "Selected Creative Fatigue Detection."

    if any(tok in q_low for tok in ("reach curve", "reach saturation", "clean room reach", "marginal cost per reach")) and "clean_room_reach_curve" in eligible_ids:
        return [{"method_id": "clean_room_reach_curve", "params": base_params, "purpose": "Calibrate empirical reach saturation curve and marginal cost per 1K reach."}], new_ctx, "Selected Clean-Room Reach Saturation Curve."

    if any(tok in q_low for tok in ("diminishing", "saturation", "response curve", "hill")) and "response_curve_fitting" in eligible_ids:
        return [{"method_id": "response_curve_fitting", "params": base_params, "purpose": "Estimate Hill/log/power saturation response curve."}], new_ctx, "Selected Saturation & Response Curve Estimation."

    if any(tok in q_low for tok in ("bayesian mmm", "mcmc", "credible interval", "pymc")) and "bayesian_mmm" in eligible_ids:
        return [{"method_id": "bayesian_mmm", "params": base_params, "purpose": "Run multi-chain Bayesian MCMC MMM with 90% credible intervals and R-hat diagnostics."}], new_ctx, "Selected Bayesian MCMC Marketing Mix Modeling."

    if any(tok in q_low for tok in ("shap", "shapley", "xgboost", "lightgbm", "boosted")) and "shap_feature_attribution" in eligible_ids:
        return [{"method_id": "shap_feature_attribution", "params": base_params, "purpose": "Train gradient-boosted ensembles and compute signed SHAP attributions."}], new_ctx, "Selected Boosted Trees & SHAP Explainability."

    if any(tok in q_low for tok in ("double ml", "dml", "causal forest", "heterogeneous treatment", "cate")) and "causal_dml_hte" in eligible_ids:
        return [{"method_id": "causal_dml_hte", "params": base_params, "purpose": "Estimate cross-fitted Double ML ATE and heterogeneous CATE uplift."}], new_ctx, "Selected Double ML & Causal Forest HTE."

    if any(tok in q_low for tok in ("kaplan", "survival", "bg/nbd", "bgnbd", "p(alive)", "probabilistic clv")) and "survival_bgnbd_clv" in eligible_ids:
        return [{"method_id": "survival_bgnbd_clv", "params": base_params, "purpose": "Fit Kaplan-Meier survival curve and BG/NBD probabilistic P(Alive) CLV."}], new_ctx, "Selected Kaplan-Meier Survival & BG/NBD CLV."

    if any(tok in q_low for tok in ("power analysis", "power plan", "sample size", "mde", "minimum detectable", "how long should we run")) and "experiment_power_planner" in eligible_ids:
        return [{"method_id": "experiment_power_planner", "params": base_params, "purpose": "Calibrate empirical A/B and Geo-Lift sample size, MDE, and test duration."}], new_ctx, "Selected Experiment Power & MDE Design Planner."

    if any(tok in q_low for tok in ("mmm", "marketing mix", "adstock")):
        if "mmm_adstock_saturation" in eligible_ids:
            return [{"method_id": "mmm_adstock_saturation", "params": base_params, "purpose": "Estimate Adstock + Hill MMM channel contributions and marginal ROAS."}], new_ctx, "Selected Adstock + Hill Marketing Mix Modeling."
        if "response_curve_fitting" in eligible_ids:
            return [{"method_id": "response_curve_fitting", "params": base_params, "purpose": "Estimate channel response curve."}], new_ctx, "Selected Response Curve Estimation."

    if any(tok in q_low for tok in ("seasonality", "seasonal")) and "seasonal_decomposition" in eligible_ids:
        return [{"method_id": "seasonal_decomposition", "params": base_params, "purpose": "Quantify seasonal vs trend variance."}], new_ctx, "Selected Seasonal Decomposition."

    if any(tok in q_low for tok in ("forecast", "predict", "next quarter", "next month", "likely to happen")) and "time_series_forecast" in eligible_ids:
        return [{"method_id": "time_series_forecast", "params": base_params, "purpose": "Generate chronological holdout-validated forecast vs baselines."}], new_ctx, "Selected Time-Series Forecasting."

    if any(tok in q_low for tok in ("equation", "formula", "symbolic")) and "equation_discovery" in eligible_ids:
        return [{"method_id": "equation_discovery", "params": base_params, "purpose": "Discover parsimonious mathematical equations with Scenario Lab transfer."}], new_ctx, "Selected Equation Discovery."

    if any(tok in q_low for tok in ("market", "dma", "geo", "underperforming")) and "geographic_opportunity" in eligible_ids:
        return [{"method_id": "geographic_opportunity", "params": base_params, "purpose": "Benchmark geographic efficiency and expansion headroom."}], new_ctx, "Selected Geographic Opportunity Analysis."

    if any(tok in q_low for tok in ("pca", "principal component", "factor loading", "factor analysis")) and "pca_factor_analysis" in eligible_ids:
        return [{"method_id": "pca_factor_analysis", "params": base_params, "purpose": "Extract principal factors, scree variance curve, and feature loadings."}], new_ctx, "Selected PCA Factor & Dimensionality Analysis."

    if any(tok in q_low for tok in ("lookalike", "propensity", "classify", "classification")) and "lookalike_classification" in eligible_ids:
        return [{"method_id": "lookalike_classification", "params": base_params, "purpose": "Train multi-class lookalike/propensity classifier with SyntheticUSA scoring weights."}], new_ctx, "Selected Multi-Class Propensity & Lookalike Classification."

    if any(tok in q_low for tok in ("cluster", "segment", "similar", "purchasing pattern")) and "audience_clustering" in eligible_ids:
        return [{"method_id": "audience_clustering", "params": base_params, "purpose": "Discover behavioral segments with PCA and Silhouette scoring."}], new_ctx, "Selected Clustering & PCA Segmentation."

    if any(tok in q_low for tok in ("clv", "ltv", "churn", "retention")) and "rfm_clv_analysis" in eligible_ids:
        return [{"method_id": "rfm_clv_analysis", "params": base_params, "purpose": "Evaluate observed, modeled, or simulated CLV and retention."}], new_ctx, "Selected Customer Analytics (CLV & Retention)."

    if any(tok in q_low for tok in ("lag", "carryover", "leading")) and "lag_cross_correlation" in eligible_ids:
        return [{"method_id": "lag_cross_correlation", "params": base_params, "purpose": "Evaluate lagged carryover correlation."}], new_ctx, "Selected Lag Cross-Correlation."

    if any(tok in q_low for tok in ("anomaly", "outlier", "spike", "break")) and "anomaly_detection" in eligible_ids:
        return [{"method_id": "anomaly_detection", "params": base_params, "purpose": "Detect statistical anomalies and structural breaks."}], new_ctx, "Selected Anomaly Detection."

    if any(tok in q_low for tok in ("reach", "frequency", "overlap")) and "reach_frequency_analysis" in eligible_ids:
        return [{"method_id": "reach_frequency_analysis", "params": base_params, "purpose": "Audit reach, overlap assumptions, and portfolio frequency."}], new_ctx, "Selected Cross-Media Reach & Frequency Audit."

    if any(tok in q_low for tok in ("geo-lift", "geolift", "synthetic control")) and "geolift_synthetic_control" in eligible_ids:
        return [{"method_id": "geolift_synthetic_control", "params": base_params, "purpose": "Evaluate geo-lift synthetic control."}], new_ctx, "Selected Geo-Lift Synthetic Control."

    if any(tok in q_low for tok in ("a/b", "ab test", "experiment", "srm")) and "ab_test_evaluation" in eligible_ids:
        return [{"method_id": "ab_test_evaluation", "params": base_params, "purpose": "Evaluate A/B experiment lift and SRM."}], new_ctx, "Selected A/B Test Evaluation."

    if any(tok in q_low for tok in ("compare", "period", "last year", "yoy", "mom")) and "period_comparison" in eligible_ids:
        return [{"method_id": "period_comparison", "params": base_params, "purpose": "Compare target KPI across periods."}], new_ctx, "Selected Period Comparison."

    if any(tok in q_low for tok in ("strongest", "relationship", "correlation", "influence", "revenue")):
        if "correlation_matrix" in eligible_ids:
            return [{"method_id": "correlation_matrix", "params": base_params, "purpose": "Rank correlations, mutual information, and VIF multicollinearity."}], new_ctx, "Selected Correlation & VIF Diagnostics."

    if any(tok in q_low for tok in ("regression", "model", "compare model")) and "model_comparison_regression" in eligible_ids:
        return [{"method_id": "model_comparison_regression", "params": base_params, "purpose": "Compare multiple regression models with chronological holdout validation."}], new_ctx, "Selected Multi-Model Regression Comparison."

    # Registry business question matching
    matched_qs = registry.match_business_question(question)
    for mq in matched_qs:
        valid_cands = [c for c in mq.get("candidate_methods", []) if c in eligible_ids]
        if valid_cands:
            return (
                [{"method_id": valid_cands[0], "params": base_params, "purpose": f"Matched Business Question '{mq['title']}'."}],
                new_ctx,
                f"Matched Business Question '{mq['title']}' -> '{valid_cands[0]}'.",
            )

    return [{"method_id": "descriptive_summary", "params": base_params, "purpose": "Compute verified dataset summary and KPIs."}], new_ctx, "Selected Descriptive Summary & Portfolio KPIs."


def _synthesize_multistep_result(
    primary: AnalysisResult,
    step_results: list[tuple[dict[str, Any], AnalysisResult]],
    question: str,
) -> AnalysisResult:
    """Combine multiple deterministic step results into one rich multi-step AnalysisResult preserving all exact numbers."""
    if len(step_results) <= 1:
        return primary

    summary_parts = [f"Multi-step investigation ({len(step_results)} analytical methods executed deterministically):"]
    all_charts = list(primary.charts)
    all_tables = list(primary.tables)
    all_hm = list(primary.headline_metrics)
    all_facts = dict(primary.evidence_facts)
    all_warnings = list(primary.warnings)
    all_assumptions = list(primary.assumptions)
    all_actions = list(primary.recommended_actions)
    step_table_rows: list[dict[str, Any]] = []

    seen_chart_ids = {c.chart_id for c in all_charts}
    seen_table_ids = {t.table_id for t in all_tables}
    seen_hm_ids = {m.metric_id for m in all_hm}

    for idx, (step_spec, res) in enumerate(step_results, start=1):
        summary_parts.append(f"Step {idx} ({res.methodology.method_name}): {res.executive_summary}")
        step_table_rows.append({
            "step": idx,
            "method_id": res.methodology.method_id,
            "method_name": res.methodology.method_name,
            "classification": res.classification.value,
            "rows_used": res.methodology.row_count_used,
            "key_finding": res.executive_summary[:180],
        })
        if res is primary:
            continue
        for c in res.charts:
            cid = c.chart_id if c.chart_id not in seen_chart_ids else f"s{idx}_{c.chart_id}"
            c_copy = c.model_copy(update={"chart_id": cid})
            all_charts.append(c_copy)
            seen_chart_ids.add(cid)
        for t in res.tables[:1]:
            tid = t.table_id if t.table_id not in seen_table_ids else f"s{idx}_{t.table_id}"
            all_tables.append(t.model_copy(update={"table_id": tid}))
            seen_table_ids.add(tid)
        for m in res.headline_metrics[:2]:
            mid = m.metric_id if m.metric_id not in seen_hm_ids else f"s{idx}_{m.metric_id}"
            m_copy = m.model_copy(update={"metric_id": mid})
            all_hm.append(m_copy)
            all_facts[mid] = m_copy
            seen_hm_ids.add(mid)
        all_warnings.extend(w for w in res.warnings if w not in all_warnings)
        all_assumptions.extend(res.assumptions)
        all_actions.extend(res.recommended_actions[:1])

    all_tables.insert(
        0,
        TableData(
            table_id="multistep_synthesis_plan",
            title="Multi-Step Analytical Execution Sequence",
            columns=["step", "method_id", "method_name", "classification", "rows_used", "key_finding"],
            rows=step_table_rows,
            total_rows=len(step_table_rows),
        ),
    )

    combined = primary.model_copy(deep=True)
    combined.analysis_id = db.new_id("anl")
    combined.title = f"Multi-Step Investigation — {primary.methodology.dataset_name}"
    combined.question = question
    combined.executive_summary = " ".join(summary_parts)
    combined.headline_metrics = all_hm[:8]
    combined.charts = all_charts[:6]
    combined.tables = all_tables[:6]
    combined.evidence_facts = all_facts
    combined.warnings = all_warnings
    combined.assumptions = all_assumptions
    combined.recommended_actions = all_actions[:5]
    combined.methodology.transformations.append(
        "Multi-step sequence: " + " -> ".join(r.methodology.method_id for _, r in step_results)
    )
    combined.applied_context["executed_steps"] = [
        {"method_id": r.methodology.method_id, "analysis_id": r.analysis_id, "params": s.get("params", {})}
        for s, r in step_results
    ]
    return persist_analysis_result(combined)


def _run_what_if_scenario_turn(
    dataset_id: str,
    question: str,
    pct_shift: float,
    target_txt: str | None,
    ctx: dict[str, Any],
) -> AnalysisResult:
    """Execute a live Scenario Lab evaluation when user asks 'What happens if we increase investment by 15%?'."""
    ds = get_dataset_detail(dataset_id)
    prev_model = None
    if ctx.get("previous_analysis_id"):
        with db.connect() as conn:
            row = conn.execute("SELECT result_json FROM analyses WHERE id = ?", (ctx["previous_analysis_id"],)).fetchone()
            if row:
                prev_model = json.loads(row["result_json"]).get("transferable_model")

    tpl = default_scenario_template(dataset_id=dataset_id, model_payload=prev_model)
    channels = tpl["channels"]
    matched_any = False
    for ch in channels:
        nm = ch["name"].lower()
        if target_txt and any(tok in nm for tok in target_txt.split() if len(tok) >= 3 and tok not in ("investment", "budget", "spend", "media")):
            ch["proposed_spend"] = round(float(ch["current_spend"]) * (1.0 + pct_shift / 100.0), 2)
            matched_any = True
    if not matched_any:
        for ch in channels:
            ch["proposed_spend"] = round(float(ch["current_spend"]) * (1.0 + pct_shift / 100.0), 2)

    tpl["mode"] = "simulate"
    tpl["total_budget"] = round(sum(float(ch["proposed_spend"]) for ch in channels), 2)
    scen = evaluate_and_optimize_scenario(tpl)
    ssum = scen["summary"]
    cur_out = ssum["current_total_outcome"]
    prop_out = ssum["proposed_total_outcome"]
    delta_out = ssum["outcome_delta"]
    delta_pct = ssum["outcome_delta_pct"]
    target_metric = tpl.get("target_kpi", "revenue")

    rows = [
        {
            "channel": ch["name"],
            "current_spend": ch["current_spend"],
            "proposed_spend": ch["proposed_spend"],
            "change_pct": ch["spend_delta_pct"],
            "marginal_return": ch["marginal_return"],
        }
        for ch in scen["channels"]
    ]
    hm = [
        VerifiedMetric(metric_id="scen_current_budget", label="Current Budget", value=ssum["current_total_spend"], formatted=f"${ssum['current_total_spend']:,.0f}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="scen_proposed_budget", label="Proposed Budget", value=ssum["proposed_total_spend"], formatted=f"${ssum['proposed_total_spend']:,.0f}", classification=EvidentiaryClass.SIMULATED),
        VerifiedMetric(metric_id="scen_projected_outcome", label=f"Projected {target_metric}", value=prop_out, formatted=f"{prop_out:,.0f}", delta=delta_out, delta_pct=delta_pct, classification=EvidentiaryClass.SIMULATED),
    ]
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"What-If Scenario ({pct_shift:+.1f}% Shift) — {ds['name']}",
        question=question,
        category=QuestionCategory.PRESCRIPTIVE,
        classification=EvidentiaryClass.SIMULATED,
        executive_summary=(
            f"Simulated a {pct_shift:+.1f}% investment adjustment ({scen['foundation']} foundation). "
            f"Total budget moved from ${ssum['current_total_spend']:,.0f} to ${ssum['proposed_total_spend']:,.0f}, "
            f"projecting {target_metric} to move from {cur_out:,.0f} to {prop_out:,.0f} ({delta_pct:+.1f}%, {delta_out:+,.0f})."
        ),
        headline_metrics=hm,
        charts=scen["charts"],
        tables=[TableData(table_id="what_if_table", title="What-If Channel Breakdown", columns=list(rows[0].keys()), rows=rows, total_rows=len(rows))],
        evidence_facts={m.metric_id: m for m in hm},
        assumptions=scen.get("assumptions", []),
        warnings=scen.get("warnings", []),
        business_implications=[f"Scenario evaluated on '{scen['foundation']}' foundation with explicit operating-range checks."],
        recommended_actions=[{"action": "Open Scenario Lab to refine constraints, lock channels, or run Goal Seek.", "priority": "High"}],
        follow_up_questions=["Optimize budget allocation under the same total spend", "Run Monte Carlo risk simulation in Scenario Lab"],
        applied_context={
            "interpreted_question": question,
            "scenario_foundation": scen["foundation"],
            "pct_shift": pct_shift,
            "filters_applied": ctx.get("applied_filters", []),
            "filter_summary": f"Scenario Lab ({scen['foundation']})",
        },
        methodology=MethodologyLayer(
            method_id="scenario_what_if",
            method_name="Scenario Lab What-If Simulation",
            category="Prescriptive",
            library="scipy.optimize + numpy",
            function_ref="backend.analytics.optimization.evaluate_and_optimize_scenario",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=ds["row_count"],
            parameters={"pct_shift": pct_shift, "target_txt": target_txt, "foundation": scen["foundation"]},
            limitations=["Simulated outcomes depend on disclosed response-curve assumptions and operating range bounds."],
            code_reference="backend/analytics/optimization.py::evaluate_and_optimize_scenario",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "pct_shift": pct_shift}),
        ),
    )
    return persist_analysis_result(res)


def ask_isaac(
    project_id: str,
    dataset_id: str,
    question: str,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Execute a contextual, privacy-filtered, numerically verified natural-language analytics turn."""
    ds = get_dataset_detail(dataset_id)
    assert_project_access(ds["project_id"], project_id, f"dataset '{dataset_id}'")

    permissions.check_permission(
        agency_level=AgencyLevel.L1,
        capability="ask_isaac",
        project_id=project_id,
        dataset_id=dataset_id,
        enforce=True,
    )

    profile = ds["profile"]
    mappings = get_dataset_mappings_dict(dataset_id)
    eligibility = registry.evaluate_method_eligibility(profile, mappings)
    eligible_ids = {m["method_id"] for m in eligibility["available"]}

    now = utc_now_iso()
    with db.connect() as conn:
        proj = conn.execute("SELECT business_context_json FROM projects WHERE id = ?", (project_id,)).fetchone()
        business_context = json.loads(proj["business_context_json"]) if proj else {}

        if not conversation_id:
            conversation_id = db.new_id("conv")
            init_ctx = {**DEFAULT_SESSION_CONTEXT, "active_dataset_id": dataset_id}
            conn.execute(
                "INSERT INTO conversations (id, project_id, dataset_id, title, session_context_json, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (conversation_id, project_id, dataset_id, question[:72], json.dumps(init_ctx), now, now),
            )
            history: list[dict[str, Any]] = []
            ctx = init_ctx
        else:
            verify_conversation_project(conversation_id, project_id)
            rows = conn.execute(
                "SELECT role, content, analysis_id FROM conversation_messages WHERE conversation_id = ? ORDER BY created_at ASC LIMIT 12",
                (conversation_id,),
            ).fetchall()
            history = [dict(r) for r in rows]
            ctx = _load_session_context(conversation_id)
            ctx["active_dataset_id"] = dataset_id
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))

        conn.execute(
            "INSERT INTO conversation_messages (id, conversation_id, role, content, analysis_id, metadata_json, created_at) VALUES (?, ?, 'user', ?, NULL, '{}', ?)",
            (db.new_id("msg"), conversation_id, question, now),
        )

    steps_trace: list[str] = [
        f"Inspected '{ds['name']}' metadata ({profile['row_count']:,} rows, {len(eligible_ids)} eligible methodologies).",
    ]

    # Special follow-up: "Turn this investigation into a blueprint"
    if any(tok in question.lower() for tok in ("turn this into a blueprint", "turn this investigation into a blueprint", "save this as a blueprint", "save as blueprint")):
        from backend.blueprints.service import save_conversation_as_blueprint

        bp = save_conversation_as_blueprint(
            conversation_id=conversation_id,
            name=f"Saved Investigation — {ds['name']}",
            description=f"Multi-step workflow saved from conversation {conversation_id}",
            project_id=project_id,
        )
        prev_id = ctx.get("previous_analysis_id")
        if prev_id:
            with db.connect() as conn:
                row = conn.execute("SELECT result_json FROM analyses WHERE id = ?", (prev_id,)).fetchone()
                analysis_res = AnalysisResult(**json.loads(row["result_json"])) if row else execute_registered_method(dataset_id, "descriptive_summary", {"question": question}, project_id=project_id)
        else:
            analysis_res = execute_registered_method(dataset_id, "descriptive_summary", {"question": question}, project_id=project_id)
        assistant_text = f"Saved this investigation as reusable Blueprint '{bp['name']}' (ID: {bp['id']}) with {len(bp['spec'].get('steps', [1]))} step(s). You can edit parameters, remap fields, or rerun it on updated datasets in the Blueprints workspace."
        steps_trace.append(f"Created reusable Blueprint '{bp['id']}' from conversational workflow.")
        return _finalize_turn(conversation_id, assistant_text, analysis_res, ["Run this blueprint on another dataset", "Open Blueprints workspace"], steps_trace, "deterministic_fallback", ctx, {}, {"passed": True, "checked_numbers": 0, "rejected_claims": []})

    # Special case: "what else should I know" -> Discovery Engine
    if any(tok in question.lower() for tok in ("what else should i know", "run discovery", "discover hidden")):
        disc = run_discovery_engine(dataset_id=dataset_id, autonomous=False)
        top_items = disc["discoveries"][:4]
        if top_items:
            bullets = "\n".join(f"- **{d['title']}** ({d['classification']}): {d['summary']}" for d in top_items)
            assistant_text = f"I scanned '{ds['name']}' across {len(disc['categories_scanned'])} discovery categories and found {disc['discovery_count']} ranked findings:\n\n{bullets}"
            follow_ups = [d["follow_up_question"] for d in top_items if d.get("follow_up_question")][:3]
            top_method = top_items[0].get("recommended_method_id")
            analysis_res = (
                execute_registered_method(dataset_id, top_method, top_items[0].get("recommended_params"), project_id=project_id)
                if top_method and top_method in eligible_ids
                else execute_registered_method(dataset_id, "descriptive_summary", {"question": question}, project_id=project_id)
            )
            steps_trace.append(f"Discovery Engine surfaced {disc['discovery_count']} ranked findings and ran '{analysis_res.methodology.method_name}'.")
            ctx["previous_method_ids"] = [analysis_res.methodology.method_id]
            ctx["previous_analysis_id"] = analysis_res.analysis_id
            _save_session_context(conversation_id, ctx)
            return _finalize_turn(conversation_id, assistant_text, analysis_res, follow_ups, steps_trace, "deterministic_fallback", ctx, {}, verify_narrative_numbers(assistant_text, analysis_res))

    # Special case: Natural-Language Multi-Dataset Joining ("Join X and Y by week and DMA" / "Unify my datasets")
    if re.search(r"\b(join|unify|merge|combine)\b", question.lower()) and any(
        tok in question.lower() for tok in ("dataset", "datasets", "table", "tables", "file", "files", " and ", " with ", "by week", "by dma", "by date", "by market")
    ):
        with db.connect() as conn:
            proj_ds_rows = conn.execute("SELECT id, name FROM datasets WHERE project_id = ? ORDER BY created_at DESC", (project_id,)).fetchall()
        proj_datasets = [dict(r) for r in proj_ds_rows]
        if len(proj_datasets) >= 2:
            q_low = question.lower()
            matched_ids: list[str] = [dataset_id]
            scored_cands: list[tuple[float, str]] = []
            for cand in proj_datasets:
                if cand["id"] == dataset_id:
                    continue
                cname_low = cand["name"].lower().strip()
                if cname_low and cname_low in q_low:
                    scored_cands.append((10.0, cand["id"]))
                    continue
                name_tokens = [t for t in re.split(r"[^a-z0-9]+", cname_low) if len(t) >= 2 and t not in ("data", "dataset", "rows", "sample", "reference", "the", "and")]
                if not name_tokens:
                    continue
                hits = sum(1 for tok in name_tokens if re.search(rf"\b{re.escape(tok)}\b", q_low))
                ratio = hits / len(name_tokens)
                if hits >= 2 or ratio >= 0.65:
                    scored_cands.append((ratio + hits * 0.25, cand["id"]))
            scored_cands.sort(key=lambda x: x[0], reverse=True)
            for _, cid in scored_cands[:4]:
                if cid not in matched_ids:
                    matched_ids.append(cid)
            # If user said "join all datasets" or mentioned only 1 name, include the next most recent project dataset
            if len(matched_ids) < 2:
                matched_ids.append(next(c["id"] for c in proj_datasets if c["id"] != dataset_id))
            matched_ids = matched_ids[:6]

            from backend.ingestion.engineer import execute_engineer_pipeline, suggest_join_plan

            plan = suggest_join_plan(matched_ids, base_dataset_id=dataset_id, goal_hint=question, active_project_id=project_id)
            if "by week" in q_low or "weekly" in q_low:
                plan["target_date_grain"] = "week"
            elif "by month" in q_low or "monthly" in q_low:
                plan["target_date_grain"] = "month"

            eng_res = execute_engineer_pipeline(
                plan,
                materialize=True,
                output_name=f"Unified ({len(matched_ids)} datasets)",
                save_recipe=True,
                active_project_id=project_id,
            )
            mat_ds = eng_res["materialized_dataset"]
            step_rows = [
                {
                    "step": s["step_index"],
                    "joined_dataset": s["right_dataset_name"],
                    "keys": f"{s['left_keys']} = {s['right_keys']}",
                    "grain": s["date_rollup_grain"] or "native",
                    "cardinality": s["cardinality"],
                    "match_rate_pct": s["match_rate_pct"],
                    "result_rows": s["result_rows"],
                }
                for s in eng_res["step_audits"]
            ]
            hm = [
                VerifiedMetric(metric_id="eng_sources", label="Datasets Unified", value=len(matched_ids), formatted=str(len(matched_ids)), classification=EvidentiaryClass.OBSERVED),
                VerifiedMetric(metric_id="eng_rows", label="Unified Rows", value=eng_res["final_rows"], formatted=f"{eng_res['final_rows']:,}", classification=EvidentiaryClass.OBSERVED),
                VerifiedMetric(metric_id="eng_cols", label="Unified Columns", value=eng_res["final_columns"], formatted=str(eng_res["final_columns"]), classification=EvidentiaryClass.OBSERVED),
                VerifiedMetric(metric_id="eng_inflation", label="Inflation Risk", value=0 if not eng_res["has_inflation_risk"] else 1, formatted="Safe (0% inflation)" if not eng_res["has_inflation_risk"] else "Warning", classification=EvidentiaryClass.OBSERVED),
            ]
            summary = (
                f"Unified {len(matched_ids)} datasets into '{mat_ds['name']}' ({eng_res['final_rows']:,} rows × {eng_res['final_columns']} columns; "
                f"grain: {eng_res['target_date_grain'] or 'native'}). "
                f"Average match rate across {len(step_rows)} step(s): {sum(s['match_rate_pct'] for s in step_rows)/max(len(step_rows),1):.1f}%. "
                f"Saved reusable join recipe '{eng_res['saved_recipe']['id']}'."
            )
            eng_analysis = persist_analysis_result(
                AnalysisResult(
                    analysis_id=db.new_id("anl"),
                    project_id=project_id,
                    dataset_id=mat_ds["id"],
                    title=f"Engineer Unification — {mat_ds['name']}",
                    question=question,
                    category=QuestionCategory.DESCRIPTIVE,
                    classification=EvidentiaryClass.OBSERVED,
                    executive_summary=summary,
                    headline_metrics=hm,
                    charts=[],
                    tables=[TableData(table_id="engineer_audit", title="Multi-Step Join Audit", columns=list(step_rows[0].keys()), rows=step_rows, total_rows=len(step_rows))],
                    evidence_facts={m.metric_id: m for m in hm},
                    warnings=eng_res["warnings"],
                    business_implications=["Unified disparate data sources with automated pre-aggregation and key normalization to prevent double-counting."],
                    recommended_actions=[{"action": f"Switch active dataset to '{mat_ds['name']}' and run Explore or KPI diagnostics.", "priority": "High"}],
                    follow_up_questions=["Summarize the unified dataset", "Which variables have the strongest relationship with revenue?"],
                    applied_context={"interpreted_question": question, "unified_dataset_id": mat_ds["id"], "source_dataset_ids": matched_ids, "filter_summary": f"Unified {len(matched_ids)} datasets"},
                    reasoning_mode=plan["reasoning_mode"],
                    methodology=MethodologyLayer(
                        method_id="engineer_unification",
                        method_name="Engineer Multi-Dataset Unification Pipeline",
                        category="Descriptive",
                        library="pandas + duckdb + parquet",
                        function_ref="backend.ingestion.engineer.execute_engineer_pipeline",
                        dataset_id=mat_ds["id"],
                        dataset_name=mat_ds["name"],
                        row_count_used=eng_res["final_rows"],
                        parameters={"source_dataset_ids": matched_ids, "target_date_grain": eng_res["target_date_grain"]},
                        limitations=["Check unmatched rows when joining disparate channels with non-overlapping flight dates."],
                        code_reference="backend/ingestion/engineer.py::execute_engineer_pipeline",
                        provenance_hash=compute_provenance_hash({"sources": matched_ids, "rows": eng_res["final_rows"]}),
                    ),
                )
            )
            ctx["active_dataset_id"] = mat_ds["id"]
            ctx["previous_analysis_id"] = eng_analysis.analysis_id
            _save_session_context(conversation_id, ctx)
            steps_trace.append(f"Engineer unified {len(matched_ids)} datasets into '{mat_ds['id']}' ({eng_res['final_rows']:,} rows).")
            return _finalize_turn(conversation_id, summary, eng_analysis, eng_analysis.follow_up_questions, steps_trace, plan["reasoning_mode"], ctx, {}, verify_narrative_numbers(summary, eng_analysis))

    # Special case: What-If investment shift ("What happens if we increase investment by 15%?" / "Reduce television by 20%")
    pct_shift, shift_target = _extract_pct_shift(question)
    if pct_shift is not None and any(tok in question.lower() for tok in ("what happens", "if we", "increase", "reduce", "cut", "shift", "simulate")):
        analysis_res = _run_what_if_scenario_turn(dataset_id, question, pct_shift, shift_target, ctx)
        ctx["previous_method_ids"] = ["scenario_what_if"]
        ctx["previous_analysis_id"] = analysis_res.analysis_id
        ctx["scenario_assumptions"] = {"last_pct_shift": pct_shift, "target": shift_target}
        _save_session_context(conversation_id, ctx)
        steps_trace.append(f"Evaluated Scenario Lab what-if simulation ({pct_shift:+.1f}% investment adjustment).")
        return _finalize_turn(conversation_id, analysis_res.executive_summary, analysis_res, analysis_res.follow_up_questions[:3], steps_trace, "deterministic_fallback", ctx, {}, verify_narrative_numbers(analysis_res.executive_summary, analysis_res))

    # Extract explicit analytical filters from question against actual dataset values (P0 #2)
    df_sample = parquet_store.read_dataframe(ds["parquet_path"])
    from backend.semantic.metrics_engine import resolve_concept_columns as _res_concepts
    _cmap = _res_concepts(df_sample, mappings)
    _sample_vals: dict[str, list[str]] = {}
    for _concept in ("channel", "geography", "creative"):
        _col = _cmap.get(_concept)
        if _col and _col in df_sample.columns:
            _sample_vals[_concept] = [str(v) for v in df_sample[_col].dropna().unique().tolist()[:200]]
    extracted_filter_spec = extract_filters_from_question(question, _sample_vals)
    extracted_filters_list: list[dict[str, Any]] = [
        {"column": f.column, "op": f.operator, "value": f.value} for f in extracted_filter_spec.custom_filters
    ]
    if extracted_filter_spec.channels and _cmap.get("channel"):
        extracted_filters_list.append({"column": _cmap["channel"], "op": "in", "value": extracted_filter_spec.channels})
    if extracted_filter_spec.exclude_channels and _cmap.get("channel"):
        for _ex in extracted_filter_spec.exclude_channels:
            extracted_filters_list.append({"column": _cmap["channel"], "op": "neq", "value": _ex})
    if extracted_filter_spec.markets and _cmap.get("geography"):
        extracted_filters_list.append({"column": _cmap["geography"], "op": "in", "value": extracted_filter_spec.markets})
    if extracted_filter_spec.exclude_markets and _cmap.get("geography"):
        for _ex in extracted_filter_spec.exclude_markets:
            extracted_filters_list.append({"column": _cmap["geography"], "op": "neq", "value": _ex})
    if extracted_filter_spec.creatives and _cmap.get("creative"):
        extracted_filters_list.append({"column": _cmap["creative"], "op": "in", "value": extracted_filter_spec.creatives})

    # Plan steps deterministically first (serving as fallback & guardrail)
    planned_steps, updated_ctx, rationale = _build_deterministic_steps(
        question, profile, mappings, eligible_ids, ctx, extracted_filters_list
    )

    # Attempt Gemini / configured LLM structured multi-step planning (privacy-sanitized!)
    llm_plan, plan_manifest, plan_mode = llm_client.generate_json_with_manifest(
        PLANNER_SYSTEM_PROMPT,
        {
            "question": question,
            "business_context": business_context,
            "session_context": {
                "selected_metrics": updated_ctx.get("selected_metrics"),
                "applied_filters": updated_ctx.get("applied_filters"),
                "comparison_period": updated_ctx.get("comparison_period"),
                "baseline_period": updated_ctx.get("baseline_period"),
                "compare_yoy": updated_ctx.get("compare_yoy"),
                "group_by": updated_ctx.get("group_by"),
                "previous_method_ids": updated_ctx.get("previous_method_ids"),
            },
            "dataset_schema": {
                "name": ds["name"],
                "row_count": profile["row_count"],
                "numeric_columns": profile["numeric_columns"],
                "categorical_columns": profile["categorical_columns"],
                "date_column": profile["date_column"],
                "mappings": mappings,
            },
            "eligible_methods": [{"method_id": m["method_id"], "name": m["name"], "category": m["category"]} for m in eligibility["available"]],
            "recent_history": [{"role": h["role"], "content": h["content"][:280]} for h in history[-6:]],
        },
    )

    reasoning_mode = plan_mode
    transmission_manifests: list[dict[str, Any]] = [plan_manifest]

    if llm_plan and isinstance(llm_plan, dict):
        # Accept LLM-proposed filters/periods if valid
        if isinstance(llm_plan.get("filters"), list) and llm_plan["filters"]:
            valid_llm_filters = [
                f for f in llm_plan["filters"]
                if isinstance(f, dict) and f.get("column") in df_sample.columns
            ]
            if valid_llm_filters:
                updated_ctx["applied_filters"] = _merge_filters(updated_ctx.get("applied_filters", []), valid_llm_filters)
        if llm_plan.get("comparison_period"):
            updated_ctx["comparison_period"] = str(llm_plan["comparison_period"])
        if llm_plan.get("baseline_period"):
            updated_ctx["baseline_period"] = str(llm_plan["baseline_period"])
        if llm_plan.get("compare_yoy") is True:
            updated_ctx["compare_yoy"] = True
        if llm_plan.get("group_by"):
            updated_ctx["group_by"] = str(llm_plan["group_by"])

        llm_steps = llm_plan.get("steps")
        if isinstance(llm_steps, list) and llm_steps:
            valid_steps = []
            for st in llm_steps[:4]:
                if isinstance(st, dict) and st.get("method_id") in eligible_ids:
                    sp = dict(st.get("params") or {})
                    sp.setdefault("question", question)
                    if updated_ctx.get("applied_filters") and "filters" not in sp:
                        sp["filters"] = list(updated_ctx["applied_filters"])
                    if updated_ctx.get("comparison_period") and "comparison_period" not in sp:
                        sp["comparison_period"] = updated_ctx["comparison_period"]
                    if updated_ctx.get("compare_yoy") and "compare_yoy" not in sp:
                        sp["compare_yoy"] = True
                    valid_steps.append({"method_id": st["method_id"], "params": sp, "purpose": st.get("purpose", "Planned by LLM")})
            if valid_steps:
                planned_steps = valid_steps
                rationale = llm_plan.get("rationale") or rationale
        elif llm_plan.get("method_id") in eligible_ids:
            sp = dict(llm_plan.get("params") or {})
            sp.setdefault("question", question)
            if updated_ctx.get("applied_filters"):
                sp.setdefault("filters", list(updated_ctx["applied_filters"]))
            planned_steps = [{"method_id": llm_plan["method_id"], "params": sp, "purpose": llm_plan.get("rationale", "Planned by LLM")}]
            rationale = llm_plan.get("rationale") or rationale

    steps_trace.append(f"[{reasoning_mode}] {rationale}")

    # Execute all planned deterministic steps!
    executed_results: list[tuple[dict[str, Any], AnalysisResult]] = []
    for st in planned_steps:
        try:
            res = execute_registered_method(dataset_id, st["method_id"], st["params"], project_id=project_id)
            executed_results.append((st, res))
            steps_trace.append(
                f"Executed '{res.methodology.method_name}' ({res.methodology.library}) on {res.methodology.row_count_used:,} rows — {res.classification.value}."
            )
        except HTTPException as exc:
            steps_trace.append(f"Skipped step '{st['method_id']}': {exc.detail}")

    if not executed_results:
        fallback = execute_registered_method(dataset_id, "descriptive_summary", {"question": question, "filters": updated_ctx.get("applied_filters", [])}, project_id=project_id)
        executed_results.append(({"method_id": "descriptive_summary", "params": {}}, fallback))

    # Pick primary result (prefer diagnostic/kpi_driver_decomposition if present in multi-step)
    primary_res = next(
        (r for _, r in executed_results if r.methodology.method_id == "kpi_driver_decomposition"),
        executed_results[0][1],
    )
    analysis_res = _synthesize_multistep_result(primary_res, executed_results, question)

    # Synthesize grounded narrative + P0 #8 deterministic post-LLM numerical verification
    assistant_text = analysis_res.executive_summary
    follow_ups = analysis_res.follow_up_questions[:3]
    num_verification = verify_narrative_numbers(assistant_text, analysis_res)

    narr_payload = {
        "question": question,
        "business_context": business_context,
        "session_context": {
            "applied_filters": updated_ctx.get("applied_filters"),
            "comparison_period": updated_ctx.get("comparison_period"),
            "selected_metrics": updated_ctx.get("selected_metrics"),
            "previous_findings_summary": updated_ctx.get("previous_findings_summary"),
        },
        "recent_history": [{"role": h["role"], "content": h["content"][:280]} for h in history[-6:]],
        "applied_context": analysis_res.applied_context,
        "verified_summary": analysis_res.executive_summary,
        "verified_headline_metrics": [m.model_dump() for m in analysis_res.headline_metrics],
        "verified_evidence_facts": {k: v.model_dump() for k, v in analysis_res.evidence_facts.items()},
        "business_implications": analysis_res.business_implications,
        "warnings": analysis_res.warnings,
        "classification": analysis_res.classification.value,
    }
    llm_narr, narr_manifest, narr_mode = llm_client.generate_json_with_manifest(NARRATOR_SYSTEM_PROMPT, narr_payload)
    transmission_manifests.append(narr_manifest)

    if llm_narr and isinstance(llm_narr.get("answer"), str) and llm_narr["answer"].strip():
        candidate_ans = llm_narr["answer"].strip()
        check = verify_narrative_numbers(candidate_ans, analysis_res)
        if check["passed"]:
            assistant_text = candidate_ans
            num_verification = check
            reasoning_mode = narr_mode
            if isinstance(llm_narr.get("follow_ups"), list) and llm_narr["follow_ups"]:
                follow_ups = [str(x) for x in llm_narr["follow_ups"][:3]]
        else:
            # P0 #8: Retry once with explicit rejection feedback; otherwise fall back to deterministic verified summary
            retry_payload = {
                **narr_payload,
                "correction_required": "Your previous draft contained unverified numeric claims. Rewrite strictly using ONLY verified_headline_metrics and verified_evidence_facts.",
                "rejected_claims": check["rejected_claims"],
            }
            llm_retry, retry_manifest, retry_mode = llm_client.generate_json_with_manifest(NARRATOR_SYSTEM_PROMPT, retry_payload)
            transmission_manifests.append(retry_manifest)
            retry_ok = False
            if llm_retry and isinstance(llm_retry.get("answer"), str) and llm_retry["answer"].strip():
                retry_check = verify_narrative_numbers(llm_retry["answer"].strip(), analysis_res)
                if retry_check["passed"]:
                    assistant_text = llm_retry["answer"].strip()
                    num_verification = {**retry_check, "regenerated_after_rejection": True}
                    reasoning_mode = retry_mode
                    retry_ok = True
            if not retry_ok:
                assistant_text = analysis_res.executive_summary
                num_verification = {
                    **check,
                    "fallback_triggered": True,
                    "fallback_reason": "Rejected LLM narrative due to unverified numeric claims; reverted to deterministic verified summary.",
                }
                steps_trace.append("Numerical verifier rejected unverified LLM claim and reverted to deterministic computed summary.")

    # Persist reasoning mode, manifest & verification onto AnalysisResult
    analysis_res.reasoning_mode = reasoning_mode
    analysis_res.llm_transmission_manifest = {
        "calls": transmission_manifests,
        "any_external_transmission": any(m.get("transmitted_externally") for m in transmission_manifests),
        "total_redactions": sum(int(m.get("redaction_count", 0)) for m in transmission_manifests),
    }
    analysis_res.numerical_verification = num_verification
    persist_analysis_result(analysis_res)

    # Update persistent conversational memory (P1 #15)
    updated_ctx["previous_method_ids"] = [r.methodology.method_id for _, r in executed_results]
    updated_ctx["previous_analysis_id"] = analysis_res.analysis_id
    updated_ctx["previous_findings_summary"] = assistant_text[:300]
    updated_ctx["investigation_steps"] = (updated_ctx.get("investigation_steps") or []) + [
        {"method_id": s["method_id"], "params": s["params"], "purpose": s.get("purpose", "")}
        for s, _ in executed_results
    ]
    updated_ctx["investigation_steps"] = updated_ctx["investigation_steps"][-12:]
    _save_session_context(conversation_id, updated_ctx)

    return _finalize_turn(
        conversation_id=conversation_id,
        assistant_text=assistant_text,
        analysis_res=analysis_res,
        follow_ups=follow_ups,
        steps_trace=steps_trace,
        reasoning_mode=reasoning_mode,
        session_context=updated_ctx,
        transmission_manifest=analysis_res.llm_transmission_manifest,
        numerical_verification=num_verification,
    )


def _finalize_turn(
    conversation_id: str,
    assistant_text: str,
    analysis_res: AnalysisResult,
    follow_ups: list[str],
    steps_trace: list[str],
    reasoning_mode: str,
    session_context: dict[str, Any],
    transmission_manifest: dict[str, Any],
    numerical_verification: dict[str, Any],
) -> dict[str, Any]:
    now = utc_now_iso()
    llm_used = reasoning_mode != "deterministic_fallback"
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO conversation_messages (id, conversation_id, role, content, analysis_id, metadata_json, created_at)
            VALUES (?, ?, 'assistant', ?, ?, ?, ?)
            """,
            (
                db.new_id("msg"),
                conversation_id,
                assistant_text,
                analysis_res.analysis_id,
                json.dumps({
                    "steps": steps_trace,
                    "follow_ups": follow_ups,
                    "llm_used": llm_used,
                    "reasoning_mode": reasoning_mode,
                    "numerical_verification": numerical_verification,
                }),
                now,
            ),
        )
    return {
        "conversation_id": conversation_id,
        "answer": assistant_text,
        "steps": steps_trace,
        "follow_ups": follow_ups,
        "llm_enhanced": llm_used,
        "reasoning_mode": reasoning_mode,
        "session_context": session_context,
        "applied_context": analysis_res.applied_context,
        "llm_transmission_manifest": transmission_manifest,
        "numerical_verification": numerical_verification,
        "analysis": analysis_res.model_dump(),
    }


def list_conversations(project_id: str) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM conversations WHERE project_id = ? ORDER BY updated_at DESC",
            (project_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["session_context"] = json.loads(d.pop("session_context_json", "{}") or "{}")
        out.append(d)
    return out


def get_conversation_messages(conversation_id: str, active_project_id: str | None = None) -> list[dict[str, Any]]:
    verify_conversation_project(conversation_id, active_project_id)
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM conversation_messages WHERE conversation_id = ? ORDER BY created_at ASC",
            (conversation_id,),
        ).fetchall()
        analysis_ids = [r["analysis_id"] for r in rows if r["analysis_id"]]
        analysis_map: dict[str, dict[str, Any]] = {}
        if analysis_ids:
            placeholders = ",".join("?" for _ in analysis_ids)
            a_rows = conn.execute(
                f"SELECT id, result_json FROM analyses WHERE id IN ({placeholders})",
                tuple(analysis_ids),
            ).fetchall()
            for ar in a_rows:
                try:
                    analysis_map[ar["id"]] = json.loads(ar["result_json"])
                except Exception:
                    pass
    out = []
    for r in rows:
        d = dict(r)
        meta = json.loads(d.pop("metadata_json") or "{}")
        d["metadata"] = meta
        d["steps"] = meta.get("steps")
        d["follow_ups"] = meta.get("follow_ups")
        d["reasoning_mode"] = meta.get("reasoning_mode")
        if d.get("analysis_id") and d["analysis_id"] in analysis_map:
            d["analysis"] = analysis_map[d["analysis_id"]]
        out.append(d)
    return out
