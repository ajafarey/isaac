"""Mode 2 — Ask Isaac conversational analytics orchestrator.
Separates intelligence (intent -> registry selection -> grounded explanation) from deterministic computation."""
from __future__ import annotations

import json
import re
from typing import Any

from backend.analytics.dispatcher import execute_registered_method
from backend.analytics.explore_and_discovery import run_discovery_engine
from backend.core.models import AgencyLevel, AnalysisResult, utc_now_iso
from backend.core.permissions import permissions
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict
from backend.orchestration.llm_provider import llm_client
from backend.registry_engine import registry
from backend.storage.database import db


PLANNER_SYSTEM_PROMPT = """You are Isaac, an expert marketing science and analytics orchestrator.
Given a user's business question, dataset schema metadata (never raw rows), business context, conversation history,
and the list of eligible registered analytical methodologies, select the single best registered method_id and JSON parameters.
NEVER compute numbers yourself. Return JSON:
{"method_id": "<registered_method_id>", "params": {...}, "rationale": "<1-sentence why this method fits>"}"""

NARRATOR_SYSTEM_PROMPT = """You are Isaac's analytical communicator.
Given the user's question, business context, and VERIFIED computed results (metrics, diagnostics, tables),
write a concise, executive-ready answer using ONLY the verified numbers provided—never invent or alter any number.
Return JSON:
{"answer": "<2-4 clear sentences grounded strictly in the verified facts>", "follow_ups": ["<q1>", "<q2>", "<q3>"]}"""


def _extract_month_hint(question: str) -> str | None:
    q = question.lower()
    m_iso = re.search(r"(20\d{2}-\d{2})", q)
    if m_iso:
        return m_iso.group(1)
    for m_name in ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"):
        if m_name in q or m_name[:3] + " " in q:
            return m_name
    return None


def _extract_kpi_hint(question: str) -> str | None:
    q = question.lower()
    for kpi in ("roas", "cpa", "cpc", "cpm", "ctr", "cvr", "aov", "cac", "mer", "revenue", "sales", "conversions"):
        if re.search(rf"\b{kpi}\b", q):
            return "revenue" if kpi == "sales" else kpi
    return None


def _deterministic_plan(
    question: str,
    profile: dict[str, Any],
    mappings: dict[str, str],
    eligible_ids: set[str],
    history: list[dict[str, Any]],
) -> tuple[str, dict[str, Any], str]:
    """Deterministic registry-driven method selector (always works offline and acts as guardrail for LLM plans)."""
    q_low = question.lower()
    params: dict[str, Any] = {"question": question}

    # Check if user references a specific channel or month
    month_hint = _extract_month_hint(q_low)
    kpi_hint = _extract_kpi_hint(q_low)
    if month_hint:
        params["comparison_period"] = month_hint
    if kpi_hint:
        params["target_kpi"] = kpi_hint

    # Direct column match hints
    for col in profile.get("numeric_columns", []):
        if col.lower().replace("_", " ") in q_low or col.lower() in q_low:
            if "spend" in col.lower():
                params.setdefault("spend_column", col)
                params.setdefault("predictor_column", col)
            else:
                params.setdefault("target_column", col)

    # Channel filter detection
    for ch in ("paid social", "television", "search", "ctv", "display"):
        if ch in q_low:
            params["channel_filter"] = ch.title() if ch != "ctv" else "CTV"
            wide_match = next((c for c in profile.get("numeric_columns", []) if ch.replace(" ", "_") in c.lower()), None)
            if wide_match:
                params["spend_column"] = wide_match
                params["predictor_column"] = wide_match

    # Explicit high-priority intents
    if any(tok in q_low for tok in ("why", "decline", "drop", "fell", "diagnose", "driver")) and "kpi_driver_decomposition" in eligible_ids:
        return "kpi_driver_decomposition", params, "Selected Automated KPI Driver Decomposition to reconcile exact mathematical & mix-shift contributors."

    if any(tok in q_low for tok in ("fatigue", "wearout", "creative")) and "creative_fatigue_analysis" in eligible_ids:
        return "creative_fatigue_analysis", params, "Selected Creative Fatigue Detection to measure asset CTR decay over flight tenure."

    if any(tok in q_low for tok in ("diminishing", "saturation", "response curve", "hill")) and "response_curve_fitting" in eligible_ids:
        return "response_curve_fitting", params, "Selected Saturation & Response Curve Estimation to test diminishing returns."

    if any(tok in q_low for tok in ("mmm", "marketing mix", "adstock", "reduce television", "shift", "reallocate")):
        if "mmm_adstock_saturation" in eligible_ids:
            return "mmm_adstock_saturation", params, "Selected Adstock + Hill Marketing Mix Modeling to quantify channel contributions and marginal returns."
        if "response_curve_fitting" in eligible_ids:
            return "response_curve_fitting", params, "Selected Response Curve Estimation for channel efficiency analysis."

    if any(tok in q_low for tok in ("seasonality", "seasonal")) and "seasonal_decomposition" in eligible_ids:
        return "seasonal_decomposition", params, "Selected Time-Series Seasonal Decomposition to quantify seasonal vs trend variance."

    if any(tok in q_low for tok in ("forecast", "predict", "next quarter", "next month", "likely to happen")) and "time_series_forecast" in eligible_ids:
        return "time_series_forecast", params, "Selected Time-Series Forecasting (ETS/ARIMA) with chronological holdout validation."

    if any(tok in q_low for tok in ("equation", "formula", "symbolic")) and "equation_discovery" in eligible_ids:
        return "equation_discovery", params, "Selected Equation Discovery to search parsimonious mathematical expressions."

    if any(tok in q_low for tok in ("market", "dma", "geo", "underperforming")) and "geographic_opportunity" in eligible_ids:
        return "geographic_opportunity", params, "Selected Geographic Opportunity Analysis to benchmark market efficiency and headroom."

    if any(tok in q_low for tok in ("cluster", "segment", "similar", "purchasing pattern")) and "audience_clustering" in eligible_ids:
        return "audience_clustering", params, "Selected Clustering & PCA Segmentation to discover similar behavioral peer groups."

    if any(tok in q_low for tok in ("clv", "ltv", "churn", "retention")) and "rfm_clv_analysis" in eligible_ids:
        return "rfm_clv_analysis", params, "Selected Customer Analytics (CLV, Retention & Churn)."

    if any(tok in q_low for tok in ("lag", "carryover", "leading")) and "lag_cross_correlation" in eligible_ids:
        return "lag_cross_correlation", params, "Selected Lag Cross-Correlation to evaluate delayed carryover effects."

    if any(tok in q_low for tok in ("anomaly", "outlier", "spike", "break")) and "anomaly_detection" in eligible_ids:
        return "anomaly_detection", params, "Selected Anomaly & Structural Break Detection."

    if any(tok in q_low for tok in ("reach", "frequency", "overlap")) and "reach_frequency_analysis" in eligible_ids:
        return "reach_frequency_analysis", params, "Selected Cross-Media Reach & Frequency Audit."

    if any(tok in q_low for tok in ("geo-lift", "geolift", "synthetic control")) and "geolift_synthetic_control" in eligible_ids:
        return "geolift_synthetic_control", params, "Selected Geo-Lift Synthetic Control evaluation."

    if any(tok in q_low for tok in ("a/b", "ab test", "experiment", "srm")) and "ab_test_evaluation" in eligible_ids:
        return "ab_test_evaluation", params, "Selected A/B Experimentation & SRM evaluation."

    if any(tok in q_low for tok in ("strongest", "relationship", "correlation", "influence", "revenue")):
        if "correlation_matrix" in eligible_ids:
            return "correlation_matrix", params, "Selected Correlation, Mutual Information & VIF diagnostics."

    if any(tok in q_low for tok in ("regression", "model", "compare model")) and "model_comparison_regression" in eligible_ids:
        return "model_comparison_regression", params, "Selected Multi-Model Regression Comparison."

    # Match against business_questions registry
    matched_qs = registry.match_business_question(question)
    for mq in matched_qs:
        for cand in mq.get("candidate_methods", []):
            if cand in eligible_ids:
                return cand, params, f"Matched Business Question '{mq['title']}' -> '{cand}'."

    # Contextual follow-up fallback: check last method if user says "break it down" or "now check..."
    if history and any(tok in q_low for tok in ("more", "break", "detail", "what else", "other")):
        if "descriptive_group_ranking" in eligible_ids:
            return "descriptive_group_ranking", params, "Breaking down performance across primary business dimension."

    return "descriptive_summary", params, "Selected Descriptive Summary & Portfolio KPIs."


def ask_isaac(
    project_id: str,
    dataset_id: str,
    question: str,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Execute a contextual natural-language analytics turn."""
    permissions.check_permission(
        agency_level=AgencyLevel.L1,
        capability="ask_isaac",
        project_id=project_id,
        dataset_id=dataset_id,
        enforce=True,
    )

    ds = get_dataset_detail(dataset_id)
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
            conn.execute(
                "INSERT INTO conversations (id, project_id, dataset_id, title, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (conversation_id, project_id, dataset_id, question[:72], now, now),
            )
            history: list[dict[str, Any]] = []
        else:
            rows = conn.execute(
                "SELECT role, content, analysis_id FROM conversation_messages WHERE conversation_id = ? ORDER BY created_at ASC LIMIT 12",
                (conversation_id,),
            ).fetchall()
            history = [dict(r) for r in rows]
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))

        # Store user message
        conn.execute(
            "INSERT INTO conversation_messages (id, conversation_id, role, content, analysis_id, metadata_json, created_at) VALUES (?, ?, 'user', ?, NULL, '{}', ?)",
            (db.new_id("msg"), conversation_id, question, now),
        )

    steps_trace: list[str] = [
        f"Inspected '{ds['name']}' metadata ({profile['row_count']:,} rows, {len(eligible_ids)} eligible methodologies).",
    ]

    # Special case: "what else should I know" -> invoke Discovery Engine + attach top discovery
    if any(tok in question.lower() for tok in ("what else should i know", "run discovery", "discover hidden")):
        disc = run_discovery_engine(dataset_id=dataset_id, autonomous=False)
        top_items = disc["discoveries"][:4]
        if top_items:
            bullets = "\n".join(f"- **{d['title']}** ({d['classification']}): {d['summary']}" for d in top_items)
            assistant_text = f"I scanned '{ds['name']}' across {len(disc['categories_scanned'])} discovery categories and found {disc['discovery_count']} ranked findings:\n\n{bullets}"
            follow_ups = [d["follow_up_question"] for d in top_items if d.get("follow_up_question")][:3]
            # Also execute top recommended method if available so Right Pane has full 5-layer charts!
            top_method = top_items[0].get("recommended_method_id")
            analysis_res = (
                execute_registered_method(dataset_id, top_method, top_items[0].get("recommended_params"))
                if top_method and top_method in eligible_ids
                else execute_registered_method(dataset_id, "descriptive_summary", {"question": question})
            )
            steps_trace.append(f"Discovery Engine surfaced {disc['discovery_count']} ranked findings and ran '{analysis_res.methodology.method_name}'.")
            return _finalize_turn(conversation_id, assistant_text, analysis_res, follow_ups, steps_trace, llm_used=False)

    # Plan method: attempt provider-agnostic LLM planner (strictly metadata-only!), fall back/validate deterministically
    method_id, params, rationale = _deterministic_plan(question, profile, mappings, eligible_ids, history)
    llm_plan = llm_client.generate_json(
        PLANNER_SYSTEM_PROMPT,
        {
            "question": question,
            "business_context": business_context,
            "dataset_schema": {
                "name": ds["name"],
                "row_count": profile["row_count"],
                "numeric_columns": profile["numeric_columns"],
                "categorical_columns": profile["categorical_columns"],
                "date_column": profile["date_column"],
                "mappings": mappings,
            },
            "eligible_methods": [{"method_id": m["method_id"], "name": m["name"], "category": m["category"]} for m in eligibility["available"]],
            "recent_history": [{"role": h["role"], "content": h["content"][:200]} for h in history[-4:]],
        },
    )
    llm_used = False
    if llm_plan and llm_plan.get("method_id") in eligible_ids:
        method_id = llm_plan["method_id"]
        if isinstance(llm_plan.get("params"), dict):
            params.update(llm_plan["params"])
        rationale = llm_plan.get("rationale") or rationale
        llm_used = True

    steps_trace.append(rationale)
    analysis_res: AnalysisResult = execute_registered_method(dataset_id, method_id, params)
    steps_trace.append(
        f"Executed registered method '{analysis_res.methodology.method_name}' ({analysis_res.methodology.library}) — "
        f"classification: {analysis_res.classification.value}."
    )

    # Synthesize grounded response strictly from verified computed results
    assistant_text = analysis_res.executive_summary
    follow_ups = analysis_res.follow_up_questions[:3]

    llm_narr = llm_client.generate_json(
        NARRATOR_SYSTEM_PROMPT,
        {
            "question": question,
            "business_context": business_context,
            "verified_summary": analysis_res.executive_summary,
            "verified_headline_metrics": [m.model_dump() for m in analysis_res.headline_metrics],
            "business_implications": analysis_res.business_implications,
            "warnings": analysis_res.warnings,
            "classification": analysis_res.classification.value,
        },
    )
    if llm_narr and isinstance(llm_narr.get("answer"), str) and llm_narr["answer"].strip():
        assistant_text = llm_narr["answer"].strip()
        if isinstance(llm_narr.get("follow_ups"), list) and llm_narr["follow_ups"]:
            follow_ups = [str(x) for x in llm_narr["follow_ups"][:3]]
        llm_used = True

    return _finalize_turn(conversation_id, assistant_text, analysis_res, follow_ups, steps_trace, llm_used=llm_used)


def _finalize_turn(
    conversation_id: str,
    assistant_text: str,
    analysis_res: AnalysisResult,
    follow_ups: list[str],
    steps_trace: list[str],
    llm_used: bool,
) -> dict[str, Any]:
    now = utc_now_iso()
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
                json.dumps({"steps": steps_trace, "follow_ups": follow_ups, "llm_used": llm_used}),
                now,
            ),
        )
    return {
        "conversation_id": conversation_id,
        "answer": assistant_text,
        "steps": steps_trace,
        "follow_ups": follow_ups,
        "llm_enhanced": llm_used,
        "analysis": analysis_res.model_dump(),
    }


def list_conversations(project_id: str) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM conversations WHERE project_id = ? ORDER BY updated_at DESC",
            (project_id,),
        ).fetchall()
        return [dict(r) for r in rows]


def get_conversation_messages(conversation_id: str) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM conversation_messages WHERE conversation_id = ? ORDER BY created_at ASC",
            (conversation_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["metadata"] = json.loads(d.pop("metadata_json"))
        out.append(d)
    return out
