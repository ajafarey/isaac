"""Central registry-driven execution dispatcher mapping registered method_ids to deterministic functions."""
from __future__ import annotations

from typing import Any, Callable

from fastapi import HTTPException

from backend.analytics import advanced_science, descriptive, diagnostic, marketing_science, predictive, regression, segmentation, timeseries
from backend.core.models import AgencyLevel, AnalysisResult
from backend.core.numerical_verifier import verify_narrative_numbers
from backend.core.permissions import permissions
from backend.ingestion.service import get_dataset_detail
from backend.registry_engine import registry


METHOD_HANDLERS: dict[str, Callable[[str, dict[str, Any] | None], AnalysisResult]] = {
    "descriptive_summary": descriptive.run_descriptive_summary,
    "period_comparison": descriptive.run_period_comparison,
    "descriptive_group_ranking": descriptive.run_group_ranking,
    "kpi_driver_decomposition": diagnostic.run_kpi_driver_decomposition,
    "correlation_matrix": diagnostic.run_correlation_analysis,
    "lag_cross_correlation": diagnostic.run_lag_analysis,
    "anomaly_detection": diagnostic.run_anomaly_detection,
    "creative_fatigue_analysis": diagnostic.run_creative_fatigue,
    "geographic_opportunity": diagnostic.run_geographic_opportunity,
    "model_comparison_regression": regression.run_regression_comparison,
    "response_curve_fitting": regression.run_response_curve_analysis,
    "equation_discovery": regression.run_equation_discovery,
    "seasonal_decomposition": timeseries.run_seasonal_decomposition,
    "time_series_forecast": timeseries.run_time_series_forecast,
    "ml_regression_forecast": predictive.run_ml_modeling,
    "lookalike_classification": predictive.run_lookalike_classification,
    "audience_clustering": segmentation.run_clustering,
    "pca_factor_analysis": segmentation.run_pca_factor_analysis,
    "rfm_clv_analysis": segmentation.run_clv_retention,
    "mmm_adstock_saturation": marketing_science.run_mmm,
    "bayesian_mmm": advanced_science.run_bayesian_mmm,
    "geolift_synthetic_control": marketing_science.run_geolift_synthetic_control,
    "ab_test_evaluation": marketing_science.run_ab_test,
    "did_causal_evaluation": marketing_science.run_did_or_propensity,
    "causal_dml_hte": advanced_science.run_causal_dml_hte,
    "shap_feature_attribution": advanced_science.run_shap_attribution,
    "survival_bgnbd_clv": advanced_science.run_survival_bgnbd_clv,
    "experiment_power_planner": advanced_science.run_experiment_power_planner,
    "reach_frequency_analysis": marketing_science.run_reach_frequency,
    "clean_room_reach_curve": advanced_science.run_clean_room_reach_curve,
}

# Experimental & strict-granularity methods require explicit design inputs and must not silently substitute unrelated methods
STRICT_PRECONDITION_METHODS = {
    "geolift_synthetic_control",
    "ab_test_evaluation",
    "did_causal_evaluation",
    "causal_dml_hte",
    "survival_bgnbd_clv",
}


def execute_registered_method(
    dataset_id: str,
    method_id: str,
    params: dict[str, Any] | None = None,
    project_id: str | None = None,
) -> AnalysisResult:
    """Enforce project isolation & L0 permission, execute deterministic function, attach verification & handle safe fallbacks."""
    ds = get_dataset_detail(dataset_id)
    if project_id and ds["project_id"] != project_id:
        raise HTTPException(
            status_code=403,
            detail=f"Project isolation violation: dataset '{dataset_id}' does not belong to active project '{project_id}'.",
        )

    permissions.check_permission(
        agency_level=AgencyLevel.L0,
        capability=method_id,
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        enforce=True,
    )

    if method_id not in METHOD_HANDLERS:
        raise HTTPException(status_code=400, detail=f"Method '{method_id}' is not registered for direct execution.")

    run_params = dict(params or {})
    try:
        res = METHOD_HANDLERS[method_id](dataset_id, run_params)
    except ValueError as exc:
        if method_id in STRICT_PRECONDITION_METHODS and not run_params.get("allow_fallback", False):
            raise HTTPException(status_code=400, detail=str(exc))
        # Attempt graceful alternative method per §13 when preconditions fail
        spec = registry.methodologies.get(method_id, {})
        alternatives = spec.get("alternatives", [])
        for alt in alternatives:
            if alt in METHOD_HANDLERS and alt not in STRICT_PRECONDITION_METHODS:
                try:
                    fallback_res = METHOD_HANDLERS[alt](dataset_id, run_params)
                    fallback_res.status = "partial"
                    fallback_res.warnings.insert(
                        0,
                        f"Requested method '{spec.get('name', method_id)}' could not run ({exc}). "
                        f"Automatically executed fallback method '{alt}' instead so usable findings remain available.",
                    )
                    fallback_res.degraded_components.append(method_id)
                    res = fallback_res
                    break
                except Exception:
                    continue
        else:
            raise HTTPException(status_code=400, detail=str(exc))

    # Ensure applied_context and numerical verification metadata are present
    if not res.applied_context:
        res.applied_context = {
            "interpreted_question": res.question,
            "rows_included": res.methodology.row_count_used,
            "filters_applied": [],
            "filter_summary": "All dataset rows (unfiltered)",
        }
    if not res.numerical_verification:
        res.numerical_verification = verify_narrative_numbers(res.executive_summary, res)
    return res
