"""Central registry-driven execution dispatcher mapping registered method_ids to deterministic functions."""
from __future__ import annotations

from typing import Any, Callable

from fastapi import HTTPException

from backend.analytics import descriptive, diagnostic, marketing_science, predictive, regression, segmentation, timeseries
from backend.core.models import AgencyLevel, AnalysisResult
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
    "audience_clustering": segmentation.run_clustering,
    "rfm_clv_analysis": segmentation.run_clv_retention,
    "mmm_adstock_saturation": marketing_science.run_mmm,
    "geolift_synthetic_control": marketing_science.run_geolift_synthetic_control,
    "ab_test_evaluation": marketing_science.run_ab_test,
    "did_causal_evaluation": marketing_science.run_did_or_propensity,
    "reach_frequency_analysis": marketing_science.run_reach_frequency,
}


def execute_registered_method(
    dataset_id: str,
    method_id: str,
    params: dict[str, Any] | None = None,
) -> AnalysisResult:
    """Enforce L0 permission, validate method exists in registry, execute deterministic function, and handle graceful fallbacks."""
    ds = get_dataset_detail(dataset_id)
    permissions.check_permission(
        agency_level=AgencyLevel.L0,
        capability=method_id,
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        enforce=True,
    )

    if method_id not in METHOD_HANDLERS:
        raise HTTPException(status_code=400, detail=f"Method '{method_id}' is not registered for direct execution.")

    try:
        return METHOD_HANDLERS[method_id](dataset_id, params or {})
    except ValueError as exc:
        # Attempt graceful alternative method per §13 when preconditions fail
        spec = registry.methodologies.get(method_id, {})
        alternatives = spec.get("alternatives", [])
        for alt in alternatives:
            if alt in METHOD_HANDLERS:
                try:
                    fallback_res = METHOD_HANDLERS[alt](dataset_id, params or {})
                    fallback_res.status = "partial"
                    fallback_res.warnings.insert(
                        0,
                        f"Requested method '{spec.get('name', method_id)}' could not run ({exc}). "
                        f"Automatically executed fallback method '{alt}' instead so usable findings remain available.",
                    )
                    fallback_res.degraded_components.append(method_id)
                    return fallback_res
                except Exception:
                    continue
        raise HTTPException(status_code=400, detail=str(exc))
