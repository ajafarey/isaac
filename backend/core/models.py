"""Canonical Pydantic models for Isaac, including the unified 5-layer AnalysisResult contract."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvidentiaryClass(str, Enum):
    OBSERVED = "Observed"
    ESTIMATED = "Estimated"
    PREDICTED = "Predicted"
    SIMULATED = "Simulated"
    HYPOTHESIS = "Hypothesis"
    EXPERIMENTALLY_SUPPORTED = "Experimentally supported"
    EXTERNALLY_VALIDATED = "Externally validated"


class QuestionCategory(str, Enum):
    DESCRIPTIVE = "Descriptive"
    DIAGNOSTIC = "Diagnostic"
    PREDICTIVE = "Predictive"
    PRESCRIPTIVE = "Prescriptive"
    EVALUATIVE = "Evaluative"


class AgencyLevel(str, Enum):
    L0 = "L0"  # Execute explicitly requested analyses (default enabled)
    L1 = "L1"  # Provide assistance and suggestions during interaction (default enabled)
    L2 = "L2"  # Independently investigate approved datasets (default disabled)
    L3 = "L3"  # Continuously monitor data and detect changes (default disabled)
    L4 = "L4"  # Independently initiate intervention recommendations (default disabled)
    L5 = "L5"  # Execute authorized external actions (default disabled)


class QualityCheck(BaseModel):
    check_id: str
    label: str
    passed: bool
    severity: str = "info"  # info | warning | error
    observed: Any = None
    threshold: Any = None
    message: str


class VerifiedMetric(BaseModel):
    metric_id: str
    label: str
    value: float | int | str | None
    formatted: str
    unit: str = ""
    classification: EvidentiaryClass = EvidentiaryClass.OBSERVED
    delta: float | None = None
    delta_pct: float | None = None
    source_formula: str | None = None
    ci_lower: float | None = None
    ci_upper: float | None = None


class ChartSpec(BaseModel):
    chart_id: str
    title: str
    subtitle: str = ""
    chart_type: str  # line | bar | scatter | heatmap | waterfall | combo | box | area
    echarts_option: dict[str, Any]


class TableData(BaseModel):
    table_id: str
    title: str
    columns: list[str]
    rows: list[dict[str, Any]]
    total_rows: int | None = None


class MethodologyLayer(BaseModel):
    method_id: str
    method_name: str
    category: str
    library: str
    function_ref: str
    dataset_id: str
    dataset_name: str = ""
    row_count_used: int = 0
    parameters: dict[str, Any] = Field(default_factory=dict)
    transformations: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    quality_checks: list[QualityCheck] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    alternatives: list[str] = Field(default_factory=list)
    code_reference: str = ""
    provenance_hash: str = ""
    executed_at: str = Field(default_factory=utc_now_iso)


class AnalysisResult(BaseModel):
    """Unified 5-layer AnalysisResult contract used across Explore, Ask Isaac, Studio, Scenario Lab, Blueprints, and Reports."""
    analysis_id: str
    project_id: str
    dataset_id: str
    title: str
    question: str = ""
    category: QuestionCategory = QuestionCategory.DESCRIPTIVE
    classification: EvidentiaryClass = EvidentiaryClass.OBSERVED
    status: str = "completed"  # completed | partial | failed

    # Layer 1 — Executive summary
    executive_summary: str
    headline_metrics: list[VerifiedMetric] = Field(default_factory=list)

    # Layer 2 — Supporting evidence
    charts: list[ChartSpec] = Field(default_factory=list)
    tables: list[TableData] = Field(default_factory=list)
    evidence_facts: dict[str, VerifiedMetric] = Field(default_factory=dict)

    # Layer 3 — Business implications
    business_implications: list[str] = Field(default_factory=list)

    # Layer 4 — Recommended actions
    recommended_actions: list[dict[str, Any]] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)

    # Layer 5 — Methodology & quality control
    methodology: MethodologyLayer
    assumptions: list[dict[str, Any]] = Field(default_factory=list)
    applied_context: dict[str, Any] = Field(default_factory=dict)
    reasoning_mode: str = "deterministic_engine"  # gemini_assisted | deterministic_fallback | deterministic_engine
    llm_transmission_manifest: dict[str, Any] | None = None
    numerical_verification: dict[str, Any] | None = None
    warnings: list[str] = Field(default_factory=list)
    degraded_components: list[str] = Field(default_factory=list)

    # Optional structured payload for downstream tools (e.g., Scenario Lab equation transfer)
    transferable_model: dict[str, Any] | None = None
    saved: bool = False
    created_at: str = Field(default_factory=utc_now_iso)


class BusinessContext(BaseModel):
    client_name: str = ""
    industry: str = "Marketing & Commerce"
    brand: str = ""
    product_category: str = ""
    business_objectives: list[str] = Field(default_factory=list)
    primary_kpis: list[str] = Field(default_factory=lambda: ["roas", "revenue"])
    secondary_kpis: list[str] = Field(default_factory=lambda: ["cpa", "cvr", "cpm"])
    financial_constraints: str = ""
    total_budget: float | None = None
    decision_horizon: str = "Quarterly"
    known_events: list[dict[str, str]] = Field(default_factory=list)
    supporting_notes: str = ""
    common_ground_ref: str | None = None


class ProjectCreate(BaseModel):
    name: str
    description: str = ""
    organization_id: str = "default_org"
    client_id: str = "default_client"
    business_context: BusinessContext = Field(default_factory=BusinessContext)


class PermissionGrantCreate(BaseModel):
    organization_id: str = "default_org"
    client_id: str = "default_client"
    project_id: str | None = None
    dataset_id: str | None = None
    user_id: str = "local_user"
    capability: str = "*"
    agency_level: AgencyLevel
    enabled: bool = False
    authorizing_party: str = ""
    scope_description: str = ""
    approval_date: str | None = None
    expiration_date: str | None = None
    execution_frequency: str = "on_demand"


class DiscoveryItem(BaseModel):
    discovery_id: str
    category: str
    title: str
    summary: str
    classification: EvidentiaryClass
    magnitude: float
    stability: float
    business_relevance: float
    evidence_quality: float
    financial_impact_score: float
    actionability: float
    composite_score: float
    metrics: dict[str, Any] = Field(default_factory=dict)
    chart: ChartSpec | None = None
    recommended_method_id: str | None = None
    recommended_params: dict[str, Any] = Field(default_factory=dict)
    follow_up_question: str = ""
