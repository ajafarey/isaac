"""Centralized Assumption Management Framework (P0 #4).
Ensures every analytical or behavioral assumption is explicitly structured, user-editable,
and automatically governs evidentiary classification (outputs relying on unsupported behavioral
assumptions are classified as EvidentiaryClass.SIMULATED)."""
from __future__ import annotations

from typing import Any
from pydantic import BaseModel

from backend.core.models import EvidentiaryClass


class Assumption(BaseModel):
    name: str
    value: Any
    source: str  # "user_provided" | "empirical_data" | "domain_default_assumption" | "model_parameter"
    rationale: str
    editable: bool = True
    analysis_affected: str
    classification: EvidentiaryClass = EvidentiaryClass.SIMULATED
    is_unsupported_behavioral: bool = False


def make_assumption(
    name: str,
    value: Any,
    source: str,
    rationale: str,
    analysis_affected: str,
    editable: bool = True,
    is_unsupported_behavioral: bool = False,
) -> Assumption:
    cls = EvidentiaryClass.SIMULATED if is_unsupported_behavioral else (
        EvidentiaryClass.OBSERVED if source == "empirical_data" else EvidentiaryClass.ESTIMATED
    )
    return Assumption(
        name=name,
        value=value,
        source=source,
        rationale=rationale,
        editable=editable,
        analysis_affected=analysis_affected,
        classification=cls,
        is_unsupported_behavioral=is_unsupported_behavioral,
    )


def enforce_classification_for_assumptions(
    base_classification: EvidentiaryClass,
    assumptions: list[Assumption],
) -> EvidentiaryClass:
    """Downgrade output classification to SIMULATED whenever any unsupported behavioral assumption is used."""
    if any(a.is_unsupported_behavioral for a in assumptions):
        return EvidentiaryClass.SIMULATED
    return base_classification
