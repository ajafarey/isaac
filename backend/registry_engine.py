"""Central loader and query engine for Isaac's four interconnected YAML registries."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

from backend.core.config import settings


class RegistryEngine:
    def __init__(self, registry_dir: Path | None = None) -> None:
        self.registry_dir = registry_dir or settings.registry_dir
        self.semantic: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.business_questions: list[dict[str, Any]] = []
        self.methodologies: dict[str, Any] = {}
        self.reload()

    def reload(self) -> None:
        self.semantic = self._load_yaml(self.registry_dir / "semantic_dictionary" / "concepts.yaml").get("concepts", {})
        self.metrics = self._load_yaml(self.registry_dir / "metrics" / "kpis.yaml").get("metrics", {})
        self.business_questions = self._load_yaml(self.registry_dir / "business_questions" / "questions.yaml").get("questions", [])
        self.methodologies = self._load_yaml(self.registry_dir / "methodologies" / "methods.yaml").get("methodologies", {})

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def match_business_question(self, query: str) -> list[dict[str, Any]]:
        q_lower = query.lower()
        scored: list[tuple[int, dict[str, Any]]] = []
        for item in self.business_questions:
            score = sum(2 for kw in item.get("keywords", []) if kw in q_lower)
            if any(word in item.get("title", "").lower() for word in q_lower.split() if len(word) > 3):
                score += 1
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored]

    def evaluate_method_eligibility(
        self,
        profile: dict[str, Any],
        confirmed_mappings: dict[str, str],
    ) -> dict[str, list[dict[str, Any]]]:
        """Evaluate every registered methodology against dataset profile & semantic mappings."""
        row_count = int(profile.get("row_count", 0))
        numeric_cols = profile.get("numeric_columns", [])
        categorical_cols = profile.get("categorical_columns", [])
        date_col = profile.get("date_column")
        mapped_concepts = set(confirmed_mappings.values())
        spend_like_cols = [
            c for c in numeric_cols
            if "spend" in c.lower() or "cost" in c.lower() or confirmed_mappings.get(c) == "spend"
        ]

        available: list[dict[str, Any]] = []
        needs_more_data: list[dict[str, Any]] = []
        unavailable: list[dict[str, Any]] = []

        for mid, spec in self.methodologies.items():
            reqs = spec.get("data_requirements", {})
            min_rows = int(reqs.get("min_rows", 1))
            min_numeric = int(reqs.get("min_numeric", 0))
            needs_date = bool(reqs.get("requires_date", False))
            needs_dim = bool(reqs.get("requires_dimension", False))

            missing_reasons: list[str] = []
            hard_block = False

            if row_count < min_rows:
                missing_reasons.append(f"Requires at least {min_rows} rows (dataset has {row_count}).")
                hard_block = True
            if len(numeric_cols) < min_numeric:
                missing_reasons.append(f"Requires at least {min_numeric} numeric columns.")
                hard_block = True
            if needs_date and not date_col:
                missing_reasons.append("Requires a recognized date/time column.")
            if needs_dim and len(categorical_cols) == 0:
                missing_reasons.append("Requires at least one categorical dimension column.")

            # Domain-specific field checks
            if mid == "creative_fatigue_analysis" and "creative" not in mapped_concepts:
                missing_reasons.append("Requires a mapped 'creative' asset column.")
            if mid == "geographic_opportunity" and "geography" not in mapped_concepts:
                missing_reasons.append("Requires a mapped 'geography' (DMA/market/region) column.")
            if mid == "geolift_synthetic_control" and "geography" not in mapped_concepts:
                missing_reasons.append("Requires a mapped 'geography' column with >= 5 markets.")
            if mid == "reach_frequency_analysis" and not ({"impressions", "reach"} <= mapped_concepts):
                missing_reasons.append("Requires mapped 'impressions' and 'reach' columns.")
            if mid in ("ab_test_evaluation", "did_causal_evaluation") and "treatment_flag" not in mapped_concepts:
                missing_reasons.append("Requires a mapped 'treatment_flag' (test/control) column.")
            if mid == "mmm_adstock_saturation" and len(spend_like_cols) < 2 and "channel" not in mapped_concepts:
                missing_reasons.append("Requires 2+ channel spend columns or a mapped 'channel' + 'spend' structure.")
            if mid == "kpi_driver_decomposition" and not (
                {"revenue", "spend"} <= mapped_concepts or {"conversions", "spend"} <= mapped_concepts or "revenue" in mapped_concepts
            ):
                missing_reasons.append("Requires mapped KPI fields (e.g., revenue, spend, conversions).")

            entry = {
                "method_id": mid,
                "name": spec["name"],
                "category": spec["category"],
                "library": spec["library"],
                "missing_requirements": missing_reasons,
                "limitations": spec.get("limitations", []),
            }

            if not missing_reasons:
                available.append(entry)
            elif hard_block or len(missing_reasons) >= 2:
                unavailable.append(entry)
            else:
                needs_more_data.append(entry)

        return {
            "available": available,
            "needs_more_data": needs_more_data,
            "unavailable": unavailable,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "semantic_concepts": len(self.semantic),
            "metrics": len(self.metrics),
            "business_questions": len(self.business_questions),
            "methodologies": len(self.methodologies),
        }


registry = RegistryEngine()
