"""Deterministic Post-Generation Numerical Verifier (P0 #8).
Inspects every LLM-generated narrative against the verified AnalysisResult numerical registry,
distinguishing percentage changes (%) from percentage-point changes (pp) and rejecting unsupported numbers."""
from __future__ import annotations

import math
import re
from typing import Any

from backend.core.models import AnalysisResult


# Captures currency ($1.2M, $45,200), percentages (14.5%, -3.2%), percentage points (2.4pp / 2.4 percentage points),
# ratios (3.25x), and standalone decimals/integers (excluding years like 2023-2026 or trivial counts like 1, 2, 3)
NUMBER_CLAIM_RE = re.compile(
    r"(?P<sign>[+\-]?)\s*(?P<curr>\$)?\s*(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<suffix>%|pp|percentage\s+points?|x|M|K|B)?\b",
    flags=re.IGNORECASE,
)


def _extract_verified_numbers(result: AnalysisResult) -> tuple[set[float], set[float], set[float]]:
    """Build three normalized numeric registries from computed AnalysisResult:
    - raw_values: exact & magnitude-scaled numbers (absolute & signed)
    - pct_values: values that legitimately represent percentages (%)
    - pp_values: values that legitimately represent percentage points (pp)
    """
    raw_values: set[float] = set()
    pct_values: set[float] = set()
    pp_values: set[float] = set()

    def _register(val: Any, is_pct: bool = False, is_pp: bool = False) -> None:
        if val is None or isinstance(val, bool):
            return
        try:
            f = float(val)
        except Exception:
            return
        if not math.isfinite(f):
            return
        raw_values.add(f)
        raw_values.add(abs(f))
        if is_pct:
            pct_values.add(f)
            pct_values.add(abs(f))
            # Allow decimal-to-percent representation (e.g. 0.145 -> 14.5%)
            if abs(f) <= 2.0:
                pct_values.add(f * 100.0)
                pct_values.add(abs(f * 100.0))
        if is_pp:
            pp_values.add(f)
            pp_values.add(abs(f))

    # 1. Headline metrics & evidence_facts
    for m in list(result.headline_metrics) + list(result.evidence_facts.values()):
        is_pct_unit = "%" in (m.unit or "") or "%" in (m.formatted or "")
        _register(m.value, is_pct=is_pct_unit)
        _register(m.delta, is_pct=False, is_pp=is_pct_unit)
        _register(m.delta_pct, is_pct=True)
        _register(m.ci_lower, is_pct=is_pct_unit)
        _register(m.ci_upper, is_pct=is_pct_unit)
        # Also parse formatted string numbers (e.g. "$1.25M" -> 1.25e6 and 1.25)
        for match in NUMBER_CLAIM_RE.finditer(m.formatted or ""):
            _register(_parse_claim_value(match), is_pct=bool(match.group("suffix") == "%"))

    # 2. Tables
    for tbl in result.tables:
        _register(tbl.total_rows)
        for row in tbl.rows:
            for col, v in row.items():
                cl = col.lower()
                is_pct_col = "pct" in cl or "rate" in cl or "share" in cl or "mape" in cl
                is_pp_col = "_pp" in cl or "percentage_point" in cl
                _register(v, is_pct=is_pct_col, is_pp=is_pp_col)

    # 3. Methodology row count, diagnostics, and applied context
    _register(result.methodology.row_count_used)
    for k, v in (result.methodology.diagnostics or {}).items():
        _register(v, is_pct=("pct" in k.lower() or "mape" in k.lower()))
    for k, v in (result.applied_context or {}).items():
        if isinstance(v, (int, float)):
            _register(v)

    # 4. Also register numbers already present in the deterministic executive_summary
    for match in NUMBER_CLAIM_RE.finditer(result.executive_summary or ""):
        suf = (match.group("suffix") or "").lower()
        val = _parse_claim_value(match)
        _register(val, is_pct=(suf == "%"), is_pp=("pp" in suf or "percentage point" in suf))

    return raw_values, pct_values, pp_values


def _parse_claim_value(match: re.Match) -> float:
    num = float(match.group("num").replace(",", ""))
    if match.group("sign") == "-":
        num = -num
    suf = (match.group("suffix") or "").strip()
    if suf == "M":
        return num * 1_000_000.0
    if suf == "K":
        return num * 1_000.0
    if suf == "B":
        return num * 1_000_000_000.0
    return num


def _matches_any(val: float, pool: set[float], rel_tol: float = 0.025, abs_tol: float = 0.06) -> bool:
    for ref in pool:
        if math.isclose(val, ref, rel_tol=rel_tol, abs_tol=abs_tol):
            return True
    return False


def verify_narrative_numbers(narrative: str, result: AnalysisResult) -> dict[str, Any]:
    """Deterministically audit every numeric claim in a generated narrative against computed AnalysisResult facts."""
    raw_pool, pct_pool, pp_pool = _extract_verified_numbers(result)
    checked = 0
    unsupported: list[str] = []
    pct_vs_pp_warnings: list[str] = []

    for match in NUMBER_CLAIM_RE.finditer(narrative or ""):
        token = match.group(0).strip()
        raw_num_str = match.group("num").replace(",", "")
        suf = (match.group("suffix") or "").strip().lower()
        curr = bool(match.group("curr"))
        val = _parse_claim_value(match)
        abs_val = abs(val)

        # Skip calendar years (2000-2035) and small structural integers (1..12) when bare without units
        if not curr and not suf:
            if 1995 <= abs_val <= 2035 and "." not in raw_num_str:
                continue
            if abs_val in {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 100} and "." not in raw_num_str:
                continue

        checked += 1

        if suf in ("pp",) or "percentage point" in suf:
            # Must match genuine percentage-point pool ONLY — strictly catches confusing relative % change as pp!
            if not _matches_any(abs_val, pp_pool):
                unsupported.append(f"'{token}' (unverified percentage-point claim)")
                if _matches_any(abs_val, pct_pool | raw_pool):
                    pct_vs_pp_warnings.append(f"'{token}' appears to confuse relative % change or ratio value with percentage points (pp).")
        elif suf == "%":
            if not _matches_any(abs_val, pct_pool | raw_pool) and not _matches_any(abs_val / 100.0, raw_pool):
                unsupported.append(f"'{token}' (not found in verified percentage/computed registry)")
        else:
            # Currency, ratio, or decimal metric
            matched = _matches_any(abs_val, raw_pool)
            # Also check unscaled number if suffix was M/K/B
            if not matched and suf in ("m", "k", "b"):
                matched = _matches_any(abs_val, raw_pool, rel_tol=0.03, abs_tol=5000.0)
            if not matched:
                unsupported.append(f"'{token}' (not found in verified computed outputs)")

    return {
        "verified": len(unsupported) == 0,
        "passed": len(unsupported) == 0,
        "checked_claims": checked,
        "checked_numbers": checked,
        "unsupported_claims": unsupported,
        "rejected_claims": unsupported,
        "pct_vs_pp_warnings": pct_vs_pp_warnings,
    }
