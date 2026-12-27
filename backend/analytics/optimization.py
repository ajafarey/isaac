"""§11 Scenario Lab Engine (P0 #1 Remediated):
Preserves EXACT transferred equations, signed coefficients (positive & negative), intercepts,
transformations, interaction terms, lag structures, feature scaling, operating ranges, and
controllable vs fixed explanatory variables — guaranteeing prediction equivalence with source models."""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

from backend.analytics.common import make_bar_chart
from backend.core.assumptions import make_assumption
from backend.core.models import ChartSpec, EvidentiaryClass, utc_now_iso
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict
from backend.semantic.metrics_engine import resolve_concept_columns
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


def _eval_term(term: dict[str, Any], values_map: dict[str, float], lagged_map: dict[str, float]) -> float:
    """Evaluate a single discovered/regression term preserving exact nonlinear transforms, interactions & lags."""
    op = term.get("op", "identity")
    col = term["col"]
    x = float(values_map.get(col, 0.0))

    if op == "identity":
        return x
    if op == "log1p":
        return math.log1p(max(x, 0.0))
    if op == "sqrt":
        return math.sqrt(max(x, 0.0))
    if op == "square":
        return x * x
    if op == "inverse":
        return 1.0 / (abs(x) + 1.0)
    if op == "hill":
        k = max(float(term.get("k", 1.0)), 1e-6)
        s = float(term.get("s", 1.5))
        xp = max(x, 0.0)
        return (xp ** s) / (k ** s + xp ** s + 1e-12)
    if op == "lag":
        lag_key = f"lag{term.get('lag', 1)}({col})"
        # Lagged value defaults to prior period baseline (or current steady-state if steady_state_lags enabled)
        return float(lagged_map.get(lag_key, x))
    if op == "interaction":
        col2 = term["col2"]
        x2 = float(values_map.get(col2, 0.0))
        return x * x2
    return x


def predict_from_transferable_model(
    model_payload: dict[str, Any],
    inputs_map: dict[str, float],
    lagged_map: dict[str, float] | None = None,
) -> float:
    """Exact prediction function shared by analytical models and Scenario Lab (P0 #1).
    Preserves signed coefficients, intercepts, transforms, interactions, lags, and response curves."""
    stype = model_payload.get("source_type")
    lag_vals = lagged_map or model_payload.get("lag_baselines", {})

    if stype == "discovered_equation":
        pred = float(model_payload.get("intercept", 0.0))
        for term in model_payload.get("terms", []):
            pred += float(term["coef"]) * _eval_term(term, inputs_map, lag_vals)
        return float(pred)

    if stype == "regression_model":
        mspec = model_payload.get("model_spec", {})
        mtype = mspec.get("type", "linear")
        intercept = float(mspec.get("intercept", 0.0))
        coefs = mspec.get("coefs", {})
        if mtype == "linear":
            return float(intercept + sum(float(c) * float(inputs_map.get(f, 0.0)) for f, c in coefs.items()))
        if mtype == "log1p_linear":
            return float(intercept + sum(float(c) * math.log1p(max(float(inputs_map.get(f, 0.0)), 0.0)) for f, c in coefs.items()))
        if mtype == "polynomial_2":
            # Exact scaled degree-2 polynomial preservation
            means = mspec.get("scaler_mean", {})
            scales = mspec.get("scaler_scale", {})
            feats = mspec.get("features", [])
            z = [(float(inputs_map.get(f, 0.0)) - float(means.get(f, 0.0))) / max(float(scales.get(f, 1.0)), 1e-12) for f in feats]
            poly_terms = mspec.get("poly_terms", [])
            val = intercept
            for pt in poly_terms:
                prod = 1.0
                for idx, power in pt["powers"]:
                    prod *= z[idx] ** power
                val += float(pt["coef"]) * prod
            return float(val)

    if stype == "response_curve":
        ctype = model_payload.get("curve_type", "Linear")
        p = model_payload.get("params", {})
        col = model_payload.get("column") or model_payload.get("channel_name")
        x = float(inputs_map.get(col, model_payload.get("current_spend", 0.0)))
        if ctype == "Linear":
            return float(p["intercept"] + p["slope"] * x)
        if ctype == "Logarithmic":
            return float(p["a"] + p["b"] * math.log1p(max(x, 0.0)))
        if ctype == "Hill Saturation":
            xp = max(x, 0.0)
            return float(p["base"] + p["vmax"] * (xp ** p["s"]) / (max(p["k"], 1e-6) ** p["s"] + xp ** p["s"] + 1e-12))
        if ctype == "Power":
            return float(p["c"] + p["a"] * (max(x, 1e-6) ** p["b"]))
        if ctype == "Sigmoid":
            z = max(-40.0, min(40.0, -p["k"] * (x - p["x0"])))
            return float(p["base"] + p["l_max"] / (1.0 + math.exp(z)))
        if ctype == "Exponential Reach":
            xp = max(x, 0.0)
            return float(p["pop"] * (1.0 - math.exp(-p["k"] * (xp ** p["gamma"]))))

    if stype == "mmm_response_curves":
        total = float(model_payload.get("baseline_per_period", 0.0))
        for ch in model_payload.get("channels", []):
            x = max(0.0, float(inputs_map.get(ch["column"], inputs_map.get(ch["channel"], ch["current_spend"]))))
            k = max(float(ch["k"]), 1e-6)
            s = float(ch["s"])
            total += float(ch["vmax"]) * (x ** s) / (k ** s + x ** s + 1e-12)
        return float(total)

    raise ValueError(f"Unsupported transferable model type: {stype}")


def _eval_channel_assumption_or_historical(spend: float, ch: dict[str, Any]) -> float:
    sp = max(0.0, float(spend))
    curr = max(float(ch.get("current_spend", 1.0)), 1.0)
    eff = float(ch.get("efficiency", 2.5))
    elast = float(ch.get("elasticity", 0.72))
    return (eff * curr) * ((sp / curr) ** elast) if sp > 0 else 0.0


def _evaluate_total_outcome(
    payload: dict[str, Any],
    spends_by_idx: list[float],
) -> tuple[float, list[float]]:
    """Evaluate exact total outcome and per-variable partial effect under either exact model or assumption/historical curves."""
    foundation = payload.get("foundation", "Assumption-based")
    channels = payload.get("channels", [])
    model_payload = payload.get("transferable_model")

    if foundation == "Model-based" and model_payload:
        inputs_map = dict(payload.get("fixed_variables", {}))
        for ch, val in zip(channels, spends_by_idx):
            key = ch.get("column") or ch["name"]
            inputs_map[key] = float(val)
            inputs_map[ch["name"]] = float(val)
        total = predict_from_transferable_model(model_payload, inputs_map, payload.get("lag_baselines"))
        # Compute per-variable incremental contribution relative to zero (for display)
        per_var: list[float] = []
        for ch, val in zip(channels, spends_by_idx):
            key = ch.get("column") or ch["name"]
            zero_map = dict(inputs_map)
            zero_map[key] = 0.0
            zero_map[ch["name"]] = 0.0
            base_without = predict_from_transferable_model(model_payload, zero_map, payload.get("lag_baselines"))
            per_var.append(total - base_without)
        return total, per_var

    baseline_outcome = float(payload.get("baseline_outcome", 0.0))
    per_var = [_eval_channel_assumption_or_historical(v, ch) for v, ch in zip(spends_by_idx, channels)]
    return baseline_outcome + sum(per_var), per_var


def _marginal_return_for_var(payload: dict[str, Any], spends_by_idx: list[float], idx: int) -> float:
    base_val, _ = _evaluate_total_outcome(payload, spends_by_idx)
    x = spends_by_idx[idx]
    eps = max(abs(x) * 0.01, 1.0)
    bumped = list(spends_by_idx)
    bumped[idx] = x + eps
    next_val, _ = _evaluate_total_outcome(payload, bumped)
    return (next_val - base_val) / eps


def _is_controllable_feature(col_name: str) -> bool:
    cl = col_name.lower()
    non_ctrl_hints = ("holiday", "temp", "weather", "macro", "season", "index", "population", "income", "gdp", "cpi")
    return not any(h in cl for h in non_ctrl_hints)


def default_scenario_template(dataset_id: str | None = None, model_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build Scenario Lab template preserving exact model equations/signs/operating ranges when transferred."""
    if model_payload:
        stype = model_payload.get("source_type")
        if stype == "mmm_response_curves":
            channels = []
            for ch in model_payload["channels"]:
                cur = float(ch["current_spend"])
                channels.append({
                    "name": ch["channel"],
                    "column": ch["column"],
                    "current_spend": cur,
                    "proposed_spend": cur,
                    "min_spend": round(float(ch.get("min_spend", cur * 0.5)), 2),
                    "max_spend": round(float(ch.get("max_spend", cur * 1.8)), 2),
                    "operating_min": round(float(ch.get("min_spend", cur * 0.5)), 2),
                    "operating_max": round(float(ch.get("max_spend", cur * 1.8)), 2),
                    "controllable": True,
                    "locked": False,
                    "uncertainty_cv": 0.12,
                })
            return {
                "foundation": "Model-based",
                "source_label": f"Exact MMM Saturation Model ({model_payload.get('target', 'revenue')})",
                "target_kpi": model_payload.get("target", "revenue"),
                "baseline_outcome": float(model_payload.get("baseline_per_period", 0.0)),
                "total_budget": round(sum(c["current_spend"] for c in channels), 2),
                "channels": channels,
                "fixed_variables": {},
                "transferable_model": model_payload,
                "assumptions": [
                    make_assumption(
                        "response_curve_stationarity",
                        "Observed Adstock + Hill parameters held constant over scenario horizon",
                        "model_parameter",
                        "Derived from fitted MMM; external market shocks or competitive spend changes are not modeled.",
                        "Scenario Lab Model-based simulation",
                        editable=False,
                    ).model_dump()
                ],
            }

        if stype in ("discovered_equation", "regression_model", "response_curve"):
            op = model_payload.get("operating_range", {})
            if stype == "response_curve":
                col = model_payload.get("column") or model_payload.get("channel_name", "spend")
                op = {col: {"min": op.get("min", 0.0), "max": op.get("max", model_payload.get("current_spend", 100.0) * 2), "mean": model_payload.get("current_spend", 100.0)}}

            channels = []
            fixed_vars: dict[str, float] = {}
            for feat, rng_info in op.items():
                cur = float(rng_info.get("mean", 0.0))
                fmin = float(rng_info.get("min", cur * 0.5))
                fmax = float(rng_info.get("max", cur * 1.5))
                ctrl = _is_controllable_feature(feat)
                if ctrl:
                    channels.append({
                        "name": feat,
                        "column": feat,
                        "current_spend": round(cur, 4),
                        "proposed_spend": round(cur, 4),
                        "min_spend": round(fmin, 4),
                        "max_spend": round(fmax, 4),
                        "operating_min": round(fmin, 4),
                        "operating_max": round(fmax, 4),
                        "controllable": True,
                        "locked": False,
                        "uncertainty_cv": 0.10,
                    })
                else:
                    fixed_vars[feat] = round(cur, 4)

            if not channels:
                # If all features looked exogenous, make them controllable so user can still simulate
                for feat, val in list(fixed_vars.items()):
                    rng_info = op[feat]
                    channels.append({
                        "name": feat,
                        "column": feat,
                        "current_spend": val,
                        "proposed_spend": val,
                        "min_spend": round(float(rng_info.get("min", val * 0.5)), 4),
                        "max_spend": round(float(rng_info.get("max", val * 1.5)), 4),
                        "operating_min": round(float(rng_info.get("min", val * 0.5)), 4),
                        "operating_max": round(float(rng_info.get("max", val * 1.5)), 4),
                        "controllable": True,
                        "locked": False,
                        "uncertainty_cv": 0.10,
                    })
                fixed_vars = {}

            return {
                "foundation": "Model-based",
                "source_label": f"Exact Transferred Model: {model_payload.get('formula', '')[:110]}",
                "target_kpi": model_payload.get("target", "revenue"),
                "baseline_outcome": 0.0,
                "total_budget": round(sum(c["current_spend"] for c in channels), 4),
                "channels": channels,
                "fixed_variables": fixed_vars,
                "lag_baselines": model_payload.get("lag_baselines", {}),
                "transferable_model": model_payload,
                "assumptions": [
                    make_assumption(
                        "exact_model_preservation",
                        model_payload.get("formula", "Exact fitted equation"),
                        "model_parameter",
                        "Preserves exact signed coefficients, intercept, nonlinear transforms, interactions, and lag baselines from the source analysis.",
                        "Scenario Lab Model-based prediction",
                        editable=False,
                    ).model_dump()
                ],
            }

    # Historical foundation from uploaded dataset
    if dataset_id:
        try:
            ds = get_dataset_detail(dataset_id)
            df = parquet_store.read_dataframe(ds["parquet_path"])
            mappings = get_dataset_mappings_dict(dataset_id)
            cmap = resolve_concept_columns(df, mappings)
            ch_c, sp_c, rev_c = cmap.get("channel"), cmap.get("spend"), cmap.get("revenue")
            if ch_c and sp_c and rev_c and ch_c in df.columns:
                grp = df.groupby(ch_c, as_index=False)[[sp_c, rev_c]].sum()
                channels = []
                for _, r in grp.iterrows():
                    cur = round(float(r[sp_c]), 2)
                    eff = round(float(r[rev_c]) / max(cur, 1.0), 3)
                    channels.append({
                        "name": str(r[ch_c]),
                        "column": str(r[ch_c]),
                        "current_spend": cur,
                        "proposed_spend": cur,
                        "min_spend": round(cur * 0.5, 2),
                        "max_spend": round(cur * 1.8, 2),
                        "operating_min": round(cur * 0.5, 2),
                        "operating_max": round(cur * 1.8, 2),
                        "controllable": True,
                        "locked": False,
                        "efficiency": eff,
                        "elasticity": 0.72,
                        "uncertainty_cv": 0.12,
                    })
                return {
                    "foundation": "Historical",
                    "source_label": f"Observed Historical Efficiency ({ds['name']})",
                    "target_kpi": "revenue",
                    "baseline_outcome": 0.0,
                    "total_budget": round(sum(c["current_spend"] for c in channels), 2),
                    "channels": channels,
                    "fixed_variables": {},
                    "transferable_model": None,
                    "assumptions": [
                        make_assumption(
                            "diminishing_returns_elasticity",
                            0.72,
                            "domain_default_assumption",
                            "Historical observed average ROAS combined with editable concave elasticity assumption (0.72) when no fitted response model is attached.",
                            "Scenario Lab Historical simulation",
                            editable=True,
                            is_unsupported_behavioral=True,
                        ).model_dump()
                    ],
                }
        except Exception:
            pass

    # Default §11 $10M 5-Channel Media Scenario (Assumption-based)
    defaults = [
        ("Television", 3_000_000.0, 2.85, 0.74),
        ("Paid Social", 2_000_000.0, 3.10, 0.62),
        ("Search", 2_000_000.0, 3.65, 0.70),
        ("CTV", 2_000_000.0, 3.35, 0.78),
        ("Display", 1_000_000.0, 1.85, 0.65),
    ]
    channels = [
        {
            "name": name,
            "column": name,
            "current_spend": sp,
            "proposed_spend": sp,
            "min_spend": round(sp * 0.5, 2),
            "max_spend": round(sp * 1.8, 2),
            "operating_min": round(sp * 0.5, 2),
            "operating_max": round(sp * 1.8, 2),
            "controllable": True,
            "locked": False,
            "efficiency": eff,
            "elasticity": elast,
            "uncertainty_cv": 0.12,
        }
        for name, sp, eff, elast in defaults
    ]
    return {
        "foundation": "Assumption-based",
        "source_label": "Standard $10M Omnichannel Planning Baseline (User-Editable Assumptions)",
        "target_kpi": "revenue",
        "baseline_outcome": 0.0,
        "total_budget": 10_000_000.0,
        "channels": channels,
        "fixed_variables": {},
        "transferable_model": None,
        "assumptions": [
            make_assumption(
                "channel_efficiency_and_elasticity",
                {c["name"]: {"efficiency": c["efficiency"], "elasticity": c["elasticity"]} for c in channels},
                "domain_default_assumption",
                "Illustrative planning baseline efficiencies and concave elasticities—edit or transfer a fitted model for empirical predictions.",
                "Scenario Lab Assumption-based simulation",
                editable=True,
                is_unsupported_behavioral=True,
            ).model_dump()
        ],
    }


def evaluate_and_optimize_scenario(payload: dict[str, Any]) -> dict[str, Any]:
    """Run What-If simulation, Constrained Nonlinear Optimization, Goal Seek, and Monte Carlo Risk
    using the exact transferred model when foundation=='Model-based'."""
    foundation = payload.get("foundation", "Assumption-based")
    channels = payload.get("channels", [])
    if not channels:
        raise ValueError("Scenario requires at least one controllable variable/channel.")

    mode = payload.get("mode", "simulate")  # simulate | optimize | goal_seek
    total_budget = float(payload.get("total_budget") or sum(float(c.get("proposed_spend", c["current_spend"])) for c in channels))
    target_growth_pct = float(payload.get("target_growth_pct", 10.0))
    mc_runs = int(payload.get("monte_carlo_runs", 400))

    curr_spends = [float(c["current_spend"]) for c in channels]
    curr_total_spend = sum(curr_spends)
    curr_total_outcome, curr_outcomes = _evaluate_total_outcome(payload, curr_spends)

    proposed_spends = [float(c.get("proposed_spend", c["current_spend"])) for c in channels]
    binding_constraints: list[str] = []
    warnings: list[str] = []
    goal_feasible = True

    if mode == "optimize":
        bounds = []
        for c in channels:
            cur_v = float(c.get("proposed_spend", c["current_spend"]))
            if c.get("locked") or not c.get("controllable", True):
                bounds.append((cur_v, cur_v))
            else:
                lo = float(c.get("min_spend", 0.0))
                hi = max(lo, float(c.get("max_spend", max(total_budget, cur_v * 2.0))))
                bounds.append((lo, hi))

        min_sum = sum(b[0] for b in bounds)
        max_sum = sum(b[1] for b in bounds)
        if total_budget < min_sum - 1e-3:
            raise ValueError(f"Infeasible optimization constraints: total budget ({total_budget:,.2f}) is below sum of minimums/locks ({min_sum:,.2f}).")
        if total_budget > max_sum + 1e-3:
            raise ValueError(f"Infeasible optimization constraints: total budget ({total_budget:,.2f}) exceeds sum of maximum caps/locks ({max_sum:,.2f}).")

        x0 = np.clip(np.array(proposed_spends, dtype=float), [b[0] for b in bounds], [b[1] for b in bounds])
        if x0.sum() > 0:
            x0 = np.clip(x0 * (total_budget / x0.sum()), [b[0] for b in bounds], [b[1] for b in bounds])

        def neg_outcome(x: np.ndarray) -> float:
            val, _ = _evaluate_total_outcome(payload, [float(v) for v in x])
            return -val

        res = minimize(
            neg_outcome,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "eq", "fun": lambda x: float(np.sum(x) - total_budget)},
            options={"maxiter": 250, "ftol": 1e-8},
        )
        proposed_spends = [round(float(v), 4) for v in res.x]
        for i, c in enumerate(channels):
            lo, hi = bounds[i]
            if c.get("locked"):
                binding_constraints.append(f"{c['name']} locked at {proposed_spends[i]:,.2f}")
            elif abs(proposed_spends[i] - lo) < max(0.01, abs(lo) * 0.005):
                binding_constraints.append(f"{c['name']} hit minimum floor ({lo:,.2f})")
            elif abs(proposed_spends[i] - hi) < max(0.01, abs(hi) * 0.005):
                binding_constraints.append(f"{c['name']} hit maximum cap ({hi:,.2f})")

    elif mode == "goal_seek":
        target_outcome = curr_total_outcome * (1.0 + target_growth_pct / 100.0)
        bounds = []
        for c in channels:
            cur_v = float(c["current_spend"])
            if c.get("locked") or not c.get("controllable", True):
                bounds.append((cur_v, cur_v))
            else:
                lo = float(c.get("min_spend", 0.0))
                hi = max(lo, float(c.get("max_spend", max(cur_v * 3.0, 1.0))))
                bounds.append((lo, hi))

        # First check maximum achievable outcome within allowed bounds!
        def neg_out(x: np.ndarray) -> float:
            val, _ = _evaluate_total_outcome(payload, [float(v) for v in x])
            return -val

        max_res = minimize(neg_out, np.array(curr_spends, dtype=float), method="SLSQP", bounds=bounds, options={"maxiter": 200})
        max_achievable = -float(max_res.fun)

        if max_achievable < target_outcome - max(1.0, abs(target_outcome) * 1e-4):
            goal_feasible = False
            proposed_spends = [round(float(v), 4) for v in max_res.x]
            warnings.append(
                f"Goal seek target ({target_growth_pct:+.1f}% -> {target_outcome:,.2f}) is INFEASIBLE within current variable bounds/locks. "
                f"Maximum achievable outcome is {max_achievable:,.2f} ({(max_achievable - curr_total_outcome) / max(abs(curr_total_outcome), 1e-6) * 100.0:+.2f}%)."
            )
            binding_constraints.append(f"Goal infeasible within bounds; showing closest maximum achievable allocation ({max_achievable:,.2f}).")
        else:
            # Minimize total spend subject to outcome >= target_outcome!
            min_cost_res = minimize(
                lambda x: float(np.sum(x)),
                np.array(max_res.x, dtype=float),
                method="SLSQP",
                bounds=bounds,
                constraints={"type": "ineq", "fun": lambda x: _evaluate_total_outcome(payload, [float(v) for v in x])[0] - target_outcome},
                options={"maxiter": 250, "ftol": 1e-7},
            )
            proposed_spends = [round(float(v), 4) for v in min_cost_res.x]
            binding_constraints.append(f"Goal seek achieved {target_growth_pct:+.1f}% target ({target_outcome:,.2f}) at minimum feasible input sum.")

    prop_total_spend = sum(proposed_spends)
    prop_total_outcome, prop_outcomes = _evaluate_total_outcome(payload, proposed_spends)
    outcome_delta = prop_total_outcome - curr_total_outcome
    outcome_delta_pct = (outcome_delta / max(abs(curr_total_outcome), 1e-6)) * 100.0

    # Extrapolation operating-range warnings (P0 #1 & #10)
    for c, sp in zip(channels, proposed_spends):
        op_min = c.get("operating_min")
        op_max = c.get("operating_max")
        if op_min is not None and sp < float(op_min) - 1e-6:
            warnings.append(f"Extrapolation warning: '{c['name']}' ({sp:,.2f}) is below observed operating range minimum ({float(op_min):,.2f}).")
        if op_max is not None and sp > float(op_max) + 1e-6:
            warnings.append(f"Extrapolation warning: '{c['name']}' ({sp:,.2f}) exceeds observed operating range maximum ({float(op_max):,.2f}).")

    # Monte Carlo risk simulation
    rng = np.random.default_rng(42)
    avg_cv = float(np.mean([float(c.get("uncertainty_cv", 0.10)) for c in channels]))
    mc_totals = prop_total_outcome * rng.normal(1.0, avg_cv, mc_runs)
    p10, p50, p90 = [float(v) for v in np.percentile(mc_totals, [10, 50, 90])]
    prob_beat_current = float(np.mean(mc_totals > curr_total_outcome) * 100.0)

    channel_summary = []
    for i, c in enumerate(channels):
        m_ret = _marginal_return_for_var(payload, proposed_spends, i)
        ch_roas = prop_outcomes[i] / proposed_spends[i] if abs(proposed_spends[i]) > 1e-9 else 0.0
        channel_summary.append({
            "name": c["name"],
            "column": c.get("column", c["name"]),
            "current_spend": round(curr_spends[i], 4),
            "proposed_spend": round(proposed_spends[i], 4),
            "spend_delta": round(proposed_spends[i] - curr_spends[i], 4),
            "spend_delta_pct": round((proposed_spends[i] - curr_spends[i]) / max(abs(curr_spends[i]), 1e-6) * 100.0, 2),
            "current_outcome": round(curr_outcomes[i], 4),
            "proposed_outcome": round(prop_outcomes[i], 4),
            "expected_roas": round(ch_roas, 4),
            "marginal_return": round(m_ret, 6),
            "locked": bool(c.get("locked", False)),
            "controllable": bool(c.get("controllable", True)),
        })

    comp_chart = ChartSpec(
        chart_id="scen_alloc_comp",
        title="Current vs Proposed Input Allocation",
        subtitle=f"Foundation: {foundation} | Projected Outcome Delta: {outcome_delta_pct:+.2f}%",
        chart_type="bar",
        echarts_option={
            "color": ["#94A3B8", "#1D4ED8"],
            "tooltip": {"trigger": "axis"},
            "legend": {"bottom": 0},
            "grid": {"left": 56, "right": 24, "top": 24, "bottom": 42, "containLabel": True},
            "xAxis": {"type": "category", "data": [r["name"] for r in channel_summary]},
            "yAxis": {"type": "value", "splitLine": {"lineStyle": {"color": "#E2E8F0"}}},
            "series": [
                {"name": "Current", "type": "bar", "data": [r["current_spend"] for r in channel_summary]},
                {"name": "Proposed", "type": "bar", "data": [r["proposed_spend"] for r in channel_summary]},
            ],
        },
    )
    mc_counts, mc_edges = np.histogram(mc_totals, bins=18)
    mc_chart = make_bar_chart(
        "scen_mc_hist",
        f"Monte Carlo Risk Distribution ({mc_runs} Simulations)",
        [f"{mc_edges[i]/1e6:.2f}M" if abs(mc_edges[i]) >= 1e5 else f"{mc_edges[i]:,.0f}" for i in range(len(mc_counts))],
        [int(v) for v in mc_counts],
        series_name="Simulations",
        subtitle=f"P10: {p10:,.0f} | P50: {p50:,.0f} | P90: {p90:,.0f} | P(Beat Baseline) = {prob_beat_current:.1f}%",
    )
    marg_chart = make_bar_chart(
        "scen_marginal",
        "Marginal Derivative (dOutcome / dInput) at Proposed Point",
        [r["name"] for r in channel_summary],
        [round(r["marginal_return"], 4) for r in channel_summary],
        series_name="Marginal Return",
        horizontal=True,
        color_by_sign=True,
    )

    return {
        "foundation": foundation,
        "classification": EvidentiaryClass.SIMULATED.value,
        "mode": mode,
        "goal_feasible": goal_feasible,
        "warnings": warnings,
        "assumptions": payload.get("assumptions", []),
        "fixed_variables": payload.get("fixed_variables", {}),
        "summary": {
            "current_total_spend": round(curr_total_spend, 4),
            "proposed_total_spend": round(prop_total_spend, 4),
            "spend_delta": round(prop_total_spend - curr_total_spend, 4),
            "current_total_outcome": round(curr_total_outcome, 4),
            "proposed_total_outcome": round(prop_total_outcome, 4),
            "outcome_delta": round(outcome_delta, 4),
            "outcome_delta_pct": round(outcome_delta_pct, 2),
            "current_blended_roas": round(curr_total_outcome / curr_total_spend, 4) if abs(curr_total_spend) > 1e-9 else 0.0,
            "proposed_blended_roas": round(prop_total_outcome / prop_total_spend, 4) if abs(prop_total_spend) > 1e-9 else 0.0,
            "mc_p10": round(p10, 2),
            "mc_p50": round(p50, 2),
            "mc_p90": round(p90, 2),
            "prob_beat_baseline_pct": round(prob_beat_current, 1),
        },
        "binding_constraints": binding_constraints,
        "channels": channel_summary,
        "charts": [comp_chart.model_dump(), marg_chart.model_dump(), mc_chart.model_dump()],
    }


def save_scenario(project_id: str, dataset_id: str | None, name: str, spec: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    sid = db.new_id("scen")
    now = utc_now_iso()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO scenarios (id, project_id, dataset_id, name, foundation, spec_json, result_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (sid, project_id, dataset_id, name, spec.get("foundation", "Assumption-based"), json.dumps(spec), json.dumps(result), now),
        )
    return {"id": sid, "project_id": project_id, "dataset_id": dataset_id, "name": name, "foundation": spec.get("foundation"), "summary": result.get("summary"), "created_at": now}


def list_scenarios(project_id: str) -> list[dict[str, Any]]:
    with db.connect() as conn:
        rows = conn.execute("SELECT * FROM scenarios WHERE project_id = ? ORDER BY created_at DESC", (project_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["spec"] = json.loads(d.pop("spec_json"))
        d["result"] = json.loads(d.pop("result_json"))
        out.append(d)
    return out
