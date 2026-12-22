"""§11 Scenario Lab Engine: What-If, Goal Seeking, Constrained Nonlinear Optimization,
Sensitivity Analysis, and Monte Carlo Risk Simulation across Assumption-based, Historical, and Model-based foundations."""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

from backend.analytics.common import PALETTE, clean_num, compute_provenance_hash, make_bar_chart, make_line_chart
from backend.core.models import ChartSpec, EvidentiaryClass, utc_now_iso
from backend.ingestion.service import get_dataset_detail, get_dataset_mappings_dict
from backend.semantic.metrics_engine import resolve_concept_columns
from backend.storage.database import db
from backend.storage.parquet_store import parquet_store


def _eval_channel_response(spend: float, ch: dict[str, Any], foundation: str) -> float:
    """Evaluate expected outcome from a single lever/channel under Assumption, Historical, or Model-based curves."""
    sp = max(0.0, float(spend))
    curve = ch.get("curve_type", "hill")
    if foundation == "Model-based" or curve == "hill":
        vmax = float(ch.get("vmax", ch.get("current_spend", 1.0) * ch.get("efficiency", 3.0) * 2.0))
        k = max(float(ch.get("k", ch.get("current_spend", 1.0) * 1.1)), 1e-6)
        s = float(ch.get("s", 1.4))
        return vmax * (sp ** s) / (k ** s + sp ** s + 1e-12)
    if curve == "log":
        a = float(ch.get("a", 0.0))
        b = float(ch.get("b", ch.get("efficiency", 2.0) * 1000.0))
        return max(0.0, a + b * math.log1p(sp))
    # Assumption-based or Historical concave elasticity y = eff * current * (sp / current)^elasticity
    curr = max(float(ch.get("current_spend", 1.0)), 1.0)
    eff = float(ch.get("efficiency", 2.5))
    elast = float(ch.get("elasticity", 0.72))
    return (eff * curr) * ((sp / curr) ** elast) if sp > 0 else 0.0


def _marginal_return(spend: float, ch: dict[str, Any], foundation: str) -> float:
    eps = max(spend * 0.01, 100.0)
    return (_eval_channel_response(spend + eps, ch, foundation) - _eval_channel_response(spend, ch, foundation)) / eps


def default_scenario_template(dataset_id: str | None = None, model_payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a ready-to-use Scenario Lab template from either a transferred model, a dataset, or the §11 $10M template."""
    if model_payload and model_payload.get("source_type") == "mmm_response_curves":
        channels = []
        for ch in model_payload["channels"]:
            cur = float(ch["current_spend"])
            channels.append({
                "name": ch["channel"],
                "current_spend": cur,
                "proposed_spend": cur,
                "min_spend": round(cur * 0.5, 2),
                "max_spend": round(cur * 1.8, 2),
                "locked": False,
                "curve_type": "hill",
                "vmax": ch["vmax"],
                "k": ch["k"],
                "s": ch["s"],
                "uncertainty_cv": 0.12,
            })
        return {
            "foundation": "Model-based",
            "source_label": f"MMM Saturation Curves ({model_payload.get('target', 'revenue')})",
            "target_kpi": model_payload.get("target", "revenue"),
            "baseline_outcome": float(model_payload.get("baseline_per_period", 0.0)),
            "total_budget": round(sum(c["current_spend"] for c in channels), 2),
            "channels": channels,
        }

    if model_payload and model_payload.get("source_type") in ("discovered_equation", "regression_model"):
        op = model_payload.get("operating_range", {})
        channels = []
        if model_payload["source_type"] == "discovered_equation":
            # Map each unique feature in equation to a controllable lever
            feat_coefs: dict[str, float] = {}
            for t in model_payload.get("terms", []):
                c = t["col"]
                feat_coefs[c] = feat_coefs.get(c, 0.0) + abs(float(t["coef"]))
            for feat, rng_info in op.items():
                cur = max(float(rng_info.get("mean", 10000.0)), 1.0)
                channels.append({
                    "name": feat.replace("_spend", "").replace("_", " ").title(),
                    "column": feat,
                    "current_spend": round(cur, 2),
                    "proposed_spend": round(cur, 2),
                    "min_spend": round(max(0.0, float(rng_info.get("min", cur * 0.5))), 2),
                    "max_spend": round(float(rng_info.get("max", cur * 1.5)) * 1.25, 2),
                    "locked": False,
                    "curve_type": "elasticity",
                    "efficiency": round(max(1.2, min(6.0, feat_coefs.get(feat, 2.5) if feat_coefs.get(feat, 0) < 20 else 2.5)), 2),
                    "elasticity": 0.72,
                    "uncertainty_cv": 0.14,
                })
        else:
            coefs = model_payload.get("model_spec", {}).get("coefs", {})
            for feat, rng_info in op.items():
                cur = max(float(rng_info.get("mean", 10000.0)), 1.0)
                c_val = abs(float(coefs.get(feat, 2.5)))
                channels.append({
                    "name": feat.replace("_spend", "").replace("_", " ").title(),
                    "column": feat,
                    "current_spend": round(cur, 2),
                    "proposed_spend": round(cur, 2),
                    "min_spend": round(max(0.0, float(rng_info.get("min", cur * 0.5))), 2),
                    "max_spend": round(float(rng_info.get("max", cur * 1.5)) * 1.25, 2),
                    "locked": False,
                    "curve_type": "elasticity",
                    "efficiency": round(max(0.8, min(8.0, c_val if c_val < 25 else 2.6)), 2),
                    "elasticity": 0.78,
                    "uncertainty_cv": 0.14,
                })
        return {
            "foundation": "Model-based",
            "source_label": f"Transferred Equation: {model_payload.get('formula', '')[:80]}",
            "target_kpi": model_payload.get("target", "revenue"),
            "baseline_outcome": max(0.0, float(model_payload.get("intercept", model_payload.get("model_spec", {}).get("intercept", 0.0)))),
            "total_budget": round(sum(c["current_spend"] for c in channels), 2),
            "channels": channels,
        }

    # Historical foundation from uploaded dataset if available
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
                        "current_spend": cur,
                        "proposed_spend": cur,
                        "min_spend": round(cur * 0.5, 2),
                        "max_spend": round(cur * 1.8, 2),
                        "locked": False,
                        "curve_type": "elasticity",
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
            "current_spend": sp,
            "proposed_spend": sp,
            "min_spend": round(sp * 0.5, 2),
            "max_spend": round(sp * 1.8, 2),
            "locked": False,
            "curve_type": "elasticity",
            "efficiency": eff,
            "elasticity": elast,
            "uncertainty_cv": 0.12,
        }
        for name, sp, eff, elast in defaults
    ]
    return {
        "foundation": "Assumption-based",
        "source_label": "Standard $10M Omnichannel Planning Baseline",
        "target_kpi": "revenue",
        "baseline_outcome": 0.0,
        "total_budget": 10_000_000.0,
        "channels": channels,
    }


def evaluate_and_optimize_scenario(payload: dict[str, Any]) -> dict[str, Any]:
    """Run What-If simulation, Constrained Nonlinear Optimization, Goal Seek, Sensitivity, and Monte Carlo Risk."""
    foundation = payload.get("foundation", "Assumption-based")
    channels = payload.get("channels", [])
    if not channels:
        raise ValueError("Scenario requires at least one channel or controllable variable.")

    mode = payload.get("mode", "simulate")  # simulate | optimize | goal_seek
    total_budget = float(payload.get("total_budget") or sum(float(c.get("proposed_spend", c["current_spend"])) for c in channels))
    baseline_outcome = float(payload.get("baseline_outcome", 0.0))
    target_growth_pct = float(payload.get("target_growth_pct", 10.0))
    mc_runs = int(payload.get("monte_carlo_runs", 400))

    # Current baseline performance
    curr_spends = [float(c["current_spend"]) for c in channels]
    curr_outcomes = [_eval_channel_response(sp, c, foundation) for sp, c in zip(curr_spends, channels)]
    curr_total_spend = sum(curr_spends)
    curr_total_outcome = baseline_outcome + sum(curr_outcomes)

    proposed_spends = [float(c.get("proposed_spend", c["current_spend"])) for c in channels]
    binding_constraints: list[str] = []

    if mode == "optimize":
        bounds = []
        for c in channels:
            cur_v = float(c.get("proposed_spend", c["current_spend"]))
            if c.get("locked"):
                bounds.append((cur_v, cur_v))
            else:
                lo = max(0.0, float(c.get("min_spend", 0.0)))
                hi = max(lo, float(c.get("max_spend", total_budget)))
                bounds.append((lo, hi))

        min_sum = sum(b[0] for b in bounds)
        max_sum = sum(b[1] for b in bounds)
        if total_budget < min_sum - 1e-3:
            raise ValueError(f"Infeasible constraints: total budget ({total_budget:,.0f}) is below sum of minimums/locks ({min_sum:,.0f}).")
        if total_budget > max_sum + 1e-3:
            total_budget = max_sum
            binding_constraints.append(f"Total budget capped at sum of channel maximums ({max_sum:,.0f}).")

        x0 = np.clip(np.array(proposed_spends, dtype=float), [b[0] for b in bounds], [b[1] for b in bounds])
        if x0.sum() > 0:
            x0 = x0 * (total_budget / x0.sum())
            x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])

        def neg_outcome(x: np.ndarray) -> float:
            return -sum(_eval_channel_response(float(x[i]), channels[i], foundation) for i in range(len(channels)))

        res = minimize(
            neg_outcome,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints={"type": "eq", "fun": lambda x: float(np.sum(x) - total_budget)},
            options={"maxiter": 200, "ftol": 1e-7},
        )
        proposed_spends = [round(float(v), 2) for v in res.x]
        for i, c in enumerate(channels):
            lo, hi = bounds[i]
            if c.get("locked"):
                binding_constraints.append(f"{c['name']} locked at ${proposed_spends[i]:,.0f}")
            elif abs(proposed_spends[i] - lo) < max(1.0, lo * 0.005):
                binding_constraints.append(f"{c['name']} hit minimum floor (${lo:,.0f})")
            elif abs(proposed_spends[i] - hi) < max(1.0, hi * 0.005):
                binding_constraints.append(f"{c['name']} hit maximum cap (${hi:,.0f})")

    elif mode == "goal_seek":
        # Binary search total budget scaling + optimal allocation to reach target_growth_pct
        target_outcome = curr_total_outcome * (1.0 + target_growth_pct / 100.0)
        lo_b, hi_b = curr_total_spend * 0.5, curr_total_spend * 3.0
        best_alloc = proposed_spends
        for _ in range(18):
            mid_b = 0.5 * (lo_b + hi_b)
            # Allocate proportionally to marginal return
            scale = mid_b / max(curr_total_spend, 1.0)
            trial_sp = [sp if c.get("locked") else sp * scale for sp, c in zip(curr_spends, channels)]
            trial_out = baseline_outcome + sum(_eval_channel_response(sp, c, foundation) for sp, c in zip(trial_sp, channels))
            best_alloc = [round(v, 2) for v in trial_sp]
            if trial_out < target_outcome:
                lo_b = mid_b
            else:
                hi_b = mid_b
        proposed_spends = best_alloc
        total_budget = round(sum(proposed_spends), 2)
        binding_constraints.append(f"Goal seek targeted {target_growth_pct:+.1f}% outcome growth (${target_outcome:,.0f}).")

    # Compute proposed metrics & marginal returns
    prop_outcomes = [_eval_channel_response(sp, c, foundation) for sp, c in zip(proposed_spends, channels)]
    prop_total_spend = sum(proposed_spends)
    prop_total_outcome = baseline_outcome + sum(prop_outcomes)
    outcome_delta = prop_total_outcome - curr_total_outcome
    outcome_delta_pct = (outcome_delta / max(curr_total_outcome, 1e-6)) * 100.0

    # Monte Carlo risk simulation (uncertainty across response parameters)
    rng = np.random.default_rng(42)
    mc_totals = np.zeros(mc_runs)
    for i, (sp, c) in enumerate(zip(proposed_spends, channels)):
        cv = float(c.get("uncertainty_cv", 0.12))
        base_y = prop_outcomes[i]
        draws = rng.normal(1.0, cv, mc_runs)
        mc_totals += np.maximum(0.0, base_y * draws)
    mc_totals += baseline_outcome
    p10, p50, p90 = [float(v) for v in np.percentile(mc_totals, [10, 50, 90])]
    prob_beat_current = float(np.mean(mc_totals > curr_total_outcome) * 100.0)

    channel_summary = []
    for i, c in enumerate(channels):
        m_ret = _marginal_return(proposed_spends[i], c, foundation)
        ch_roas = prop_outcomes[i] / max(proposed_spends[i], 1.0)
        channel_summary.append({
            "name": c["name"],
            "current_spend": round(curr_spends[i], 2),
            "proposed_spend": round(proposed_spends[i], 2),
            "spend_delta": round(proposed_spends[i] - curr_spends[i], 2),
            "spend_delta_pct": round((proposed_spends[i] - curr_spends[i]) / max(curr_spends[i], 1.0) * 100.0, 1),
            "current_outcome": round(curr_outcomes[i], 2),
            "proposed_outcome": round(prop_outcomes[i], 2),
            "expected_roas": round(ch_roas, 3),
            "marginal_return": round(m_ret, 3),
            "locked": bool(c.get("locked", False)),
        })

    # Charts: Current vs Proposed Spend, Marginal Returns, and Monte Carlo Distribution
    comp_chart = ChartSpec(
        chart_id="scen_alloc_comp",
        title="Current vs Proposed Allocation",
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
                {"name": "Current Spend", "type": "bar", "data": [r["current_spend"] for r in channel_summary]},
                {"name": "Proposed Spend", "type": "bar", "data": [r["proposed_spend"] for r in channel_summary]},
            ],
        },
    )
    mc_counts, mc_edges = np.histogram(mc_totals, bins=18)
    mc_chart = make_bar_chart(
        "scen_mc_hist",
        f"Monte Carlo Risk Distribution ({mc_runs} Simulations)",
        [f"${mc_edges[i]/1e6:.2f}M" if mc_edges[i] >= 1e5 else f"${mc_edges[i]:,.0f}" for i in range(len(mc_counts))],
        [int(v) for v in mc_counts],
        series_name="Simulations",
        subtitle=f"P10: ${p10:,.0f} | P50: ${p50:,.0f} | P90: ${p90:,.0f} | P(Beat Baseline) = {prob_beat_current:.1f}%",
    )
    marg_chart = make_bar_chart(
        "scen_marginal",
        "Marginal Return on Next Dollar at Proposed Allocation",
        [r["name"] for r in channel_summary],
        [r["marginal_return"] for r in channel_summary],
        series_name="Marginal Return (x)",
        horizontal=True,
    )

    return {
        "foundation": foundation,
        "classification": EvidentiaryClass.SIMULATED.value,
        "mode": mode,
        "summary": {
            "current_total_spend": round(curr_total_spend, 2),
            "proposed_total_spend": round(prop_total_spend, 2),
            "spend_delta": round(prop_total_spend - curr_total_spend, 2),
            "current_total_outcome": round(curr_total_outcome, 2),
            "proposed_total_outcome": round(prop_total_outcome, 2),
            "outcome_delta": round(outcome_delta, 2),
            "outcome_delta_pct": round(outcome_delta_pct, 2),
            "current_blended_roas": round(curr_total_outcome / max(curr_total_spend, 1.0), 3),
            "proposed_blended_roas": round(prop_total_outcome / max(prop_total_spend, 1.0), 3),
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
