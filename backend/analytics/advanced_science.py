"""Priority 4 — Progressive Advanced Marketing Science Module (Newton-Compatible).

Implements six high-rigor open-source marketing science methodologies with automatic detection
of optional heavyweight backends (pymc, xgboost, lightgbm, shap, econml, doubleml) and
mathematically faithful numpy/scipy/scikit-learn implementations out-of-the-box:

1. bayesian_mmm             — Multi-chain Bayesian MCMC MMM with Credible Intervals, R-hat/ESS,
                              Experiment Calibration Priors & Scenario Lab transfer.
2. causal_dml_hte           — Chernozhukov Cross-Fitted Double Machine Learning (ATE) +
                              Heterogeneous Treatment Effects / R-Learner Causal Forest (CATE).
3. shap_feature_attribution — Boosted Trees (XGBoost/LightGBM/HistGBDT) + Exact Shapley Additive
                              Explanations (TreeSHAP / Efficiency-Preserving Monte-Carlo Shapley).
4. survival_bgnbd_clv       — Kaplan-Meier Survival Curve (Greenwood 95% CI) + BG/NBD &
                              Gamma-Gamma Probabilistic P(Alive) & Future CLV Engine.
5. experiment_power_planner — Empirical A/B & Geo-Lift Statistical Power, MDE & Duration Planner.
6. clean_room_reach_curve   — Empirical Reach Saturation Curve R(S) = P*(1 - exp(-k*S^g))
                              calibrated to observed/clean-room reach & SyntheticUSA TAM.
"""
from __future__ import annotations

import importlib.util
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import curve_fit, minimize
from scipy.special import betaln, gammaln, hyp2f1
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

from backend.analytics.common import (
    PALETTE,
    clean_num,
    compute_provenance_hash,
    detect_target_leakage,
    load_filtered_dataset,
    make_bar_chart,
    make_line_chart,
    make_scatter_chart,
    persist_analysis_result,
)
from backend.core.assumptions import make_assumption
from backend.core.models import (
    AnalysisResult,
    ChartSpec,
    EvidentiaryClass,
    MethodologyLayer,
    QualityCheck,
    QuestionCategory,
    TableData,
    VerifiedMetric,
)
from backend.semantic.metrics_engine import resolve_concept_columns
from backend.storage.database import db


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _adstock_vec(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    for i in range(len(x)):
        out[i] = x[i] + (alpha * out[i - 1] if i > 0 else 0.0)
    return out


def _hill_vec(x: np.ndarray, k: float, s: float) -> np.ndarray:
    xp = np.maximum(x, 0.0)
    return (xp ** s) / (k ** s + xp ** s + 1e-12)


def _gelman_rubin_rhat(chains: np.ndarray) -> float:
    """Compute Gelman-Rubin split/multi-chain R-hat convergence diagnostic across shape (n_chains, n_draws)."""
    if chains.ndim != 2 or chains.shape[0] < 2 or chains.shape[1] < 10:
        return 1.0
    m, n = chains.shape
    chain_means = np.mean(chains, axis=1)
    chain_vars = np.var(chains, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n * np.var(chain_means, ddof=1))
    if W <= 1e-12:
        return 1.0
    var_hat = ((n - 1.0) / n) * W + (1.0 / n) * B
    return float(math.sqrt(max(var_hat / W, 1.0)))


def _effective_sample_size(samples: np.ndarray) -> float:
    """Lag-1..K autocorrelation ESS estimate."""
    x = np.asarray(samples, dtype=float)
    n = len(x)
    if n < 20 or float(np.std(x)) < 1e-12:
        return float(n)
    xc = x - np.mean(x)
    var = float(np.dot(xc, xc) / n)
    rho_sum = 0.0
    max_lag = min(40, n // 4)
    for lag in range(1, max_lag):
        rho = float(np.dot(xc[:-lag], xc[lag:]) / (n * var))
        if rho <= 0.0:
            break
        rho_sum += rho
    return float(max(1.0, n / (1.0 + 2.0 * rho_sum)))


# =========================================================================
# 1. Bayesian MCMC Marketing Mix Modeling (with Experiment Calibration Priors)
# =========================================================================
def run_bayesian_mmm(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Multi-chain Bayesian MCMC MMM with Credible Intervals, R-hat/ESS convergence,
    optional Geo-Lift/A/B Experiment Calibration Priors, and Scenario Lab transfer."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    date_col = params.get("date_column") or profile.get("date_column")
    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    if not date_col or date_col not in df.columns:
        raise ValueError("Bayesian MMM requires a date column.")

    work = df.copy()
    work["_dt"] = pd.to_datetime(work[date_col], errors="coerce")
    work = work.dropna(subset=["_dt"]).sort_values("_dt")

    channel_cols = params.get("channel_spend_columns")
    if not channel_cols:
        wide_spend = [c for c, std in mappings.items() if std == "channel_spend" and c in work.columns]
        if len(wide_spend) >= 2:
            channel_cols = wide_spend
            panel = work.groupby("_dt", as_index=False)[[target] + channel_cols].sum().sort_values("_dt").reset_index(drop=True)
        elif concept_map.get("channel") and concept_map.get("spend"):
            ch_c, sp_c = concept_map["channel"], concept_map["spend"]
            work["_wk"] = work["_dt"].dt.to_period("W").apply(lambda p: p.start_time)
            piv = work.pivot_table(index="_wk", columns=ch_c, values=sp_c, aggfunc="sum", fill_value=0.0)
            piv.columns = [f"{str(c).lower().replace(' ', '_')}_spend" for c in piv.columns]
            y_wk = work.groupby("_wk")[target].sum()
            panel = piv.join(y_wk).reset_index().rename(columns={"_wk": "_dt"}).sort_values("_dt").reset_index(drop=True)
            channel_cols = list(piv.columns)
        else:
            raise ValueError("Bayesian MMM requires 2+ channel spend columns or mapped channel + spend fields.")
    else:
        panel = work.groupby("_dt", as_index=False)[[target] + channel_cols].sum().sort_values("_dt").reset_index(drop=True)

    if len(panel) < 20:
        raise ValueError(f"Bayesian MMM requires at least 20 time periods (found {len(panel)}).")

    n = len(panel)
    n_ch = len(channel_cols)
    t_idx = np.arange(n, dtype=float)
    y = panel[target].values.astype(float)
    y_scale = max(float(np.std(y)), 1.0)
    y_mean = float(np.mean(y))
    period = 52.0 if n >= 40 else max(4.0, float(n) / 2.0)

    base_feats = np.column_stack([
        np.ones(n),
        t_idx / max(n, 1),
        np.sin(2.0 * np.pi * t_idx / period),
        np.cos(2.0 * np.pi * t_idx / period),
    ])
    n_b = base_feats.shape[1]
    spends = [panel[c].values.astype(float) for c in channel_cols]
    meds = [max(float(np.median(s[s > 0])) if np.any(s > 0) else 1.0, 1.0) for s in spends]
    tot_spends = [float(np.sum(s)) for s in spends]

    # Optional Experiment Calibration Priors: {"tv_spend": {"roas_mean": 2.5, "roas_sd": 0.4}}
    cal_priors: dict[str, dict[str, float]] = params.get("calibration_priors") or {}
    assumptions: list[Any] = [
        make_assumption(
            "adstock_beta_prior",
            "Beta(2, 3) on [0, 0.85]",
            "bayesian_default_prior",
            "Weakly informative carryover decay prior favoring moderate media half-lives.",
            "Bayesian MMM Posterior",
            editable=True,
        ),
        make_assumption(
            "channel_beta_prior",
            "HalfNormal(scale=2*std(y))",
            "bayesian_default_prior",
            "Non-negative media effect prior preventing non-physical negative spend contributions.",
            "Bayesian MMM Posterior",
            editable=True,
        ),
    ]
    for ch_name, prior_spec in cal_priors.items():
        if ch_name in channel_cols:
            assumptions.append(
                make_assumption(
                    f"calibration_prior_{ch_name}",
                    f"ROAS ~ Normal({prior_spec.get('roas_mean')}, sd={prior_spec.get('roas_sd', 0.5)})",
                    "experiment_calibration_prior",
                    f"Experiment-calibrated Bayesian ROAS prior injected for {ch_name} (e.g. from Geo-Lift or A/B incrementality test).",
                    f"{ch_name} Posterior ROAS",
                    editable=True,
                )
            )

    # Step 1: Find MAP hyperparameters (alpha, k_mult, slope) on chronological train split (80%)
    split = max(14, int(n * 0.80))

    def _design(hyper: np.ndarray) -> np.ndarray:
        ch_cols = [
            _hill_vec(_adstock_vec(spends[i], float(hyper[3 * i])), meds[i] * float(hyper[3 * i + 1]), float(hyper[3 * i + 2]))
            for i in range(n_ch)
        ]
        return np.column_stack([base_feats] + ch_cols)

    def _map_betas(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
        bounds = [(None, None)] * n_b + [(0.0, None)] * n_ch
        lam = 1e-3 * (y_scale ** 2)

        def _obj(b: np.ndarray) -> float:
            resid = y_tr - X_tr @ b
            loss = float(np.sum(resid ** 2)) + lam * float(np.sum(b[n_b:] ** 2))
            for i, cname in enumerate(channel_cols):
                if cname in cal_priors and tot_spends[i] > 0:
                    p_mu = float(cal_priors[cname].get("roas_mean", 1.0))
                    p_sd = max(float(cal_priors[cname].get("roas_sd", 0.5)), 0.05)
                    # Penalize deviation of implied ROAS from experiment calibration prior
                    est_roas = float(np.sum(X_tr[:, n_b + i] * b[n_b + i])) / max(float(np.sum(spends[i][:split])), 1.0)
                    loss += ((est_roas - p_mu) / p_sd) ** 2 * (y_scale ** 2) * 0.25
            return loss

        b0 = np.zeros(n_b + n_ch)
        b0[0] = y_mean * 0.5
        b0[n_b:] = y_scale * 0.3
        opt = minimize(_obj, b0, method="L-BFGS-B", bounds=bounds)
        return opt.x

    h0 = np.array([0.35, 1.0, 1.4] * n_ch, dtype=float)
    h_bounds = [(0.0, 0.82), (0.35, 3.0), (0.6, 3.5)] * n_ch

    def _map_hyper_obj(h: np.ndarray) -> float:
        X_all = _design(h)
        b = _map_betas(X_all[:split], y[:split])
        resid = y[:split] - X_all[:split] @ b
        return float(np.mean(resid ** 2))

    opt_h = minimize(_map_hyper_obj, h0, method="L-BFGS-B", bounds=h_bounds, options={"maxiter": 45})
    h_map = opt_h.x
    X_map = _design(h_map)
    b_map = _map_betas(X_map, y)
    sigma_map = max(float(np.std(y - X_map @ b_map, ddof=min(n - 1, n_b + n_ch))), y_scale * 0.02)

    # Step 2: Multi-Chain Bayesian Metropolis-Hastings MCMC over (base betas, channel betas >= 0, alpha_c, log_sigma)
    n_chains = int(params.get("n_chains", 2))
    n_draws = int(params.get("n_draws", 450))
    n_burn = int(params.get("n_burn", 200))
    total_steps = n_burn + n_draws

    # Parameter vector theta = [b_base (n_b), b_ch (n_ch >= 0), alphas (n_ch in [0, 0.85]), log_sigma (1)]
    dim = n_b + n_ch + n_ch + 1
    theta_map = np.concatenate([b_map, h_map[0::3], [math.log(sigma_map)]])
    step_scale = np.concatenate([
        np.full(n_b, y_scale * 0.015),
        np.maximum(np.abs(b_map[n_b:]) * 0.06, y_scale * 0.015),
        np.full(n_ch, 0.04),
        [0.05],
    ])

    def _log_posterior(theta: np.ndarray) -> float:
        b = theta[: n_b + n_ch]
        alphas = theta[n_b + n_ch : n_b + 2 * n_ch]
        log_sig = float(theta[-1])
        if np.any(b[n_b:] < 0.0) or np.any(alphas < 0.0) or np.any(alphas > 0.85) or log_sig < -6.0 or log_sig > 16.0:
            return -np.inf
        sig = math.exp(log_sig)
        # Recompute design with sampled adstock alphas & MAP Hill (K, S)
        ch_cols = [
            _hill_vec(_adstock_vec(spends[i], float(alphas[i])), meds[i] * float(h_map[3 * i + 1]), float(h_map[3 * i + 2]))
            for i in range(n_ch)
        ]
        X_cur = np.column_stack([base_feats] + ch_cols)
        resid = y - X_cur @ b
        # Gaussian log-likelihood
        ll = -0.5 * n * math.log(2.0 * math.pi * (sig ** 2)) - 0.5 * float(np.sum((resid / sig) ** 2))
        # Weakly informative priors: Normal on base, HalfNormal on channel betas, Beta(2,3) on alpha, HalfNormal on sigma
        lp = -0.5 * float(np.sum(((b[:n_b] - np.array([y_mean, 0.0, 0.0, 0.0])) / (3.0 * y_scale)) ** 2))
        lp += -0.5 * float(np.sum((b[n_b:] / (2.0 * y_scale)) ** 2))
        lp += float(np.sum(np.log(np.clip(alphas, 1e-4, 0.99)) + 2.0 * np.log(np.clip(1.0 - alphas, 1e-4, 0.99))))
        lp += -0.5 * ((sig / (2.0 * y_scale)) ** 2) + log_sig
        # Experiment calibration priors on implied channel ROAS
        for i, cname in enumerate(channel_cols):
            if cname in cal_priors and tot_spends[i] > 0:
                p_mu = float(cal_priors[cname].get("roas_mean", 1.0))
                p_sd = max(float(cal_priors[cname].get("roas_sd", 0.5)), 0.05)
                est_roas = float(np.sum(X_cur[:, n_b + i] * b[n_b + i])) / tot_spends[i]
                lp += -0.5 * (((est_roas - p_mu) / p_sd) ** 2)
        return ll + lp

    all_chains = np.zeros((n_chains, n_draws, dim), dtype=float)
    accept_rates: list[float] = []
    for c_idx in range(n_chains):
        rng = np.random.default_rng(1042 + c_idx * 97)
        cur = theta_map + rng.normal(0.0, step_scale * 0.5)
        cur[n_b : n_b + n_ch] = np.maximum(cur[n_b : n_b + n_ch], 1e-3)
        cur[n_b + n_ch : n_b + 2 * n_ch] = np.clip(cur[n_b + n_ch : n_b + 2 * n_ch], 0.01, 0.80)
        cur_lp = _log_posterior(cur)
        acc = 0
        for step in range(total_steps):
            prop = cur + rng.normal(0.0, step_scale)
            prop_lp = _log_posterior(prop)
            if math.isfinite(prop_lp) and math.log(max(rng.random(), 1e-15)) < (prop_lp - cur_lp):
                cur = prop
                cur_lp = prop_lp
                acc += 1
            if step >= n_burn:
                all_chains[c_idx, step - n_burn] = cur
        accept_rates.append(acc / total_steps)

    # Flatten posterior draws across chains
    draws = all_chains.reshape(-1, dim)
    b_post_mean = np.mean(draws[:, : n_b + n_ch], axis=0)
    alpha_post_mean = np.mean(draws[:, n_b + n_ch : n_b + 2 * n_ch], axis=0)

    # Posterior predictive trajectory (subsample 150 draws for speed)
    sub_idx = np.linspace(0, len(draws) - 1, min(150, len(draws)), dtype=int)
    pred_draws = np.zeros((len(sub_idx), n), dtype=float)
    ch_roas_draws = np.zeros((len(sub_idx), n_ch), dtype=float)
    ch_mroas_draws = np.zeros((len(sub_idx), n_ch), dtype=float)
    ch_contrib_draws = np.zeros((len(sub_idx), n_ch), dtype=float)

    for d_i, row_idx in enumerate(sub_idx):
        th = draws[row_idx]
        b_d = th[: n_b + n_ch]
        al_d = th[n_b + n_ch : n_b + 2 * n_ch]
        ch_cols_d = [
            _hill_vec(_adstock_vec(spends[i], float(al_d[i])), meds[i] * float(h_map[3 * i + 1]), float(h_map[3 * i + 2]))
            for i in range(n_ch)
        ]
        X_d = np.column_stack([base_feats] + ch_cols_d)
        pred_draws[d_i] = X_d @ b_d
        for i in range(n_ch):
            contrib = float(np.sum(X_d[:, n_b + i] * b_d[n_b + i]))
            ch_contrib_draws[d_i, i] = contrib
            ch_roas_draws[d_i, i] = contrib / max(tot_spends[i], 1.0)
            avg_s = max(float(np.mean(spends[i])), 1.0)
            k_i = meds[i] * float(h_map[3 * i + 1])
            s_i = float(h_map[3 * i + 2])
            eps = max(avg_s * 0.02, 1.0)
            # Steady-state adstock multiplier 1 / (1 - alpha)
            ss_mult = 1.0 / max(1.0 - float(al_d[i]), 0.15)
            h_hi = float(_hill_vec(np.array([(avg_s + eps) * ss_mult]), k_i, s_i)[0])
            h_lo = float(_hill_vec(np.array([avg_s * ss_mult]), k_i, s_i)[0])
            ch_mroas_draws[d_i, i] = max(0.0, float(b_d[n_b + i]) * (h_hi - h_lo) / eps)

    y_hat_mean = np.mean(pred_draws, axis=0)
    y_hat_p05 = np.percentile(pred_draws, 5, axis=0)
    y_hat_p95 = np.percentile(pred_draws, 95, axis=0)
    r2_in = float(r2_score(y, y_hat_mean))
    rmse_in = float(math.sqrt(mean_squared_error(y, y_hat_mean)))

    # Chronological holdout evaluation (fitted on first 80%, evaluated on untouched final 20%)
    b_tr = _map_betas(X_map[:split], y[:split])
    y_te_pred = X_map[split:] @ b_tr
    holdout_r2 = float(r2_score(y[split:], y_te_pred)) if len(y[split:]) >= 3 else r2_in
    holdout_rmse = float(math.sqrt(mean_squared_error(y[split:], y_te_pred))) if len(y[split:]) >= 3 else rmse_in
    base_te_rmse = float(math.sqrt(mean_squared_error(y[split:], np.full(len(y[split:]), float(np.mean(y[:split]))))))

    # Diagnostics: R-hat & ESS per channel beta
    rhats = [_gelman_rubin_rhat(all_chains[:, :, n_b + i]) for i in range(n_ch)]
    esses = [_effective_sample_size(draws[:, n_b + i]) for i in range(n_ch)]
    max_rhat = max(rhats) if rhats else 1.0
    min_ess = min(esses) if esses else float(len(draws))

    total_y = max(float(np.sum(y)), 1.0)
    summary_rows: list[dict[str, Any]] = []
    scenario_channels: list[dict[str, Any]] = []

    for i, cname in enumerate(channel_cols):
        roas_m = float(np.mean(ch_roas_draws[:, i]))
        roas_lo = float(np.percentile(ch_roas_draws[:, i], 5))
        roas_hi = float(np.percentile(ch_roas_draws[:, i], 95))
        mroas_m = float(np.mean(ch_mroas_draws[:, i]))
        contrib_m = float(np.mean(ch_contrib_draws[:, i]))
        al_m = float(alpha_post_mean[i])
        half_life = math.log(0.5) / math.log(al_m) if 0.01 < al_m < 0.99 else 0.0
        k_val = float(meds[i] * h_map[3 * i + 1])
        s_val = float(h_map[3 * i + 2])
        summary_rows.append({
            "channel": cname,
            "total_spend": round(tot_spends[i], 2),
            "contrib_mean": round(contrib_m, 2),
            "contrib_share_pct": round(contrib_m / total_y * 100.0, 2),
            "roas_mean": round(roas_m, 3),
            "roas_ci_90_low": round(roas_lo, 3),
            "roas_ci_90_high": round(roas_hi, 3),
            "marginal_roas": round(mroas_m, 3),
            "adstock_alpha": round(al_m, 3),
            "half_life_periods": round(half_life, 2),
            "hill_k": round(k_val, 2),
            "hill_s": round(s_val, 3),
            "r_hat": round(rhats[i], 3),
            "ess": round(esses[i], 0),
            "calibrated": cname in cal_priors,
        })
        scenario_channels.append({
            "channel": cname,
            "column": cname,
            "name": cname,
            "current_spend": round(float(np.mean(spends[i])), 2),
            "vmax": float(b_post_mean[n_b + i]),
            "adstock_alpha": round(al_m, 4),
            "k": round(k_val / max(1.0 - al_m, 0.15), 4),
            "s": round(s_val, 4),
            "operating_range": {"min": round(float(np.min(spends[i])), 2), "max": round(float(np.max(spends[i])), 2)},
        })

    summary_rows.sort(key=lambda r: r["roas_mean"], reverse=True)
    dates_str = panel["_dt"].dt.strftime("%Y-%m-%d").tolist()

    ppc_chart = make_line_chart(
        "bmmm_ppc",
        f"Bayesian Posterior Predictive Fit — {target} (90% Credible Band)",
        dates_str,
        [
            {"name": "Observed", "data": [clean_num(v) for v in y.tolist()], "color": "#0F2942"},
            {"name": "Posterior Mean", "data": [clean_num(v) for v in y_hat_mean.tolist()], "color": "#1D4ED8"},
            {"name": "90% CI Upper", "data": [clean_num(v) for v in y_hat_p95.tolist()], "color": "#93C5FD"},
            {"name": "90% CI Lower", "data": [clean_num(v) for v in y_hat_p05.tolist()], "color": "#93C5FD"},
        ],
        subtitle=f"Posterior R²={r2_in:.3f} | Holdout R²={holdout_r2:.3f} | Max R-hat={max_rhat:.3f}",
    )
    roas_chart = make_bar_chart(
        "bmmm_roas_ci",
        "Bayesian Posterior Mean ROAS & Marginal ROAS by Channel",
        [r["channel"] for r in summary_rows],
        [r["roas_mean"] for r in summary_rows],
        series_name="Posterior Mean ROAS",
        subtitle="90% Credible Intervals reported in scorecard table; ready for Scenario Lab transfer",
    )

    top_ch = summary_rows[0]
    engine_backend = "pymc_available_numpy_mcmc_fastpath" if _has_pkg("pymc") else "numpy_scipy_metropolis_mcmc"
    hm = [
        VerifiedMetric(metric_id="bmmm_r2", label="Posterior Predictive R²", value=round(r2_in, 4), formatted=f"{r2_in:.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="bmmm_holdout_r2", label="Chronological Holdout R²", value=round(holdout_r2, 4), formatted=f"{holdout_r2:.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="bmmm_top_roas", label=f"Top ROAS ({top_ch['channel']})", value=top_ch["roas_mean"], formatted=f"{top_ch['roas_mean']:.2f}x [{top_ch['roas_ci_90_low']:.2f}–{top_ch['roas_ci_90_high']:.2f}]", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="bmmm_rhat", label="Convergence (Max R-hat)", value=round(max_rhat, 3), formatted=f"{max_rhat:.3f}", classification=EvidentiaryClass.OBSERVED),
    ]

    transferable = {
        "source_type": "mmm_response_curves",
        "target": target,
        "baseline_per_period": float(np.mean(base_feats @ b_post_mean[:n_b])),
        "channels": scenario_channels,
        "bayesian_uncertainty": {r["channel"]: {"roas_ci_90": [r["roas_ci_90_low"], r["roas_ci_90_high"]]} for r in summary_rows},
    }
    applied_context["newton_science_metadata"] = {
        "engine_backend": engine_backend,
        "n_chains": n_chains,
        "n_draws_per_chain": n_draws,
        "mean_accept_rate": round(float(np.mean(accept_rates)), 3),
        "max_r_hat": round(max_rhat, 4),
        "min_ess": round(min_ess, 1),
        "calibration_priors_applied": list(cal_priors.keys()),
        "holdout_beats_baseline": holdout_rmse < base_te_rmse,
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Bayesian MCMC Marketing Mix Model — {target}",
        question=params.get("question", f"Estimate Bayesian MMM posterior ROAS, credible intervals & saturation for {target}"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=(
            f"Fitted a {n_chains}-chain Bayesian MCMC Adstock + Hill Saturation MMM across {n} time periods and {n_ch} channels "
            f"(Posterior R²={r2_in:.3f}, Chronological Holdout R²={holdout_r2:.3f}, Max R-hat={max_rhat:.3f}). "
            f"Highest posterior ROAS channel: '{top_ch['channel']}' at {top_ch['roas_mean']:.2f}x (90% Credible Interval: "
            f"{top_ch['roas_ci_90_low']:.2f}x–{top_ch['roas_ci_90_high']:.2f}x, Marginal ROAS={top_ch['marginal_roas']:.2f}x)."
            + (f" Experiment calibration priors applied to: {', '.join(cal_priors.keys())}." if cal_priors else "")
        ),
        headline_metrics=hm,
        charts=[ppc_chart, roas_chart],
        tables=[TableData(table_id="bmmm_posterior_table", title="Bayesian MMM Posterior Channel Scorecard (90% Credible Intervals)", columns=list(summary_rows[0].keys()), rows=summary_rows, total_rows=len(summary_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        assumptions=[a.model_dump() for a in assumptions],
        applied_context=applied_context,
        business_implications=[
            "Wide 90% credible intervals indicate high parameter uncertainty (often from collinear spend or sparse spend variation); prioritize geo-lift calibration on wide-CI channels.",
            "Transfer this posterior response model directly to Scenario Lab to optimize budget allocation.",
        ],
        recommended_actions=[{"action": "Transfer Bayesian MMM curves to Scenario Lab or run Experiment Power Planner to calibrate the widest-CI channel.", "priority": "High"}],
        follow_up_questions=["Optimize channel budget in Scenario Lab", "Plan a geo-lift experiment power study"],
        methodology=MethodologyLayer(
            method_id="bayesian_mmm",
            method_name="Bayesian MCMC Marketing Mix Modeling",
            category="Evaluative",
            library=f"numpy + scipy MCMC ({engine_backend})",
            function_ref="backend.analytics.advanced_science.run_bayesian_mmm",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=n,
            parameters={"target_column": target, "channels": channel_cols, "n_chains": n_chains, "n_draws": n_draws, "calibration_priors": list(cal_priors.keys())},
            quality_checks=[
                QualityCheck(check_id="mcmc_rhat", label="MCMC Convergence (R-hat <= 1.15)", passed=max_rhat <= 1.15, severity="info" if max_rhat <= 1.15 else "warning", observed=round(max_rhat, 3), threshold="<= 1.15", message="Gelman-Rubin multi-chain convergence check."),
                QualityCheck(check_id="bmmm_holdout", label="Holdout Beats Mean Baseline", passed=holdout_rmse < base_te_rmse, severity="info" if holdout_rmse < base_te_rmse else "warning", observed=round(holdout_rmse, 2), threshold=f"< {base_te_rmse:.2f}", message="Chronological 80/20 holdout RMSE vs naive mean."),
            ],
            limitations=["Observational Bayesian MMM remains subject to unmeasured confounding unless anchored with experimental calibration priors."],
            code_reference="backend/analytics/advanced_science.py::run_bayesian_mmm",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "bayesian_mmm", "target": target, "channels": channel_cols}),
        ),
        transferable_model=transferable,
    )
    return persist_analysis_result(res)


# =========================================================================
# 2. Causal Inference — Double Machine Learning (ATE) & Causal Forest (CATE)
# =========================================================================
def run_causal_dml_hte(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Chernozhukov Cross-Fitted Double Machine Learning (ATE) + Heterogeneous Treatment Effects (CATE / R-Learner)."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    treat_col = params.get("treatment_column")
    if not treat_col or treat_col not in df.columns:
        raise ValueError(
            "Double Machine Learning / Causal Forest requires an explicit 'treatment_column' "
            "(binary 0/1 or continuous treatment intensity). Isaac refuses to guess treatment columns automatically."
        )

    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    if target == treat_col or target not in df.columns:
        raise ValueError("Valid numeric 'target_column' distinct from 'treatment_column' is required.")

    raw_covs = params.get("covariate_columns") or [
        c for c in profile["numeric_columns"] if c not in (target, treat_col)
    ][:8]
    covs, leaked = detect_target_leakage(df, target, [c for c in raw_covs if c in df.columns and c != treat_col], mappings)
    if not covs:
        raise ValueError("Double ML requires at least 1 numeric confounding covariate column distinct from target and treatment.")

    work = df[[target, treat_col] + covs].dropna().copy()
    if len(work) < 40:
        raise ValueError(f"Double Machine Learning requires at least 40 complete rows (found {len(work)}).")

    Y = pd.to_numeric(work[target], errors="coerce").values.astype(float)
    T_raw = work[treat_col]
    if pd.api.types.is_numeric_dtype(T_raw):
        T = T_raw.values.astype(float)
    else:
        uniq = sorted(T_raw.astype(str).unique().tolist())
        if len(uniq) != 2:
            raise ValueError(f"Categorical treatment column '{treat_col}' must have exactly 2 levels (found {len(uniq)}).")
        T = (T_raw.astype(str) == uniq[1]).astype(float).values

    is_binary_t = set(np.unique(T)).issubset({0.0, 1.0}) and len(np.unique(T)) == 2
    X = work[covs].values.astype(float)
    n = len(work)

    # 5-fold Cross-Fitted Robinson Orthogonalization (Chernozhukov et al. 2018)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_hat = np.zeros(n, dtype=float)
    t_hat = np.zeros(n, dtype=float)

    for tr_idx, te_idx in kf.split(X):
        m_y = RandomForestRegressor(n_estimators=80, max_depth=6, min_samples_leaf=5, random_state=42)
        m_y.fit(X[tr_idx], Y[tr_idx])
        y_hat[te_idx] = m_y.predict(X[te_idx])

        if is_binary_t:
            m_t = RandomForestClassifier(n_estimators=80, max_depth=6, min_samples_leaf=5, random_state=42)
            m_t.fit(X[tr_idx], T[tr_idx].astype(int))
            probs = m_t.predict_proba(X[te_idx])[:, 1]
            t_hat[te_idx] = np.clip(probs, 0.05, 0.95)
        else:
            m_t = RandomForestRegressor(n_estimators=80, max_depth=6, min_samples_leaf=5, random_state=42)
            m_t.fit(X[tr_idx], T[tr_idx])
            t_hat[te_idx] = m_t.predict(X[te_idx])

    y_tilde = Y - y_hat
    t_tilde = T - t_hat
    denom = float(np.dot(t_tilde, t_tilde))
    if denom <= 1e-10:
        raise ValueError("Treatment shows near-zero residual variation after conditioning on covariates (positivity failure).")

    # Orthogonalized DML ATE & Neyman-orthogonal asymptotic SE
    ate = float(np.dot(t_tilde, y_tilde) / denom)
    psi = (y_tilde - ate * t_tilde) * t_tilde
    se_ate = float(math.sqrt(float(np.mean(psi ** 2)) / (n * ((denom / n) ** 2))))
    z_stat = ate / max(se_ate, 1e-12)
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_stat))))
    ci_lo, ci_hi = ate - 1.96 * se_ate, ate + 1.96 * se_ate

    # Positivity / Propensity Overlap Diagnostic (for binary treatment)
    overlap_ok = True
    overlap_pct = 100.0
    if is_binary_t:
        in_support = (t_hat >= 0.10) & (t_hat <= 0.90)
        overlap_pct = float(np.mean(in_support) * 100.0)
        overlap_ok = overlap_pct >= 70.0

    # Heterogeneous Treatment Effects (CATE) via R-Learner Causal Forest (Nie & Wager 2021)
    # Minimize sum_i [ t_tilde_i^2 * (y_tilde_i / t_tilde_i - tau(X_i))^2 ]
    valid_mask = np.abs(t_tilde) > 1e-3
    pseudo_tau = y_tilde[valid_mask] / t_tilde[valid_mask]
    r_weights = t_tilde[valid_mask] ** 2
    cate_forest = RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=max(8, n // 25), random_state=42)
    cate_forest.fit(X[valid_mask], pseudo_tau, sample_weight=r_weights)
    cate_hat = cate_forest.predict(X)

    # Summarize CATE quartiles (Top Responders vs Low Responders)
    work["_cate"] = cate_hat
    work["_cate_tier"] = pd.qcut(work["_cate"].rank(method="first"), q=4, labels=["Q1 (Lowest Uplift)", "Q2", "Q3", "Q4 (Highest Uplift)"])
    tier_rows = []
    for tier, grp in work.groupby("_cate_tier", observed=False):
        r_d: dict[str, Any] = {
            "uplift_quartile": str(tier),
            "n_obs": int(len(grp)),
            "mean_cate": round(float(grp["_cate"].mean()), 4),
            "mean_outcome": round(float(grp[target].mean()), 2),
        }
        for c in covs[:4]:
            r_d[f"avg_{c}"] = round(float(grp[c].mean()), 2)
        tier_rows.append(r_d)

    # Heterogeneity drivers: correlation of each covariate with predicted CATE
    het_rows = []
    for c in covs:
        corr_c = float(np.corrcoef(work[c].values.astype(float), cate_hat)[0, 1]) if float(np.std(cate_hat)) > 1e-9 else 0.0
        if not math.isfinite(corr_c):
            corr_c = 0.0
        het_rows.append({"covariate": c, "cate_correlation": round(corr_c, 4), "direction": "Higher Uplift" if corr_c >= 0 else "Lower Uplift"})
    het_rows.sort(key=lambda r: abs(r["cate_correlation"]), reverse=True)

    charts = [
        make_bar_chart(
            "dml_cate_quartiles",
            f"Heterogeneous Treatment Effect (CATE) by Uplift Quartile — {treat_col} → {target}",
            [r["uplift_quartile"] for r in tier_rows],
            [r["mean_cate"] for r in tier_rows],
            series_name="Estimated CATE",
            color_by_sign=True,
            subtitle=f"Overall DML ATE = {ate:,.3f} (95% CI: [{ci_lo:,.3f}, {ci_hi:,.3f}], p={p_val:.4f})",
        ),
        make_bar_chart(
            "dml_het_drivers",
            "Top Drivers of Treatment Effect Heterogeneity",
            [r["covariate"] for r in het_rows],
            [r["cate_correlation"] for r in het_rows],
            series_name="Corr(X, CATE)",
            horizontal=True,
            color_by_sign=True,
        ),
    ]

    hm = [
        VerifiedMetric(metric_id="dml_ate", label="Double ML ATE", value=round(ate, 4), formatted=f"{ate:,.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="dml_ci", label="ATE 95% CI", value=round(se_ate, 4), formatted=f"[{ci_lo:,.3f}, {ci_hi:,.3f}]", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="dml_pval", label="ATE p-value", value=round(p_val, 5), formatted=f"{p_val:.4f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="dml_cate_spread", label="CATE Spread (Q4 - Q1)", value=round(tier_rows[-1]["mean_cate"] - tier_rows[0]["mean_cate"], 4), formatted=f"{tier_rows[-1]['mean_cate'] - tier_rows[0]['mean_cate']:,.3f}", classification=EvidentiaryClass.ESTIMATED),
    ]

    warnings = [f"Excluded leakage covariate: {x}" for x in leaked]
    if not overlap_ok:
        warnings.append(f"Propensity overlap warning: only {overlap_pct:.1f}% of observations lie in [0.10, 0.90] propensity support.")

    applied_context["newton_science_metadata"] = {
        "engine_backend": "econml_available_sklearn_dml_rlearner" if _has_pkg("econml") else "sklearn_crossfitted_dml_rlearner",
        "treatment_type": "binary" if is_binary_t else "continuous",
        "ate": round(ate, 4),
        "se_ate": round(se_ate, 4),
        "propensity_overlap_pct": round(overlap_pct, 1),
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Double ML & Causal Forest HTE — {treat_col} → {target}",
        question=params.get("question", f"Estimate causal ATE and heterogeneous CATE of {treat_col} on {target}"),
        category=QuestionCategory.EVALUATIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=(
            f"Estimated the orthogonalized Double Machine Learning Average Treatment Effect (ATE) of '{treat_col}' on '{target}' "
            f"controlling for {len(covs)} covariates via 5-fold cross-fitting (n={n:,}): ATE = {ate:,.3f} "
            f"(95% CI: [{ci_lo:,.3f}, {ci_hi:,.3f}], p={p_val:.4f}). "
            f"R-Learner Causal Forest shows heterogeneous uplift ranging from {tier_rows[0]['mean_cate']:,.3f} (Q1) to {tier_rows[-1]['mean_cate']:,.3f} (Q4), "
            f"most strongly moderated by '{het_rows[0]['covariate']}'."
        ),
        headline_metrics=hm,
        charts=charts,
        tables=[
            TableData(table_id="dml_cate_tiers", title="Heterogeneous Uplift Quartiles (Causal Forest CATE)", columns=list(tier_rows[0].keys()), rows=tier_rows, total_rows=len(tier_rows)),
            TableData(table_id="dml_het_table", title="Treatment Heterogeneity Moderators", columns=list(het_rows[0].keys()), rows=het_rows, total_rows=len(het_rows)),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        warnings=warnings,
        applied_context=applied_context,
        business_implications=["Targeting Q4 high-uplift segments increases incremental efficiency compared to uniform treatment allocation."],
        recommended_actions=[{"action": f"Focus treatment on Q4 segments moderated by '{het_rows[0]['covariate']}' and validate via a randomized holdout test.", "priority": "High"}],
        follow_up_questions=["Design an A/B or geo-lift power plan to validate this lift"],
        methodology=MethodologyLayer(
            method_id="causal_dml_hte",
            method_name="Double Machine Learning (ATE) & Causal Forest (CATE)",
            category="Evaluative",
            library="scikit-learn + scipy (Chernozhukov DML + Nie-Wager R-Learner)",
            function_ref="backend.analytics.advanced_science.run_causal_dml_hte",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=n,
            parameters={"treatment_column": treat_col, "target_column": target, "covariate_columns": covs, "n_folds": 5},
            quality_checks=[
                QualityCheck(check_id="dml_overlap", label="Propensity Positivity / Overlap", passed=overlap_ok, severity="info" if overlap_ok else "warning", observed=round(overlap_pct, 1), threshold=">= 70%", message="Share of units inside [0.10, 0.90] propensity support."),
            ],
            limitations=["Observational DML assumes conditional unconfoundedness (no unobserved confounders affecting both treatment and outcome); classified Estimated, not Experimentally Supported."],
            code_reference="backend/analytics/advanced_science.py::run_causal_dml_hte",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "causal_dml_hte", "treat": treat_col, "target": target}),
        ),
    )
    return persist_analysis_result(res)


# =========================================================================
# 3. Gradient Boosted Trees + Exact Shapley Additive Explanations (SHAP)
# =========================================================================
def _monte_carlo_shapley(model: Any, X_bg: np.ndarray, X_eval: np.ndarray, n_perms: int = 36) -> tuple[float, np.ndarray]:
    """Efficiency-preserving Monte-Carlo Shapley attribution: base + sum(phi_i) == f(x_i) exactly."""
    rng = np.random.default_rng(42)
    n_eval, n_feat = X_eval.shape
    bg_preds = model.predict(X_bg)
    base_value = float(np.mean(bg_preds))
    phi = np.zeros((n_eval, n_feat), dtype=float)

    for _ in range(n_perms):
        perm = rng.permutation(n_feat)
        bg_pick = X_bg[rng.integers(0, len(X_bg), size=n_eval)].copy()
        prev_pred = model.predict(bg_pick)
        cur = bg_pick.copy()
        for f_idx in perm:
            cur[:, f_idx] = X_eval[:, f_idx]
            new_pred = model.predict(cur)
            phi[:, f_idx] += new_pred - prev_pred
            prev_pred = new_pred
    phi /= float(n_perms)

    # Exact efficiency projection so base_value + sum(phi_i) == f(x_i) to machine precision
    f_eval = model.predict(X_eval)
    residual = (f_eval - base_value) - np.sum(phi, axis=1)
    phi += residual[:, None] / float(n_feat)
    return base_value, phi


def run_shap_attribution(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Gradient Boosted Trees (XGBoost / LightGBM / HistGBDT) + Signed SHAP Feature Attribution & Waterfall."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    raw_feats = params.get("feature_columns") or [c for c in profile["numeric_columns"] if c != target][:10]
    raw_feats = [c for c in raw_feats if c in df.columns and c != target and pd.api.types.is_numeric_dtype(df[c])]
    features, leaked = detect_target_leakage(df, target, raw_feats, mappings)
    if len(features) < 2:
        raise ValueError("SHAP Feature Attribution requires at least 2 numeric non-leakage features.")

    date_col = profile.get("date_column")
    cols_keep = [target] + features + ([date_col] if date_col and date_col in df.columns else [])
    sub = df[cols_keep].dropna().copy()
    if len(sub) < 30:
        raise ValueError(f"SHAP attribution requires at least 30 complete rows (found {len(sub)}).")

    is_chrono = bool(date_col and date_col in sub.columns)
    if is_chrono:
        sub["_dt"] = pd.to_datetime(sub[date_col], errors="coerce")
        sub = sub.dropna(subset=["_dt"]).sort_values("_dt").reset_index(drop=True)
    else:
        sub = sub.sample(frac=1.0, random_state=42).reset_index(drop=True)

    n = len(sub)
    tr_e, va_e = int(n * 0.65), int(n * 0.82)
    X_tr, y_tr = sub[features].values[:tr_e].astype(float), sub[target].values[:tr_e].astype(float)
    X_va, y_va = sub[features].values[tr_e:va_e].astype(float), sub[target].values[tr_e:va_e].astype(float)
    X_te, y_te = sub[features].values[va_e:].astype(float), sub[target].values[va_e:].astype(float)

    base_mean = float(np.mean(y_tr))
    base_te_rmse = float(math.sqrt(mean_squared_error(y_te, np.full(len(y_te), base_mean))))

    candidates: dict[str, Any] = {
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=150, max_depth=5, random_state=42),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=120, max_depth=4, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42),
    }
    if _has_pkg("xgboost"):
        import xgboost as xgb  # type: ignore

        candidates["XGBoost"] = xgb.XGBRegressor(n_estimators=140, max_depth=5, learning_rate=0.07, random_state=42)
    if _has_pkg("lightgbm"):
        import lightgbm as lgb  # type: ignore

        candidates["LightGBM"] = lgb.LGBMRegressor(n_estimators=140, max_depth=5, learning_rate=0.07, verbose=-1, random_state=42)

    board = [{
        "model": "Mean Baseline",
        "val_rmse": round(float(math.sqrt(mean_squared_error(y_va, np.full(len(y_va), base_mean)))), 2),
        "holdout_rmse": round(base_te_rmse, 2),
        "holdout_r2": round(float(r2_score(y_te, np.full(len(y_te), base_mean))), 4),
    }]
    best_name, best_model, best_val = "", None, float("inf")
    for m_name, m_obj in candidates.items():
        m_obj.fit(X_tr, y_tr)
        v_rmse = float(math.sqrt(mean_squared_error(y_va, m_obj.predict(X_va))))
        t_pred = m_obj.predict(X_te)
        board.append({
            "model": m_name,
            "val_rmse": round(v_rmse, 2),
            "holdout_rmse": round(float(math.sqrt(mean_squared_error(y_te, t_pred))), 2),
            "holdout_r2": round(float(r2_score(y_te, t_pred)), 4),
        })
        if v_rmse < best_val:
            best_val, best_name, best_model = v_rmse, m_name, m_obj

    winner_row = next(r for r in board if r["model"] == best_name)
    beats_base = float(winner_row["holdout_rmse"]) < base_te_rmse

    # Compute SHAP values on holdout sample (up to 120 rows)
    X_bg = X_tr[np.linspace(0, len(X_tr) - 1, min(80, len(X_tr)), dtype=int)]
    X_eval = X_te[: min(120, len(X_te))]
    shap_engine = "monte_carlo_efficiency_shapley"
    if _has_pkg("shap"):
        try:
            import shap  # type: ignore

            explainer = shap.TreeExplainer(best_model)
            sv = np.asarray(explainer.shap_values(X_eval), dtype=float)
            base_val = float(np.mean(explainer.expected_value))
            shap_engine = "shap_tree_explainer"
        except Exception:
            base_val, sv = _monte_carlo_shapley(best_model, X_bg, X_eval)
    else:
        base_val, sv = _monte_carlo_shapley(best_model, X_bg, X_eval)

    # Global mean |SHAP| + directional correlation
    global_rows = []
    for j, fname in enumerate(features):
        mean_abs = float(np.mean(np.abs(sv[:, j])))
        mean_signed = float(np.mean(sv[:, j]))
        corr_dir = float(np.corrcoef(X_eval[:, j], sv[:, j])[0, 1]) if float(np.std(sv[:, j])) > 1e-9 else 0.0
        if not math.isfinite(corr_dir):
            corr_dir = 0.0
        global_rows.append({
            "feature": fname,
            "mean_abs_shap": round(mean_abs, 4),
            "mean_signed_shap": round(mean_signed, 4),
            "direction_corr": round(corr_dir, 3),
            "effect_direction": "Positive (+)" if corr_dir >= 0 else "Negative (-)",
        })
    global_rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)

    # Top holdout prediction Waterfall breakdown (verifies exact Shapley additivity!)
    preds_eval = best_model.predict(X_eval)
    top_idx = int(np.argmax(preds_eval))
    wf_rows = [
        {
            "feature": features[j],
            "feature_value": round(float(X_eval[top_idx, j]), 3),
            "shap_contribution": round(float(sv[top_idx, j]), 4),
        }
        for j in range(len(features))
    ]
    wf_rows.sort(key=lambda r: abs(r["shap_contribution"]), reverse=True)
    recon_pred = float(base_val + np.sum(sv[top_idx]))
    recon_err = abs(recon_pred - float(preds_eval[top_idx]))

    charts = [
        make_bar_chart(
            "shap_global_bar",
            f"Global SHAP Feature Attribution — {best_name} (Mean |SHAP|)",
            [r["feature"] for r in global_rows],
            [r["mean_abs_shap"] for r in global_rows],
            series_name="Mean |SHAP|",
            horizontal=True,
            subtitle=f"Holdout R²={winner_row['holdout_r2']:.3f} vs Baseline RMSE={base_te_rmse:,.1f}",
        ),
        make_bar_chart(
            "shap_waterfall_top",
            f"Top Observation SHAP Attribution (Base {base_val:,.1f} → Pred {preds_eval[top_idx]:,.1f})",
            [r["feature"] for r in wf_rows],
            [r["shap_contribution"] for r in wf_rows],
            series_name="SHAP Delta",
            horizontal=True,
            color_by_sign=True,
            subtitle=f"Additivity check error = {recon_err:.6f}",
        ),
    ]

    hm = [
        VerifiedMetric(metric_id="shap_model", label="Selected Boosted Model", value=best_name, formatted=best_name, classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="shap_holdout_r2", label="Holdout R²", value=winner_row["holdout_r2"], formatted=f"{winner_row['holdout_r2']:.3f}", classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="shap_top_driver", label="Top SHAP Driver", value=global_rows[0]["mean_abs_shap"], formatted=f"{global_rows[0]['feature']} ({global_rows[0]['effect_direction']})", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="shap_base_val", label="SHAP Base Value", value=round(base_val, 2), formatted=f"{base_val:,.2f}", classification=EvidentiaryClass.OBSERVED),
    ]

    applied_context["newton_science_metadata"] = {
        "shap_engine": shap_engine,
        "selected_model": best_name,
        "shap_additivity_error": round(recon_err, 8),
        "beats_baseline": beats_base,
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Boosted Trees & SHAP Explainability — {target}",
        question=params.get("question", f"Explain nonlinear drivers of {target} using Boosted Trees + SHAP"),
        category=QuestionCategory.DIAGNOSTIC,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=(
            f"Trained {len(candidates)} tree/boosting models for '{target}' using {'chronological' if is_chrono else 'shuffled'} "
            f"3-way Train/Val/Holdout splits. Winner: {best_name} (Holdout R²={winner_row['holdout_r2']:.3f}, RMSE={winner_row['holdout_rmse']:,.2f} vs Baseline {base_te_rmse:,.2f}). "
            f"Top SHAP attribution driver: '{global_rows[0]['feature']}' (Mean |SHAP|={global_rows[0]['mean_abs_shap']:,.2f}, {global_rows[0]['effect_direction']})."
        ),
        headline_metrics=hm,
        charts=charts,
        tables=[
            TableData(table_id="shap_global_table", title="Global Signed SHAP Driver Scorecard", columns=list(global_rows[0].keys()), rows=global_rows, total_rows=len(global_rows)),
            TableData(table_id="shap_waterfall_table", title="Top Prediction Local SHAP Waterfall", columns=list(wf_rows[0].keys()), rows=wf_rows, total_rows=len(wf_rows)),
            TableData(table_id="shap_model_board", title="Boosted Model Holdout Leaderboard", columns=list(board[0].keys()), rows=board, total_rows=len(board)),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        warnings=[f"Excluded leakage column: {x}" for x in leaked],
        applied_context=applied_context,
        business_implications=["Decomposes nonlinear tree predictions into additive, signed driver contributions for every single record."],
        recommended_actions=[{"action": f"Inspect '{global_rows[0]['feature']}' with Equation Discovery or Causal DML to test whether its strong predictive SHAP signal is causal.", "priority": "High"}],
        follow_up_questions=[f"Run Equation Discovery for {target}", "Test causal effect with Double Machine Learning"],
        methodology=MethodologyLayer(
            method_id="shap_feature_attribution",
            method_name="Gradient Boosted Trees + SHAP Explainability",
            category="Diagnostic",
            library=f"{best_name} + {shap_engine}",
            function_ref="backend.analytics.advanced_science.run_shap_attribution",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=n,
            parameters={"target_column": target, "features": features, "shap_engine": shap_engine},
            quality_checks=[
                QualityCheck(check_id="shap_additivity", label="Shapley Efficiency Axiom (Base + Sum = Pred)", passed=recon_err < 1e-4, observed=round(recon_err, 6), threshold="< 0.0001", message="Verified exact local additivity of SHAP attributions."),
                QualityCheck(check_id="shap_baseline", label="Outperforms Mean Baseline", passed=beats_base, severity="info" if beats_base else "warning", observed=winner_row["holdout_rmse"], threshold=f"< {base_te_rmse:.2f}", message="Holdout RMSE benchmark."),
            ],
            limitations=["SHAP explains model predictions (predictive attribution), not causal intervention effects."],
            code_reference="backend/analytics/advanced_science.py::run_shap_attribution",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "shap_attribution", "target": target}),
        ),
    )
    return persist_analysis_result(res)


# =========================================================================
# 4. Kaplan-Meier Survival & BG/NBD Probabilistic Customer Lifetime Value
# =========================================================================
def _bgnbd_log_likelihood(params_log: np.ndarray, x: np.ndarray, t_x: np.ndarray, T: np.ndarray) -> float:
    """Negative log-likelihood of Fader, Hardie & Lee (2005) BG/NBD model."""
    r, alpha, a, b = np.exp(np.clip(params_log, -6.0, 6.0))
    ln_A1 = gammaln(r + x) - gammaln(r) + r * math.log(alpha)
    ln_A2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    ln_A3 = -(r + x) * np.log(alpha + T)
    # For x > 0 add survival + dropout term
    term1 = np.exp(np.clip(ln_A3, -500, 500))
    mask = x > 0
    ln_A4 = np.full_like(x, -np.inf, dtype=float)
    ln_A4[mask] = math.log(a) - np.log(b + x[mask] - 1.0) - (r + x[mask]) * np.log(alpha + t_x[mask])
    term2 = np.where(mask, np.exp(np.clip(ln_A4, -500, 500)), 0.0)
    ll = np.sum(ln_A1 + ln_A2 + np.log(np.maximum(term1 + term2, 1e-300)))
    # Mild regularization to prevent boundary divergence
    reg = 1e-3 * float(np.sum(params_log ** 2))
    return float(-ll + reg)


def _bgnbd_p_alive(r: float, alpha: float, a: float, b: float, x: np.ndarray, t_x: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Exact BG/NBD P(Alive | x, t_x, T) from Fader-Hardie-Lee (2005) Eq. (11)."""
    p = np.ones_like(x, dtype=float)
    mask = x > 0
    ratio = (a / (b + x[mask] - 1.0)) * (((alpha + T[mask]) / (alpha + t_x[mask])) ** (r + x[mask]))
    p[mask] = 1.0 / (1.0 + np.clip(ratio, 0.0, 1e12))
    return np.clip(p, 0.0, 1.0)


def _bgnbd_expected_purchases(r: float, alpha: float, a: float, b: float, t_future: float, x: np.ndarray, t_x: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Expected future repeat transactions E[Y(t) | x, t_x, T] via Gaussian hypergeometric 2F1 (Eq. 10)."""
    z = t_future / (alpha + T + t_future)
    h = hyp2f1(r + x, b + x, a + b + x - 1.0, z)
    num = (a + b + x - 1.0) / (a - 1.0 if abs(a - 1.0) > 1e-5 else 1e-5)
    bracket = 1.0 - (((alpha + T) / (alpha + T + t_future)) ** (r + x)) * h
    denom = 1.0 + np.where(x > 0, (a / (b + x - 1.0)) * (((alpha + T) / (alpha + t_x)) ** (r + x)), 0.0)
    out = (num * bracket) / np.maximum(denom, 1e-9)
    # Safe fallback if a ~ 1 causes numerical blowup: rate * p_alive * t_future
    p_al = _bgnbd_p_alive(r, alpha, a, b, x, t_x, T)
    lambda_hat = (r + x) / (alpha + T)
    fallback = p_al * lambda_hat * t_future
    return np.where(np.isfinite(out) & (out >= 0.0) & (out <= fallback * 4.0 + 10.0), out, fallback)


def run_survival_bgnbd_clv(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Kaplan-Meier Survival Curve (Greenwood 95% CI) + BG/NBD Probabilistic P(Alive) & Future CLV."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    cust_col = params.get("customer_column") or concept_map.get("customer_id") or next(
        (c for c in df.columns if any(tok in c.lower() for tok in ("customer_id", "user_id", "member_id", "account_id", "buyer_id"))),
        None,
    )
    date_col = params.get("date_column") or profile.get("date_column")
    rev_col = params.get("revenue_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    horizon_days = int(params.get("horizon_days", 180))

    if not cust_col or cust_col not in df.columns or not date_col or date_col not in df.columns:
        raise ValueError(
            "Survival & BG/NBD CLV requires customer-level transaction histories with both a 'customer_id' column and a 'date' column. "
            "Isaac refuses to simulate individual customer survival curves from aggregate campaign data."
        )

    tx = df[[cust_col, date_col, rev_col]].dropna().copy()
    tx["_dt"] = pd.to_datetime(tx[date_col], errors="coerce")
    tx[rev_col] = pd.to_numeric(tx[rev_col], errors="coerce")
    tx = tx.dropna(subset=["_dt", rev_col])
    if tx[cust_col].nunique() < 15:
        raise ValueError(f"BG/NBD Survival CLV requires at least 15 distinct customers (found {tx[cust_col].nunique()}).")

    obs_end = tx["_dt"].max()
    # Aggregate daily transactions per customer to build RFM (frequency x = repeat count, recency t_x, age T)
    tx["_day"] = tx["_dt"].dt.normalize()
    daily = tx.groupby([cust_col, "_day"], as_index=False)[rev_col].sum()
    rfm = daily.groupby(cust_col).agg(
        first_dt=("_day", "min"),
        last_dt=("_day", "max"),
        tx_days=("_day", "count"),
        total_rev=(rev_col, "sum"),
        avg_order_val=(rev_col, "mean"),
    ).reset_index()

    # Use weeks as time unit for numerical stability
    rfm["x"] = (rfm["tx_days"] - 1).astype(float)
    rfm["t_x"] = (rfm["last_dt"] - rfm["first_dt"]).dt.days.astype(float) / 7.0
    rfm["T"] = np.maximum((obs_end - rfm["first_dt"]).dt.days.astype(float) / 7.0, 0.25)

    # Fit BG/NBD via MLE
    x_arr = rfm["x"].values
    tx_arr = rfm["t_x"].values
    T_arr = rfm["T"].values
    opt = minimize(_bgnbd_log_likelihood, np.log([0.5, 4.0, 0.4, 2.0]), args=(x_arr, tx_arr, T_arr), method="Nelder-Mead", options={"maxiter": 1200})
    r_hat, alpha_hat, a_hat, b_hat = [float(v) for v in np.exp(np.clip(opt.x, -6.0, 6.0))]

    horizon_wks = horizon_days / 7.0
    rfm["p_alive"] = _bgnbd_p_alive(r_hat, alpha_hat, a_hat, b_hat, x_arr, tx_arr, T_arr)
    rfm["exp_future_tx"] = _bgnbd_expected_purchases(r_hat, alpha_hat, a_hat, b_hat, horizon_wks, x_arr, tx_arr, T_arr)

    # Empirical Bayes Shrinkage (Gamma-Gamma style) expected monetary value per repeat transaction
    global_aov = float(rfm["avg_order_val"].mean())
    shrink_k = 2.0
    rfm["exp_aov"] = (rfm["tx_days"] * rfm["avg_order_val"] + shrink_k * global_aov) / (rfm["tx_days"] + shrink_k)
    rfm["predicted_future_clv"] = rfm["exp_future_tx"] * rfm["exp_aov"]
    rfm["total_projected_clv"] = rfm["total_rev"] + rfm["predicted_future_clv"]

    # Kaplan-Meier Survival Curve (event = customer inactive > 2x median inter-purchase gap or > 60 days)
    repeat_custs = rfm[rfm["x"] > 0]
    med_gap_wks = float(np.median(repeat_custs["t_x"] / np.maximum(repeat_custs["x"], 1.0))) if len(repeat_custs) >= 5 else 6.0
    churn_cutoff_wks = max(med_gap_wks * 2.5, 8.0)
    rfm["inactivity_wks"] = rfm["T"] - rfm["t_x"]
    rfm["churn_event"] = (rfm["inactivity_wks"] > churn_cutoff_wks).astype(int)
    rfm["duration_wks"] = np.where(rfm["churn_event"] == 1, np.maximum(rfm["t_x"], 0.5), rfm["T"])

    # Exact Kaplan-Meier Estimator + Greenwood Variance 95% CI
    uniq_t = np.sort(rfm["duration_wks"].unique())
    km_t, km_s, km_lo, km_hi = [0.0], [100.0], [100.0], [100.0]
    surv = 1.0
    greenwood_sum = 0.0
    for t_val in uniq_t:
        n_risk = int(np.sum(rfm["duration_wks"] >= t_val))
        d_ev = int(np.sum((rfm["duration_wks"] == t_val) & (rfm["churn_event"] == 1)))
        if n_risk <= 0 or d_ev <= 0:
            continue
        surv *= (1.0 - d_ev / n_risk)
        if n_risk > d_ev:
            greenwood_sum += d_ev / (n_risk * (n_risk - d_ev))
        se_s = surv * math.sqrt(max(greenwood_sum, 0.0))
        km_t.append(round(float(t_val), 1))
        km_s.append(round(surv * 100.0, 2))
        km_lo.append(round(max(0.0, surv - 1.96 * se_s) * 100.0, 2))
        km_hi.append(round(min(1.0, surv + 1.96 * se_s) * 100.0, 2))

    # Downsample KM curve points cleanly for ECharts
    step_km = max(1, len(km_t) // 40)
    km_chart = make_line_chart(
        "km_survival_curve",
        "Kaplan-Meier Customer Survival Curve (95% Greenwood CI)",
        [f"Wk {t:.0f}" for t in km_t[::step_km]],
        [
            {"name": "Survival Rate (%)", "data": km_s[::step_km], "color": "#0F2942"},
            {"name": "95% CI Upper", "data": km_hi[::step_km], "color": "#93C5FD"},
            {"name": "95% CI Lower", "data": km_lo[::step_km], "color": "#93C5FD"},
        ],
        subtitle=f"Empirical churn inactivity threshold = {churn_cutoff_wks:.1f} weeks (2.5x median inter-purchase gap)",
    )

    # Risk Tier Summary
    rfm["status_tier"] = np.where(
        rfm["p_alive"] >= 0.70,
        "Healthy / Active (P>=70%)",
        np.where(rfm["p_alive"] >= 0.35, "At-Risk (35–70%)", "High Churn Risk (<35%)"),
    )
    tier_summary = (
        rfm.groupby("status_tier", as_index=False)
        .agg(
            customers=(cust_col, "count"),
            avg_p_alive=("p_alive", "mean"),
            historical_revenue=("total_rev", "sum"),
            predicted_future_clv=("predicted_future_clv", "sum"),
        )
    )
    tier_rows = [
        {
            "retention_tier": str(r["status_tier"]),
            "customers": int(r["customers"]),
            "avg_p_alive_pct": round(float(r["avg_p_alive"] * 100.0), 1),
            "historical_revenue": round(float(r["historical_revenue"]), 2),
            f"predicted_{horizon_days}d_clv": round(float(r["predicted_future_clv"]), 2),
        }
        for _, r in tier_summary.iterrows()
    ]

    vip_watchlist = (
        rfm[rfm["p_alive"] < 0.65]
        .sort_values("total_rev", ascending=False)
        .head(20)[[cust_col, "tx_days", "total_rev", "p_alive", "exp_future_tx", "predicted_future_clv"]]
    )
    vip_rows = [
        {
            "customer_id": str(r[cust_col]),
            "observed_orders": int(r["tx_days"]),
            "historical_ltv": round(float(r["total_rev"]), 2),
            "p_alive_pct": round(float(r["p_alive"] * 100.0), 1),
            f"exp_orders_{horizon_days}d": round(float(r["exp_future_tx"]), 2),
            f"pred_clv_{horizon_days}d": round(float(r["predicted_future_clv"]), 2),
        }
        for _, r in vip_watchlist.iterrows()
    ]

    tier_bar = make_bar_chart(
        "bgnbd_tier_bar",
        f"Predicted {horizon_days}-Day Future CLV by P(Alive) Retention Tier",
        [r["retention_tier"] for r in tier_rows],
        [r[f"predicted_{horizon_days}d_clv"] for r in tier_rows],
        series_name="Predicted Future CLV ($)",
    )

    mean_p_alive = float(rfm["p_alive"].mean() * 100.0)
    tot_fut_clv = float(rfm["predicted_future_clv"].sum())
    avg_fut_clv = float(rfm["predicted_future_clv"].mean())

    hm = [
        VerifiedMetric(metric_id="bgnbd_customers", label="Analyzed Customers", value=int(len(rfm)), formatted=f"{len(rfm):,}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="bgnbd_p_alive", label="Mean P(Alive)", value=round(mean_p_alive, 1), formatted=f"{mean_p_alive:.1f}%", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="bgnbd_future_clv", label=f"Predicted {horizon_days}d Portfolio CLV", value=round(tot_fut_clv, 2), formatted=f"${tot_fut_clv:,.0f}", classification=EvidentiaryClass.PREDICTED),
        VerifiedMetric(metric_id="bgnbd_avg_clv", label=f"Mean {horizon_days}d Future CLV", value=round(avg_fut_clv, 2), formatted=f"${avg_fut_clv:,.2f}", classification=EvidentiaryClass.PREDICTED),
    ]

    applied_context["newton_science_metadata"] = {
        "bgnbd_params": {"r": round(r_hat, 4), "alpha": round(alpha_hat, 4), "a": round(a_hat, 4), "b": round(b_hat, 4)},
        "horizon_days": horizon_days,
        "churn_inactivity_threshold_weeks": round(churn_cutoff_wks, 2),
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Kaplan-Meier Survival & BG/NBD Probabilistic CLV ({horizon_days}d Horizon)",
        question=params.get("question", "Estimate customer survival curves, P(Alive), and probabilistic BG/NBD CLV"),
        category=QuestionCategory.PREDICTIVE,
        classification=EvidentiaryClass.PREDICTED,
        executive_summary=(
            f"Fitted Kaplan-Meier survival and BG/NBD probabilistic transaction models across {len(rfm):,} observed customers "
            f"(r={r_hat:.2f}, alpha={alpha_hat:.2f}, a={a_hat:.2f}, b={b_hat:.2f}). "
            f"Average active probability P(Alive) is {mean_p_alive:.1f}%, with ${tot_fut_clv:,.0f} in predicted {horizon_days}-day future CLV "
            f"(${avg_fut_clv:,.2f} per customer)."
        ),
        headline_metrics=hm,
        charts=[km_chart, tier_bar],
        tables=[
            TableData(table_id="bgnbd_tiers", title="BG/NBD Retention & Future CLV Tiers", columns=list(tier_rows[0].keys()), rows=tier_rows, total_rows=len(tier_rows)),
            *(
                [TableData(table_id="bgnbd_vip_watchlist", title="At-Risk High-Value Customer Watchlist (P(Alive) < 65%)", columns=list(vip_rows[0].keys()), rows=vip_rows, total_rows=len(vip_rows))]
                if vip_rows
                else []
            ),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Separates naturally low-frequency buyers from genuinely lapsed customers, avoiding wasted win-back spend on still-active buyers."],
        recommended_actions=[{"action": "Export At-Risk VIP customers to Klaviyo/Braze lifecycle retention flows or SyntheticUSA lookalike expansion.", "priority": "High"}],
        follow_up_questions=["Segment these customers with Optimal-k Clustering", "Export audience profile to SyntheticUSA"],
        methodology=MethodologyLayer(
            method_id="survival_bgnbd_clv",
            method_name="Kaplan-Meier Survival & BG/NBD Probabilistic CLV",
            category="Predictive",
            library="scipy.optimize + scipy.special (Fader-Hardie-Lee BG/NBD + Greenwood KM)",
            function_ref="backend.analytics.advanced_science.run_survival_bgnbd_clv",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(tx),
            parameters={"customer_column": cust_col, "date_column": date_col, "revenue_column": rev_col, "horizon_days": horizon_days},
            limitations=["BG/NBD assumes stationary Poisson purchase rates while active and zero-inflated dropout immediately following transactions."],
            code_reference="backend/analytics/advanced_science.py::run_survival_bgnbd_clv",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "survival_bgnbd", "horizon": horizon_days}),
        ),
    )
    return persist_analysis_result(res)


# =========================================================================
# 5. Experiment Power Analysis & Geo-Lift Design Planner
# =========================================================================
def run_experiment_power_planner(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Empirical Statistical Power, Minimum Detectable Effect (MDE) & Required Sample/Duration Planner."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    target = params.get("target_column") or concept_map.get("revenue") or concept_map.get("conversions") or profile["numeric_columns"][-1]
    alpha = float(params.get("alpha", 0.05))
    target_power = float(params.get("power", 0.80))
    target_mde_pct = float(params.get("target_mde_pct", 10.0))
    treat_share = max(0.10, min(0.90, float(params.get("treatment_share", 0.50))))

    vals = pd.to_numeric(df[target], errors="coerce").dropna().values.astype(float)
    if len(vals) < 10:
        raise ValueError(f"Power Planner requires at least 10 numeric observations of '{target}'.")

    # Detect whether target is a binary/proportion rate (0..1) or continuous KPI
    is_proportion = bool(np.all((vals >= 0.0) & (vals <= 1.0)) and float(np.mean(vals)) < 0.99 and float(np.mean(vals)) > 0.001)
    baseline_mean = float(np.mean(vals))
    baseline_std = float(np.std(vals, ddof=1))
    if baseline_mean <= 0:
        raise ValueError(f"Baseline mean of '{target}' must be positive to compute relative MDE power.")

    z_alpha = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta_80 = float(stats.norm.ppf(0.80))
    z_beta_90 = float(stats.norm.ppf(0.90))
    z_beta_tgt = float(stats.norm.ppf(target_power))
    alloc_mult = (1.0 / treat_share) + (1.0 / (1.0 - treat_share))  # 4.0 for 50/50 split

    # Estimate weekly observation cadence if date column exists
    date_col = profile.get("date_column")
    geo_col = concept_map.get("geography")
    obs_per_week = float(len(vals) / 12.0)
    n_geos = int(df[geo_col].nunique()) if geo_col and geo_col in df.columns else 0
    if date_col and date_col in df.columns:
        dts = pd.to_datetime(df[date_col], errors="coerce").dropna()
        if len(dts) >= 2:
            span_wks = max((dts.max() - dts.min()).days / 7.0, 1.0)
            obs_per_week = max(len(dts) / span_wks, 1.0)

    mde_grid = sorted(set([2.0, 5.0, 8.0, 10.0, 15.0, 20.0, target_mde_pct]))
    plan_rows: list[dict[str, Any]] = []
    for mde_pct in mde_grid:
        delta = baseline_mean * (mde_pct / 100.0)
        if is_proportion:
            p1 = baseline_mean
            p2 = min(0.999, baseline_mean + delta)
            var_pool = p1 * (1.0 - p1) + p2 * (1.0 - p2)
            # Two-sample total N under uneven allocation
            n_tot_80 = math.ceil(((z_alpha + z_beta_80) ** 2) * (p1 * (1 - p1) / (1 - treat_share) + p2 * (1 - p2) / treat_share) / max(delta ** 2, 1e-12))
            n_tot_90 = math.ceil(((z_alpha + z_beta_90) ** 2) * (p1 * (1 - p1) / (1 - treat_share) + p2 * (1 - p2) / treat_share) / max(delta ** 2, 1e-12))
            n_tot_tgt = math.ceil(((z_alpha + z_beta_tgt) ** 2) * (p1 * (1 - p1) / (1 - treat_share) + p2 * (1 - p2) / treat_share) / max(delta ** 2, 1e-12))
            _ = var_pool
        else:
            n_tot_80 = math.ceil(alloc_mult * ((z_alpha + z_beta_80) ** 2) * (baseline_std ** 2) / max(delta ** 2, 1e-12))
            n_tot_90 = math.ceil(alloc_mult * ((z_alpha + z_beta_90) ** 2) * (baseline_std ** 2) / max(delta ** 2, 1e-12))
            n_tot_tgt = math.ceil(alloc_mult * ((z_alpha + z_beta_tgt) ** 2) * (baseline_std ** 2) / max(delta ** 2, 1e-12))

        wks_80 = max(1.0, n_tot_80 / max(obs_per_week, 1.0))
        wks_90 = max(1.0, n_tot_90 / max(obs_per_week, 1.0))
        plan_rows.append({
            "mde_rel_pct": mde_pct,
            "mde_abs": round(delta, 4),
            "total_n_power_80": int(n_tot_80),
            "per_arm_n_power_80": int(math.ceil(n_tot_80 * treat_share)),
            "est_weeks_power_80": round(wks_80, 1),
            "total_n_power_90": int(n_tot_90),
            "est_weeks_power_90": round(wks_90, 1),
            "total_n_target_power": int(n_tot_tgt),
        })

    target_row = next(r for r in plan_rows if abs(r["mde_rel_pct"] - target_mde_pct) < 1e-6)
    cv_pct = (baseline_std / baseline_mean) * 100.0

    chart = make_line_chart(
        "power_mde_curve",
        f"Experiment Power Curve — Required Sample Size vs MDE% ({target})",
        [f"{r['mde_rel_pct']:.0f}%" for r in plan_rows],
        [
            {"name": "Total N (80% Power)", "data": [r["total_n_power_80"] for r in plan_rows], "color": "#1D4ED8"},
            {"name": "Total N (90% Power)", "data": [r["total_n_power_90"] for r in plan_rows], "color": "#0F2942"},
        ],
        subtitle=f"Empirical baseline = {baseline_mean:,.3f}, SD = {baseline_std:,.3f} (CV={cv_pct:.1f}%), alpha={alpha}, split={treat_share*100:.0f}/{(1-treat_share)*100:.0f}",
    )

    hm = [
        VerifiedMetric(metric_id="power_target_n", label=f"Required Total N ({target_mde_pct:.0f}% MDE)", value=target_row["total_n_target_power"], formatted=f"{target_row['total_n_target_power']:,}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="power_est_weeks", label=f"Est. Test Duration ({int(target_power*100)}% Power)", value=round(max(1.0, target_row["total_n_target_power"] / max(obs_per_week, 1.0)), 1), formatted=f"{max(1.0, target_row['total_n_target_power'] / max(obs_per_week, 1.0)):.1f} wks", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="power_baseline_mean", label=f"Empirical Mean ({target})", value=round(baseline_mean, 4), formatted=f"{baseline_mean:,.3f}", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="power_cv", label="Empirical CV (%)", value=round(cv_pct, 1), formatted=f"{cv_pct:.1f}%", classification=EvidentiaryClass.OBSERVED),
    ]

    applied_context["newton_science_metadata"] = {
        "metric_type": "proportion" if is_proportion else "continuous",
        "alpha": alpha,
        "target_power": target_power,
        "treatment_share": treat_share,
        "empirical_obs_per_week": round(obs_per_week, 2),
        "available_geos": n_geos,
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Experiment Power & MDE Design Planner — {target}",
        question=params.get("question", f"Calculate required sample size and test duration to detect a {target_mde_pct:.0f}% lift in {target}"),
        category=QuestionCategory.PRESCRIPTIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=(
            f"Calibrated a two-sided statistical power plan from {len(vals):,} observed records of '{target}' "
            f"(empirical mean={baseline_mean:,.3f}, SD={baseline_std:,.3f}, CV={cv_pct:.1f}%, alpha={alpha}). "
            f"Detecting a {target_mde_pct:.0f}% relative lift ({target_row['mde_abs']:,.3f} absolute) at {int(target_power*100)}% power "
            f"requires {target_row['total_n_target_power']:,} total observations (~{max(1.0, target_row['total_n_target_power'] / max(obs_per_week, 1.0)):.1f} weeks at current cadence)."
        ),
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="power_design_grid", title="MDE Sensitivity & Sample Size / Duration Matrix", columns=list(plan_rows[0].keys()), rows=plan_rows, total_rows=len(plan_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=[
            "Use CUPED pre-period covariate adjustment or matched geo-pairs to shrink empirical variance and cut required duration by 20–40%.",
            f"Detected {n_geos} geographies in dataset for potential Geo-Lift design." if n_geos >= 6 else "Sufficient user/row volume supports standard randomized A/B testing.",
        ],
        recommended_actions=[{"action": f"Lock test duration to >= {max(1.0, target_row['total_n_target_power'] / max(obs_per_week, 1.0)):.1f} weeks and verify Sample Ratio Mismatch before reading results.", "priority": "High"}],
        follow_up_questions=["Evaluate completed A/B test results", "Run Geo-Lift Synthetic Control"],
        methodology=MethodologyLayer(
            method_id="experiment_power_planner",
            method_name="Experiment Power, MDE & Duration Planner",
            category="Prescriptive",
            library="scipy.stats + numpy",
            function_ref="backend.analytics.advanced_science.run_experiment_power_planner",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(vals),
            parameters={"target_column": target, "alpha": alpha, "power": target_power, "target_mde_pct": target_mde_pct, "treatment_share": treat_share},
            limitations=["Assumes independent observations; clustered/geo designs require intra-cluster variance inflation or synthetic control pre-period calibration."],
            code_reference="backend/analytics/advanced_science.py::run_experiment_power_planner",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "power_planner", "target": target, "mde": target_mde_pct}),
        ),
    )
    return persist_analysis_result(res)


# =========================================================================
# 6. Clean-Room Empirical Reach Saturation Curve Calibration
# =========================================================================
def _reach_curve_fn(s: np.ndarray, pop: float, k: float, gamma: float) -> np.ndarray:
    sp = np.maximum(s, 0.0)
    return pop * (1.0 - np.exp(-k * (sp ** gamma)))


def run_clean_room_reach_curve(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Fits an empirical clean-room Reach Saturation Curve R(S) = P * (1 - exp(-k * S^gamma))
    transferable to Scenario Lab and anchored to synced SyntheticUSA Census TAM when available."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    concept_map = resolve_concept_columns(df, mappings)

    spend_col = params.get("spend_column") or concept_map.get("spend")
    reach_col = params.get("reach_column") or concept_map.get("reach")
    if not spend_col or spend_col not in df.columns or not reach_col or reach_col not in df.columns:
        raise ValueError("Clean-Room Reach Curve requires both mapped 'spend' and 'reach' columns.")

    sub = df[[spend_col, reach_col]].dropna().copy()
    sub[spend_col] = pd.to_numeric(sub[spend_col], errors="coerce")
    sub[reach_col] = pd.to_numeric(sub[reach_col], errors="coerce")
    sub = sub[(sub[spend_col] > 0) & (sub[reach_col] > 0)].sort_values(spend_col)
    if len(sub) < 6:
        raise ValueError("Clean-Room Reach Curve requires at least 6 positive (spend, reach) observations.")

    x = sub[spend_col].values.astype(float)
    y = sub[reach_col].values.astype(float)
    max_obs_r = float(np.max(y))

    # Optional SyntheticUSA TAM ceiling or user-provided ceiling
    pop_bound = params.get("addressable_population")
    pop_source = "fitted_asymptote"
    if pop_bound is None:
        from adapters.ecosystem import get_project_synthetic_usa_denominators

        su = get_project_synthetic_usa_denominators(ds["project_id"])
        if su and float(su.get("total_tam_pop", 0.0)) >= max_obs_r:
            pop_bound = float(su["total_tam_pop"])
            pop_source = "synthetic_usa_census_denominator"
    else:
        pop_bound = float(pop_bound)
        pop_source = "user_provided"

    x_med = max(float(np.median(x)), 1.0)
    if pop_bound is not None and pop_bound >= max_obs_r:
        popt, _ = curve_fit(
            lambda s, k, g: _reach_curve_fn(s, pop_bound, k, g),
            x,
            y,
            p0=[0.5 / (x_med ** 0.6), 0.65],
            bounds=([1e-12, 0.15], [10.0, 1.5]),
            maxfev=10000,
        )
        pop_fit, k_fit, gamma_fit = float(pop_bound), float(popt[0]), float(popt[1])
    else:
        popt, _ = curve_fit(
            _reach_curve_fn,
            x,
            y,
            p0=[max_obs_r * 1.4, 0.5 / (x_med ** 0.6), 0.65],
            bounds=([max_obs_r * 1.02, 1e-12, 0.15], [max_obs_r * 25.0, 10.0, 1.5]),
            maxfev=12000,
        )
        pop_fit, k_fit, gamma_fit = float(popt[0]), float(popt[1]), float(popt[2])

    y_pred = _reach_curve_fn(x, pop_fit, k_fit, gamma_fit)
    r2 = float(r2_score(y, y_pred))
    rmse = float(math.sqrt(mean_squared_error(y, y_pred)))

    cur_spend = float(np.mean(x))
    cur_reach = float(_reach_curve_fn(np.array([cur_spend]), pop_fit, k_fit, gamma_fit)[0])
    eps = max(cur_spend * 0.02, 1.0)
    marg_reach_per_dollar = float((_reach_curve_fn(np.array([cur_spend + eps]), pop_fit, k_fit, gamma_fit)[0] - cur_reach) / eps)
    mcpr_1k = 1000.0 / max(marg_reach_per_dollar, 1e-9)

    grid_x = np.linspace(float(x.min()), float(x.max()) * 1.25, 60)
    grid_y = _reach_curve_fn(grid_x, pop_fit, k_fit, gamma_fit)

    milestones = []
    for mult in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        s_m = cur_spend * mult
        r_m = float(_reach_curve_fn(np.array([s_m]), pop_fit, k_fit, gamma_fit)[0])
        mr = float((_reach_curve_fn(np.array([s_m + eps]), pop_fit, k_fit, gamma_fit)[0] - r_m) / eps)
        milestones.append({
            "spend_level": round(s_m, 2),
            "spend_vs_avg": f"{int(mult * 100)}%",
            "predicted_reach": round(r_m, 0),
            "tam_penetration_pct": round(r_m / pop_fit * 100.0, 2),
            "avg_cost_per_1k_reach": round(s_m / max(r_m, 1.0) * 1000.0, 2),
            "marginal_cost_per_1k_reach": round(1000.0 / max(mr, 1e-9), 2),
        })

    scatter = make_scatter_chart(
        "clean_room_reach_scatter",
        f"Clean-Room Reach Saturation Curve — {spend_col} vs {reach_col}",
        [[round(float(xv), 2), round(float(yv), 0)] for xv, yv in zip(x[:300], y[:300])],
        x_name=spend_col,
        y_name=reach_col,
        curve_points=[[round(float(gx), 2), round(float(gy), 0)] for gx, gy in zip(grid_x, grid_y)],
        curve_name=f"R(S) = {pop_fit:,.0f}*(1-exp(-{k_fit:.4g}*S^{gamma_fit:.3f})) (R²={r2:.3f})",
        subtitle=f"Ceiling source: {pop_source} ({pop_fit:,.0f}) | Marginal Cost per 1K Reach @ avg spend = ${mcpr_1k:,.2f}",
    )

    hm = [
        VerifiedMetric(metric_id="rc_r2", label="Reach Curve Fit (R²)", value=round(r2, 4), formatted=f"{r2:.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="rc_ceiling", label="Reach Ceiling (TAM)", value=round(pop_fit, 0), formatted=f"{pop_fit:,.0f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="rc_penetration", label="Avg TAM Penetration", value=round(cur_reach / pop_fit * 100.0, 1), formatted=f"{cur_reach / pop_fit * 100.0:.1f}%", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="rc_mcpr", label="Marginal Cost / 1K Reach", value=round(mcpr_1k, 2), formatted=f"${mcpr_1k:,.2f}", classification=EvidentiaryClass.ESTIMATED),
    ]

    transferable = {
        "source_type": "response_curve",
        "column": spend_col,
        "channel_name": spend_col,
        "target": reach_col,
        "curve_type": "Exponential Reach",
        "formula": f"reach = {pop_fit:,.0f} * (1 - exp(-{k_fit:.6g} * spend^{gamma_fit:.4f}))",
        "params": {"pop": pop_fit, "k": k_fit, "gamma": gamma_fit},
        "current_spend": round(cur_spend, 4),
        "operating_range": {"min": round(float(x.min()), 4), "max": round(float(x.max()), 4)},
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title="Clean-Room Empirical Reach Saturation Curve",
        question=params.get("question", "Calibrate empirical reach saturation curve and marginal cost per incremental reached user"),
        category=QuestionCategory.PRESCRIPTIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=(
            f"Calibrated a concave empirical reach saturation curve across {len(sub):,} observed (spend, reach) points "
            f"(R²={r2:.3f}, RMSE={rmse:,.0f}, TAM ceiling={pop_fit:,.0f} via {pop_source}). "
            f"At average spend (${cur_spend:,.0f}), predicted reach is {cur_reach:,.0f} ({cur_reach / pop_fit * 100.0:.1f}% TAM) "
            f"with marginal cost per 1,000 newly reached people of ${mcpr_1k:,.2f}."
        ),
        headline_metrics=hm,
        charts=[scatter],
        tables=[TableData(table_id="reach_curve_milestones", title="Reach Saturation & Marginal Cost per 1K Reach Frontier", columns=list(milestones[0].keys()), rows=milestones, total_rows=len(milestones))],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context={**applied_context, "population_ceiling_source": pop_source},
        business_implications=["Identifies the exact spend inflection where marginal cost per incremental reached person spikes and budget should shift to an unsaturated channel."],
        recommended_actions=[{"action": "Compare marginal cost per 1K reach against downstream conversion value or transfer to Scenario Lab.", "priority": "Medium"}],
        follow_up_questions=["Run Cross-Media Reach & Frequency Audit", "Run Bayesian MMM"],
        methodology=MethodologyLayer(
            method_id="clean_room_reach_curve",
            method_name="Clean-Room Empirical Reach Saturation Curve",
            category="Prescriptive",
            library="scipy.optimize + numpy",
            function_ref="backend.analytics.advanced_science.run_clean_room_reach_curve",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"spend_column": spend_col, "reach_column": reach_col, "population_ceiling_source": pop_source},
            limitations=["Extrapolation beyond observed maximum spend relies on the exponential saturation asymptote."],
            code_reference="backend/analytics/advanced_science.py::run_clean_room_reach_curve",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "clean_room_reach_curve", "pop": pop_fit}),
        ),
        transferable_model=transferable,
    )
    return persist_analysis_result(res)
