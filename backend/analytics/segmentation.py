"""Segmentation, Clustering, PCA, and Honest 3-Mode CLV/Retention Analytics (P0 #2, #4, #5 Remediated)."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from backend.analytics.common import (
    PALETTE,
    compute_provenance_hash,
    load_filtered_dataset,
    make_bar_chart,
    make_line_chart,
    persist_analysis_result,
)
from backend.core.assumptions import enforce_classification_for_assumptions, make_assumption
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


def run_clustering(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    entity_col = params.get("entity_column") or concept_map.get("geography") or concept_map.get("campaign") or concept_map.get("product") or concept_map.get("customer_id")
    features = params.get("feature_columns") or profile["numeric_columns"][:6]
    features = [c for c in features if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(features) < 2:
        raise ValueError("Clustering requires at least 2 numeric feature columns.")

    if entity_col and entity_col in df.columns and df[entity_col].nunique() >= 6:
        work = df.groupby(entity_col, as_index=False)[features].mean().dropna()
        entity_label = entity_col
    else:
        work = df[features].dropna().copy()
        if len(work) > 3000:
            work = work.sample(3000, random_state=42)
        work["_entity"] = [f"Row_{i}" for i in range(len(work))]
        entity_col = "_entity"
        entity_label = "observations"

    if len(work) < 6:
        raise ValueError("Need at least 6 distinct entities/observations for clustering after filtering.")

    algo = (params.get("algorithm") or "kmeans").lower()
    explicit_k = params.get("n_clusters")
    auto_k = bool(params.get("auto_k", explicit_k is None)) and algo == "kmeans"

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(work[features].values.astype(float))

    # Optimal-k Elbow & Silhouette diagnostics (Priority 2)
    k_tuning_rows: list[dict[str, Any]] = []
    max_k_test = min(8, len(work) - 1)
    if max_k_test >= 2:
        for cand_k in range(2, max_k_test + 1):
            km_c = KMeans(n_clusters=cand_k, n_init=8, random_state=42)
            lbl_c = km_c.fit_predict(X_scaled)
            s_c = float(silhouette_score(X_scaled, lbl_c)) if len(set(lbl_c)) >= 2 else 0.0
            k_tuning_rows.append({
                "k": cand_k,
                "silhouette_score": round(s_c, 4),
                "inertia": round(float(km_c.inertia_), 2),
            })

    if auto_k and k_tuning_rows:
        best_k_row = max(k_tuning_rows, key=lambda r: r["silhouette_score"])
        k = int(best_k_row["k"])
    else:
        k = min(int(explicit_k or 4), max(2, len(work) - 1))

    if algo == "hierarchical":
        labels = AgglomerativeClustering(n_clusters=k).fit_predict(X_scaled)
        algo_name = "Hierarchical (Ward)"
    elif algo == "gmm":
        labels = GaussianMixture(n_components=k, random_state=42).fit_predict(X_scaled)
        algo_name = "Gaussian Mixture Model"
    elif algo == "dbscan":
        labels = DBSCAN(eps=float(params.get("eps", 0.9)), min_samples=int(params.get("min_samples", 3))).fit_predict(X_scaled)
        algo_name = "DBSCAN Density Clustering"
    else:
        labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(X_scaled)
        algo_name = "K-Means Clustering (Optimal-k)" if auto_k else "K-Means Clustering"

    work["cluster"] = [f"Segment {lbl + 1}" if lbl >= 0 else "Noise / Outlier" for lbl in labels]
    n_unique_clusters = len(set(labels) - {-1})
    sil = float(silhouette_score(X_scaled, labels)) if n_unique_clusters >= 2 and len(work) > n_unique_clusters else 0.0

    n_pca = min(len(features), len(work), 4)
    pca = PCA(n_components=max(2, n_pca), random_state=42)
    coords = pca.fit_transform(X_scaled)
    work["pc1"] = coords[:, 0]
    work["pc2"] = coords[:, 1]
    var_explained = float(sum(pca.explained_variance_ratio_[:2]) * 100.0)

    # PCA Factor Loadings table for interpretation & SyntheticUSA feature translation
    loadings_rows: list[dict[str, Any]] = []
    for f_idx, f_name in enumerate(features):
        l_row: dict[str, Any] = {"feature": f_name}
        for pc_i in range(min(3, pca.components_.shape[0])):
            l_row[f"PC{pc_i + 1}"] = round(float(pca.components_[pc_i, f_idx]), 4)
        l_row["primary_factor"] = f"PC{int(np.argmax(np.abs(pca.components_[:min(3, pca.components_.shape[0]), f_idx]))) + 1}"
        loadings_rows.append(l_row)

    global_means = work[features].mean()
    prof_rows: list[dict[str, Any]] = []
    scatter_series: list[dict[str, Any]] = []

    for idx, (seg_name, grp) in enumerate(work.groupby("cluster")):
        row: dict[str, Any] = {"segment": seg_name, "size": int(len(grp)), "share_pct": round(len(grp) / len(work) * 100.0, 1)}
        traits = []
        for f in features:
            m_val = float(grp[f].mean())
            g_val = float(global_means[f]) or 1e-9
            idx_val = m_val / g_val * 100.0
            row[f"avg_{f}"] = round(m_val, 2)
            traits.append((abs(idx_val - 100.0), f, idx_val))
        traits.sort(reverse=True)
        top_t = traits[0]
        row["distinguishing_trait"] = f"{top_t[1]} ({'High' if top_t[2] >= 100 else 'Low'}, Index {top_t[2]:.0f})"
        prof_rows.append(row)
        scatter_series.append({
            "name": seg_name,
            "type": "scatter",
            "symbolSize": 9,
            "itemStyle": {"color": PALETTE[idx % len(PALETTE)], "opacity": 0.8},
            "data": [[round(float(r["pc1"]), 3), round(float(r["pc2"]), 3), str(r[entity_col])] for _, r in grp.head(200).iterrows()],
        })

    pca_chart = ChartSpec(
        chart_id="cluster_pca_scatter",
        title=f"Segment Map (PCA 2D Projection — {var_explained:.1f}% Variance)",
        subtitle=f"{algo_name} | {n_unique_clusters} clusters | Silhouette = {sil:.3f}",
        chart_type="scatter",
        echarts_option={
            "color": PALETTE,
            "tooltip": {"trigger": "item"},
            "legend": {"bottom": 0},
            "grid": {"left": 50, "right": 24, "top": 24, "bottom": 44, "containLabel": True},
            "xAxis": {"type": "value", "name": f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}%)", "splitLine": {"lineStyle": {"color": "#E2E8F0"}}},
            "yAxis": {"type": "value", "name": f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}%)", "splitLine": {"lineStyle": {"color": "#E2E8F0"}}},
            "series": scatter_series,
        },
    )
    size_chart = make_bar_chart("cluster_sizes", "Segment Sizes", [r["segment"] for r in prof_rows], [r["size"] for r in prof_rows], series_name="Entities")
    charts = [pca_chart, size_chart]
    if k_tuning_rows:
        charts.append(
            make_line_chart(
                "cluster_optimal_k",
                "Optimal-k Silhouette Tuning Curve",
                [f"k={r['k']}" for r in k_tuning_rows],
                [{"name": "Silhouette Score", "data": [r["silhouette_score"] for r in k_tuning_rows], "color": "#0D9488"}],
                subtitle=f"Selected k={k} (Silhouette={sil:.3f})",
            )
        )

    applied_context["synthetic_usa_audience_profile"] = {
        "schema": "isaac.synthetic_usa.audience_profile.v1",
        "entity_dimension": entity_label,
        "algorithm": algo_name,
        "n_clusters": n_unique_clusters,
        "silhouette_score": round(sil, 4),
        "features": features,
        "pca_variance_explained_pct": [round(float(v * 100.0), 2) for v in pca.explained_variance_ratio_],
        "pca_loadings": loadings_rows,
        "segments": prof_rows,
    }

    hm = [
        VerifiedMetric(metric_id="n_clusters", label="Discovered Segments", value=n_unique_clusters, formatted=str(n_unique_clusters), classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="silhouette", label="Silhouette Score", value=round(sil, 3), formatted=f"{sil:.3f}", classification=EvidentiaryClass.ESTIMATED),
        VerifiedMetric(metric_id="pca_var", label="PCA 2D Variance", value=round(var_explained, 1), formatted=f"{var_explained:.1f}%", classification=EvidentiaryClass.OBSERVED),
    ]
    tables = [
        TableData(table_id="cluster_profiles", title="Segment Profiles & Distinguishing Traits", columns=list(prof_rows[0].keys()), rows=prof_rows, total_rows=len(prof_rows)),
        TableData(table_id="cluster_pca_loadings", title="PCA Factor Loadings (SyntheticUSA Feature Mapping)", columns=list(loadings_rows[0].keys()), rows=loadings_rows, total_rows=len(loadings_rows)),
    ]
    if k_tuning_rows:
        tables.append(TableData(table_id="cluster_k_tuning", title="Optimal-k Diagnostics (Silhouette & Elbow Inertia)", columns=["k", "silhouette_score", "inertia"], rows=k_tuning_rows, total_rows=len(k_tuning_rows)))

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Audience & Market Segmentation — {algo_name}",
        question=params.get("question", f"Segment {entity_label} into behavioral clusters"),
        category=QuestionCategory.DESCRIPTIVE,
        classification=EvidentiaryClass.ESTIMATED,
        executive_summary=f"Segmented {len(work):,} {entity_label} into {n_unique_clusters} clusters using {algo_name} over {len(features)} standardized features (Silhouette={sil:.3f}; PCA 2D captures {var_explained:.1f}% variance). Ready for 1-click export to SyntheticUSA.",
        headline_metrics=hm,
        charts=charts,
        tables=tables,
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Reveals natural peer groups for differentiated messaging, geo-test matching, and Synthetic USA audience enrichment."],
        recommended_actions=[{"action": "Export segment indices to Synthetic USA or tailor media budgets by segment headroom.", "priority": "Medium"}],
        follow_up_questions=["Estimate CLV and retention by segment", "Compare geographic efficiency across markets"],
        methodology=MethodologyLayer(
            method_id="audience_clustering",
            method_name="Segmentation, Clustering & PCA Discovery",
            category="Descriptive",
            library="scikit-learn",
            function_ref="backend.analytics.segmentation.run_clustering",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(work),
            parameters={"algorithm": algo, "n_clusters": k, "features": features, "entity_column": entity_col, "filters": applied_context["applied_filters"]},
            quality_checks=[QualityCheck(check_id="silhouette_check", label="Cluster Separation (Silhouette)", passed=sil >= 0.2, severity="info" if sil >= 0.2 else "warning", observed=round(sil, 3), threshold=">= 0.20", message="Evaluated cluster cohesion vs separation.")],
            limitations=["Unsupervised clusters depend on feature selection and scaling."],
            code_reference="backend/analytics/segmentation.py::run_clustering",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "clustering", "algo": algo, "k": k, "filters": applied_context["applied_filters"]}),
        ),
    )
    return persist_analysis_result(res)


def run_pca_factor_analysis(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Dedicated PCA Dimensionality Reduction & Factor Interpretation (Priority 2 — SyntheticUSA bridge)."""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    features = params.get("feature_columns") or profile["numeric_columns"][:10]
    features = [c for c in features if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if len(features) < 2:
        raise ValueError("PCA Factor Analysis requires at least 2 numeric feature columns.")

    sub = df[features].dropna()
    if len(sub) > 10000:
        sub = sub.sample(10000, random_state=42)
    if len(sub) < 6:
        raise ValueError("Need at least 6 complete observations for PCA Factor Analysis.")

    n_comp = min(int(params.get("n_components", 5)), len(features), len(sub) - 1)
    X_scaled = StandardScaler().fit_transform(sub.values.astype(float))
    pca = PCA(n_components=n_comp, random_state=42)
    pca.fit(X_scaled)

    exp_var = [round(float(v * 100.0), 2) for v in pca.explained_variance_ratio_]
    cum_var = [round(float(v * 100.0), 2) for v in np.cumsum(pca.explained_variance_ratio_)]
    pc_names = [f"PC{i + 1}" for i in range(n_comp)]

    scree_chart = make_line_chart(
        "pca_scree_chart",
        "PCA Scree & Cumulative Explained Variance (%)",
        pc_names,
        [
            {"name": "Individual Variance (%)", "data": exp_var, "type": "bar", "color": "#1D4ED8"},
            {"name": "Cumulative Variance (%)", "data": cum_var, "type": "line", "color": "#0F2942"},
        ],
        subtitle=f"Top 2 PCs capture {cum_var[min(1, len(cum_var) - 1)]:.1f}% of total variance across {len(features)} features",
    )

    factor_interpretations: list[dict[str, Any]] = []
    for pc_i in range(n_comp):
        weights = list(zip(features, pca.components_[pc_i]))
        weights.sort(key=lambda x: abs(x[1]), reverse=True)
        top_pos = [f"{f} ({w:+.2f})" for f, w in weights if w > 0.25][:3]
        top_neg = [f"{f} ({w:+.2f})" for f, w in weights if w < -0.25][:3]
        factor_interpretations.append({
            "component": f"PC{pc_i + 1}",
            "variance_explained_pct": exp_var[pc_i],
            "cumulative_pct": cum_var[pc_i],
            "top_positive_drivers": ", ".join(top_pos) or "—",
            "top_negative_drivers": ", ".join(top_neg) or "—",
        })

    loadings_rows: list[dict[str, Any]] = []
    for f_idx, f_name in enumerate(features):
        row: dict[str, Any] = {"feature": f_name}
        for pc_i in range(n_comp):
            row[f"PC{pc_i + 1}"] = round(float(pca.components_[pc_i, f_idx]), 4)
        row["dominant_component"] = f"PC{int(np.argmax(np.abs(pca.components_[:, f_idx]))) + 1}"
        loadings_rows.append(row)

    loadings_bar = make_bar_chart(
        "pca_pc1_loadings",
        "Principal Component 1 (PC1) Feature Loadings",
        [r["feature"] for r in loadings_rows],
        [r["PC1"] for r in loadings_rows],
        series_name="PC1 Loading",
        horizontal=True,
        color_by_sign=True,
        subtitle=f"PC1 explains {exp_var[0]:.1f}% of variance",
    )

    comps_80 = next((i + 1 for i, c in enumerate(cum_var) if c >= 80.0), n_comp)
    hm = [
        VerifiedMetric(metric_id="pca_pc1_var", label="PC1 Variance Explained", value=exp_var[0], formatted=f"{exp_var[0]:.1f}%", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="pca_top2_var", label="Top-2 Cumulative Variance", value=cum_var[min(1, len(cum_var) - 1)], formatted=f"{cum_var[min(1, len(cum_var) - 1)]:.1f}%", classification=EvidentiaryClass.OBSERVED),
        VerifiedMetric(metric_id="pca_dims_80", label="Components for ≥80% Var", value=comps_80, formatted=f"{comps_80} of {len(features)}", classification=EvidentiaryClass.OBSERVED),
    ]
    applied_context["synthetic_usa_pca_profile"] = {
        "schema": "isaac.synthetic_usa.pca_profile.v1",
        "features": features,
        "explained_variance_pct": exp_var,
        "cumulative_variance_pct": cum_var,
        "loadings": loadings_rows,
        "factors": factor_interpretations,
    }

    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"PCA Factor & Dimensionality Analysis — {ds['name']}",
        question=params.get("question", "Identify principal latent factors and feature loadings via PCA"),
        category=QuestionCategory.DESCRIPTIVE,
        classification=EvidentiaryClass.OBSERVED,
        executive_summary=(
            f"Decomposed {len(features)} standardized features across {len(sub):,} rows into {n_comp} orthogonal Principal Components. "
            f"PC1 explains {exp_var[0]:.1f}% of variance ({factor_interpretations[0]['top_positive_drivers']}); "
            f"{comps_80} component(s) capture ≥80% of total dataset information."
        ),
        headline_metrics=hm,
        charts=[scree_chart, loadings_bar],
        tables=[
            TableData(table_id="pca_factors", title="Principal Component Factor Interpretation", columns=list(factor_interpretations[0].keys()), rows=factor_interpretations, total_rows=len(factor_interpretations)),
            TableData(table_id="pca_loadings", title="Feature Loadings Matrix", columns=list(loadings_rows[0].keys()), rows=loadings_rows, total_rows=len(loadings_rows)),
        ],
        evidence_facts={m.metric_id: m for m in hm},
        applied_context=applied_context,
        business_implications=["Reveals orthogonal behavioral/economic dimensions and compresses redundant variables before clustering or SyntheticUSA audience matching."],
        recommended_actions=[{"action": "Run Optimal-k Audience Clustering and export factor-weighted segment profiles to SyntheticUSA.", "priority": "High"}],
        follow_up_questions=["Segment entities with optimal-k clustering", "Train a lookalike classifier on top segments"],
        methodology=MethodologyLayer(
            method_id="pca_factor_analysis",
            method_name="Principal Component Analysis (PCA) & Factor Loadings",
            category="Descriptive",
            library="scikit-learn",
            function_ref="backend.analytics.segmentation.run_pca_factor_analysis",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(sub),
            parameters={"feature_columns": features, "n_components": n_comp},
            limitations=["PCA captures linear orthogonal variance; standardize skewed metrics before interpreting loadings."],
            code_reference="backend/analytics/segmentation.py::run_pca_factor_analysis",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "pca", "features": features}),
        ),
    )
    return persist_analysis_result(res)


def run_clv_retention(dataset_id: str, params: dict[str, Any] | None = None) -> AnalysisResult:
    """Honest 3-Mode CLV & Retention Engine (P0 #4 & #5 Remediated):
    1. observed_customer_value: Direct empirical customer LTV & RFM when customer_id exists.
    2. model_based_clv: Empirical cohort retention + repeat frequency hazard when customer_id + multi-period dates exist.
    3. assumption_based_simulation: Explicit SIMULATED calculation when only aggregate data exists—zero hidden behavioral assumptions!"""
    params = params or {}
    ds, df, mappings, applied_context = load_filtered_dataset(dataset_id, params)
    profile = ds["profile"]
    concept_map = resolve_concept_columns(df, mappings)

    rev_col = params.get("revenue_column") or concept_map.get("revenue") or profile["numeric_columns"][-1]
    conv_col = concept_map.get("conversions")
    spend_col = concept_map.get("spend")
    new_cust_col = concept_map.get("new_customers")
    cust_id_col = params.get("customer_id_column") or concept_map.get("customer_id")
    date_col = params.get("date_column") or profile.get("date_column")
    horizon_m = int(params.get("horizon_months", 12))
    disc = float(params.get("discount_rate", 0.10))
    raw_mode = (params.get("clv_mode") or params.get("mode") or "auto").lower()
    mode_aliases = {
        "observed": "observed_customer_value",
        "model": "model_based_clv",
        "simulated": "assumption_based_simulation",
    }
    requested_mode = mode_aliases.get(raw_mode, raw_mode)

    has_customer_id = bool(cust_id_col and cust_id_col in df.columns and df[cust_id_col].nunique() >= 10)
    has_dates = bool(date_col and date_col in df.columns)

    # Determine honest calculation mode
    if requested_mode == "assumption_based_simulation":
        mode = "assumption_based_simulation"
    elif has_customer_id and has_dates and requested_mode in ("auto", "model_based_clv"):
        tmp_c = df[[cust_id_col, date_col, rev_col]].dropna().copy()
        tmp_c["_dt"] = pd.to_datetime(tmp_c[date_col], errors="coerce")
        tmp_c = tmp_c.dropna(subset=["_dt"])
        tmp_c["_ym"] = tmp_c["_dt"].dt.to_period("M")
        cust_periods = tmp_c.groupby(cust_id_col)["_ym"].nunique()
        if int((cust_periods >= 2).sum()) >= 15 and tmp_c["_ym"].nunique() >= 3:
            mode = "model_based_clv"
        else:
            mode = "observed_customer_value"
    elif has_customer_id:
        mode = "observed_customer_value"
    else:
        mode = "assumption_based_simulation"

    assumptions = []
    warnings: list[str] = []

    if mode in ("observed_customer_value", "model_based_clv"):
        tmp_c = df[[c for c in [cust_id_col, date_col, rev_col] if c and c in df.columns]].dropna(subset=[cust_id_col, rev_col]).copy()
        cust_agg = tmp_c.groupby(cust_id_col, as_index=False).agg(
            observed_ltv=(rev_col, "sum"),
            order_count=(rev_col, "count"),
        )
        mean_obs_ltv = float(cust_agg["observed_ltv"].mean())
        med_obs_ltv = float(cust_agg["observed_ltv"].median())
        repeat_buyers = int((cust_agg["order_count"] >= 2).sum())
        repeat_rate = repeat_buyers / max(len(cust_agg), 1)
        avg_order_val = float(tmp_c[rev_col].mean())

        if mode == "model_based_clv":
            tmp_c["_dt"] = pd.to_datetime(tmp_c[date_col], errors="coerce")
            tmp_c = tmp_c.dropna(subset=["_dt"])
            tmp_c["_ym"] = tmp_c["_dt"].dt.to_period("M")
            first_m = tmp_c.groupby(cust_id_col)["_ym"].min().rename("cohort_m")
            tmp_c = tmp_c.join(first_m, on=cust_id_col)
            tmp_c["age_m"] = (tmp_c["_ym"].astype(int) - tmp_c["cohort_m"].astype(int))
            cohort_sizes = tmp_c[tmp_c["age_m"] == 0].groupby("cohort_m")[cust_id_col].nunique()
            # Empirical monthly retention from age 0 -> age 1..k
            emp_ret = []
            max_age = min(horizon_m - 1, int(tmp_c["age_m"].max()))
            for a in range(1, max_age + 1):
                eligible_cohorts = [c for c in cohort_sizes.index if (tmp_c["_ym"].max().ordinal - c.ordinal) >= a]
                if not eligible_cohorts:
                    break
                denom = float(cohort_sizes.loc[eligible_cohorts].sum())
                active = float(tmp_c[(tmp_c["cohort_m"].isin(eligible_cohorts)) & (tmp_c["age_m"] == a)][cust_id_col].nunique())
                emp_ret.append(active / max(denom, 1.0))

            # Fit geometric decay to observed empirical retention ratios
            if len(emp_ret) >= 2 and emp_ret[0] > 0:
                ratios = [emp_ret[i] / max(emp_ret[i - 1], 1e-6) for i in range(1, len(emp_ret)) if emp_ret[i] > 0]
                est_monthly_ret = float(np.clip(np.median(ratios) if ratios else emp_ret[0], 0.05, 0.98))
                m1_ret = float(emp_ret[0])
            else:
                m1_ret = float(emp_ret[0]) if emp_ret else repeat_rate
                est_monthly_ret = max(0.05, min(0.95, m1_ret))

            avg_monthly_rev_active = float(tmp_c.groupby([cust_id_col, "_ym"])[rev_col].sum().mean())
            monthly_disc = (1.0 + disc) ** (1.0 / 12.0) - 1.0
            months = list(range(1, horizon_m + 1))
            surv = [1.0] + [m1_ret * (est_monthly_ret ** (m - 2)) for m in months[1:]]
            cum_clv = []
            running = 0.0
            for m, s in zip(months, surv):
                running += (avg_monthly_rev_active * s) / ((1.0 + monthly_disc) ** (m - 1))
                cum_clv.append(round(running, 2))
            pred_clv = cum_clv[-1]
            assumptions.append(make_assumption("discount_rate", disc, "user_provided", "Annual discount rate for net present value of future cashflows.", "CLV discounting", editable=True))
            cls = EvidentiaryClass.ESTIMATED
            chart = make_line_chart(
                "clv_empirical_surv",
                f"Model-Based {horizon_m}M Survival & Cumulative CLV (Empirical Customer History)",
                [f"Month {m}" for m in months],
                [
                    {"name": "Projected Active Share (%)", "data": [round(s * 100.0, 1) for s in surv]},
                    {"name": "Cumulative CLV ($)", "data": cum_clv, "color": "#0D9488"},
                ],
                subtitle=f"Empirical M1 Retention = {m1_ret*100:.1f}% | Decay = {est_monthly_ret*100:.1f}%/mo | n = {len(cust_agg):,} customers",
            )
            hm = [
                VerifiedMetric(metric_id="obs_mean_ltv", label="Observed Historical LTV", value=round(mean_obs_ltv, 2), formatted=f"${mean_obs_ltv:,.2f}", classification=EvidentiaryClass.OBSERVED),
                VerifiedMetric(metric_id="pred_clv", label=f"Model-Based {horizon_m}M CLV", value=pred_clv, formatted=f"${pred_clv:,.2f}", classification=EvidentiaryClass.ESTIMATED),
                VerifiedMetric(metric_id="emp_repeat_rate", label="Observed Repeat Buyer Rate", value=round(repeat_rate * 100.0, 2), formatted=f"{repeat_rate*100:.1f}%", classification=EvidentiaryClass.OBSERVED),
                VerifiedMetric(metric_id="emp_m1_ret", label="Empirical Month-1 Retention", value=round(m1_ret * 100.0, 2), formatted=f"{m1_ret*100:.1f}%", classification=EvidentiaryClass.OBSERVED),
            ]
            summary = f"Mode: Model-Based CLV fitted on {len(cust_agg):,} observed customers. Mean observed historical LTV is ${mean_obs_ltv:,.2f} (repeat buyer rate={repeat_rate*100:.1f}%, Month-1 empirical retention={m1_ret*100:.1f}%). Discounted {horizon_m}-month model-based CLV is estimated at ${pred_clv:,.2f}."
        else:
            cls = EvidentiaryClass.OBSERVED
            quantiles = np.percentile(cust_agg["observed_ltv"], [25, 50, 75, 90])
            chart = make_bar_chart("clv_obs_quantiles", "Observed Customer Historical LTV Distribution", ["P25", "Median", "P75", "P90", "Mean"], [round(float(q), 2) for q in quantiles] + [round(mean_obs_ltv, 2)], series_name="Observed LTV ($)")
            hm = [
                VerifiedMetric(metric_id="obs_mean_ltv", label="Observed Mean LTV", value=round(mean_obs_ltv, 2), formatted=f"${mean_obs_ltv:,.2f}", classification=EvidentiaryClass.OBSERVED),
                VerifiedMetric(metric_id="obs_median_ltv", label="Observed Median LTV", value=round(med_obs_ltv, 2), formatted=f"${med_obs_ltv:,.2f}", classification=EvidentiaryClass.OBSERVED),
                VerifiedMetric(metric_id="emp_repeat_rate", label="Observed Repeat Buyer Rate", value=round(repeat_rate * 100.0, 2), formatted=f"{repeat_rate*100:.1f}%", classification=EvidentiaryClass.OBSERVED),
            ]
            summary = f"Mode: Observed Customer Historical Value across {len(cust_agg):,} unique customers. Mean observed LTV is ${mean_obs_ltv:,.2f} (median ${med_obs_ltv:,.2f}; repeat buyer rate {repeat_rate*100:.1f}%). Multi-period transaction depth was insufficient for forward hazard modeling, so no future retention was fabricated."

        # RFM / Value quantile tiers from actual customer rows
        q80, q30 = np.percentile(cust_agg["observed_ltv"], [80, 30])
        tier_rows = [
            {"tier": "Top 20% Customers", "customers": int((cust_agg["observed_ltv"] >= q80).sum()), "mean_observed_ltv": round(float(cust_agg[cust_agg["observed_ltv"] >= q80]["observed_ltv"].mean()), 2), "avg_orders": round(float(cust_agg[cust_agg["observed_ltv"] >= q80]["order_count"].mean()), 2)},
            {"tier": "Middle 50% Customers", "customers": int(((cust_agg["observed_ltv"] < q80) & (cust_agg["observed_ltv"] >= q30)).sum()), "mean_observed_ltv": round(float(cust_agg[(cust_agg["observed_ltv"] < q80) & (cust_agg["observed_ltv"] >= q30)]["observed_ltv"].mean()), 2), "avg_orders": round(float(cust_agg[(cust_agg["observed_ltv"] < q80) & (cust_agg["observed_ltv"] >= q30)]["order_count"].mean()), 2)},
            {"tier": "Bottom 30% Customers", "customers": int((cust_agg["observed_ltv"] < q30).sum()), "mean_observed_ltv": round(float(cust_agg[cust_agg["observed_ltv"] < q30]["observed_ltv"].mean()), 2), "avg_orders": round(float(cust_agg[cust_agg["observed_ltv"] < q30]["order_count"].mean()), 2)},
        ]
    else:
        # Mode 3: Assumption-Based CLV Simulation (STRICTLY disclosed & classified as SIMULATED — P0 #4 & #5!)
        total_rev = float(df[rev_col].sum(skipna=True))
        total_conv = float(df[conv_col].sum(skipna=True)) if conv_col and conv_col in df.columns else None
        total_spend = float(df[spend_col].sum(skipna=True)) if spend_col and spend_col in df.columns else None
        total_new = float(df[new_cust_col].sum(skipna=True)) if new_cust_col and new_cust_col in df.columns else None

        aov = (total_rev / total_conv) if (total_conv and total_conv > 0) else float(df[rev_col].mean())
        # Explicit user-editable behavioral assumptions (NEVER disguised as empirical facts!)
        monthly_retention = float(params.get("assumed_monthly_retention", 0.70))
        repeat_order_freq = float(params.get("assumed_monthly_order_frequency", 0.25))
        gross_margin = float(params.get("assumed_gross_margin", 1.0))

        assumptions = [
            make_assumption(
                "assumed_monthly_retention",
                monthly_retention,
                "user_provided" if "assumed_monthly_retention" in params else "domain_default_assumption",
                "Dataset lacks customer_id transaction history; monthly retention cannot be measured from aggregate campaign data and is explicitly simulated.",
                "Simulated CLV Survival Curve",
                editable=True,
                is_unsupported_behavioral=True,
            ),
            make_assumption(
                "assumed_monthly_order_frequency",
                repeat_order_freq,
                "user_provided" if "assumed_monthly_order_frequency" in params else "domain_default_assumption",
                "Assumed average repeat orders per retained month after initial purchase.",
                "Simulated Cumulative CLV",
                editable=True,
                is_unsupported_behavioral=True,
            ),
            make_assumption(
                "assumed_gross_margin",
                gross_margin,
                "user_provided" if "assumed_gross_margin" in params else "domain_default_assumption",
                "Gross margin multiplier applied to revenue (1.0 = revenue LTV).",
                "Simulated CLV",
                editable=True,
                is_unsupported_behavioral=True,
            ),
            make_assumption("discount_rate", disc, "user_provided" if "discount_rate" in params else "domain_default_assumption", "Annual discount rate.", "NPV discounting", editable=True),
        ]

        months = list(range(1, horizon_m + 1))
        surv = [monthly_retention ** (m - 1) for m in months]
        monthly_disc = (1.0 + disc) ** (1.0 / 12.0) - 1.0
        cum_clv = []
        running = 0.0
        for m, s in zip(months, surv):
            orders_m = 1.0 if m == 1 else (repeat_order_freq * s)
            running += (aov * gross_margin * orders_m) / ((1.0 + monthly_disc) ** (m - 1))
            cum_clv.append(round(running, 2))
        pred_clv = cum_clv[-1]

        # Only compute CAC when actual new_customers column is observed (NEVER invent 40% new customers!)
        cac = (total_spend / total_new) if (total_spend and total_new and total_new > 0) else None
        ltv_cac = (pred_clv / cac) if (cac and cac > 0) else None

        warnings.append(
            "Aggregate-only dataset detected (no customer_id column). Actual customer retention and repeat purchase rates cannot be inferred from aggregate campaign totals. "
            "Output is strictly an Assumption-Based Simulation (classified 'Simulated') using explicit editable parameters."
        )
        if not new_cust_col:
            warnings.append("No 'new_customers' field is mapped; CAC and LTV:CAC are omitted rather than assuming a fixed new-customer percentage.")

        cls = enforce_classification_for_assumptions(EvidentiaryClass.SIMULATED, assumptions)
        chart = make_line_chart(
            "clv_sim_line",
            f"[SIMULATED] {horizon_m}-Month Assumption-Based CLV Curve",
            [f"Month {m}" for m in months],
            [
                {"name": "Assumed Retention (%)", "data": [round(s * 100.0, 1) for s in surv]},
                {"name": "Simulated Cumulative CLV ($)", "data": cum_clv, "color": "#B45309"},
            ],
            subtitle=f"Simulated using AOV=${aov:,.2f}, Assumed Retention={monthly_retention*100:.0f}%/mo, Repeat Freq={repeat_order_freq}/mo",
        )
        hm = [
            VerifiedMetric(metric_id="observed_aov", label="Observed AOV", value=round(aov, 2), formatted=f"${aov:,.2f}", classification=EvidentiaryClass.OBSERVED),
            VerifiedMetric(metric_id="pred_clv", label=f"Simulated {horizon_m}M CLV", value=pred_clv, formatted=f"${pred_clv:,.2f}", classification=EvidentiaryClass.SIMULATED),
        ]
        if cac is not None and ltv_cac is not None:
            hm.append(VerifiedMetric(metric_id="cac", label="Observed Blended CAC", value=round(cac, 2), formatted=f"${cac:,.2f}", classification=EvidentiaryClass.OBSERVED))
            hm.append(VerifiedMetric(metric_id="ltv_cac", label="Simulated LTV : CAC", value=round(ltv_cac, 2), formatted=f"{ltv_cac:.2f}x", classification=EvidentiaryClass.SIMULATED))

        tier_rows = [
            {"scenario_assumption": "Conservative Retention (-15pp)", "monthly_retention_pct": round(max(5.0, (monthly_retention - 0.15) * 100), 1), "simulated_clv": round(aov * gross_margin * (1 + sum(repeat_order_freq * (max(0.05, monthly_retention - 0.15) ** (m - 1)) / ((1 + monthly_disc) ** (m - 1)) for m in months[1:])), 2)},
            {"scenario_assumption": "Selected Assumption (Base)", "monthly_retention_pct": round(monthly_retention * 100, 1), "simulated_clv": pred_clv},
            {"scenario_assumption": "Optimistic Retention (+10pp)", "monthly_retention_pct": round(min(98.0, (monthly_retention + 0.10) * 100), 1), "simulated_clv": round(aov * gross_margin * (1 + sum(repeat_order_freq * (min(0.98, monthly_retention + 0.10) ** (m - 1)) / ((1 + monthly_disc) ** (m - 1)) for m in months[1:])), 2)},
        ]
        summary = (
            f"Mode: Assumption-Based CLV Simulation (dataset lacks customer_id transaction logs). Using observed AOV (${aov:,.2f}) and explicit user-editable assumptions "
            f"(monthly retention={monthly_retention*100:.0f}%, repeat frequency={repeat_order_freq}/mo, margin={gross_margin*100:.0f}%), simulated {horizon_m}-month CLV is ${pred_clv:,.2f}."
        )

    applied_context["clv_mode"] = mode
    res = AnalysisResult(
        analysis_id=db.new_id("anl"),
        project_id=ds["project_id"],
        dataset_id=dataset_id,
        title=f"Customer Lifetime Value ({mode.replace('_', ' ').title()})",
        question=params.get("question", "Estimate customer lifetime value and retention"),
        category=QuestionCategory.PREDICTIVE,
        classification=cls,
        executive_summary=summary,
        headline_metrics=hm,
        charts=[chart],
        tables=[TableData(table_id="clv_table", title="CLV Summary & Sensitivity", columns=list(tier_rows[0].keys()), rows=tier_rows, total_rows=len(tier_rows))],
        evidence_facts={m.metric_id: m for m in hm},
        assumptions=[a.model_dump() for a in assumptions],
        applied_context=applied_context,
        warnings=warnings,
        business_implications=[
            "Upload customer-level transaction records with 'customer_id' and 'date' to upgrade from Simulated CLV to Observed or Model-Based CLV."
            if mode == "assumption_based_simulation"
            else "Grounded directly in observed customer-level transaction histories."
        ],
        recommended_actions=[{"action": "Adjust retention and repeat-frequency assumptions explicitly or connect CRM customer-level orders.", "priority": "High"}],
        follow_up_questions=["Compare CAC across channels", "Segment markets or campaigns via clustering"],
        methodology=MethodologyLayer(
            method_id="rfm_clv_analysis",
            method_name="Customer Analytics: 3-Mode CLV & Retention",
            category="Predictive",
            library="numpy + scipy + pandas",
            function_ref="backend.analytics.segmentation.run_clv_retention",
            dataset_id=dataset_id,
            dataset_name=ds["name"],
            row_count_used=len(df),
            parameters={"clv_mode": mode, "horizon_months": horizon_m, "discount_rate": disc, "filters": applied_context["applied_filters"]},
            quality_checks=[
                QualityCheck(
                    check_id="clv_evidence_mode",
                    label="CLV Data Granularity Check",
                    passed=(mode != "assumption_based_simulation"),
                    severity="info" if mode != "assumption_based_simulation" else "warning",
                    observed=mode,
                    message=f"Executed in '{mode}' mode (classification: {cls.value}).",
                )
            ],
            limitations=["Assumption-based CLV simulation reflects disclosed planning assumptions, not measured customer retention."],
            code_reference="backend/analytics/segmentation.py::run_clv_retention",
            provenance_hash=compute_provenance_hash({"dataset_id": dataset_id, "method": "clv", "mode": mode, "horizon": horizon_m}),
        ),
    )
    return persist_analysis_result(res)
