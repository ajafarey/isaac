# Isaac — Persistent Implementation Tracker

**Repository:** `c:/Users/aounj/OneDrive/Documents/AJ1/isaac` (`https://github.com/ajafarey/isaac`)  
**Live Cloud Run URL:** `https://isaac-702560579217.us-east1.run.app` (GCP Project: `media-suite-518602` | GCS Bucket: `media-suite-ajafarey`)  
**Live Local URL:** `http://127.0.0.1:8010` / `http://10.0.0.71:8010`  
**Last Verified:** 2026-12-23 (25/25 `pytest` passing, `tsc -b && vite build` clean)

## Director Audit Remediation Matrix (Items #1–#20)

| # | Audit Item | Priority | Status | Verification Evidence |
| :- | :--- | :--- | :--- | :--- |
| 1 | **Exact Model Transfer into Scenario Lab** | P0 | Resolved | `test_01_02_equation_transfer_exact_and_negative_coefficients` PASSED (`predict_from_transferable_model` matches Scenario Lab to `<1e-4`, preserves negative coefficients, nonlinear transforms, interactions, lag baselines, operating ranges & fixed explanatory variables) |
| 2 | **Centralized Analytical Filtering Layer** | P0 | Resolved | `test_05_06_07_kpi_decomp_filtering_and_date_selection` PASSED (filters applied pre-execution across all analytical modules; `applied_context` displayed in UI & exports) |
| 3 | **Automatic Period Selection (Latest Complete)** | P0 | Resolved | `test_05_06_07_kpi_decomp_filtering_and_date_selection` PASSED (defaults to latest complete period, flags incomplete trailing period, resolves multi-year ambiguity, YoY support) |
| 4 | **Centralized Assumption Management Framework** | P0 | Resolved | `backend/core/assumptions.py` + UI Disclosed Assumptions panel + automatic `Simulated` classification enforcement |
| 5 | **Honest 3-Mode CLV Calculations** | P0 | Resolved | `test_11_clv_observed_customer_mode_vs_aggregate_simulated` PASSED (Observed customer LTV `$175.00` exact; Model-based cohort CLV; aggregate campaign simulation strictly `Simulated` with editable assumptions) |
| 6 | **Cross-Media Reach & Frequency Audit** | P0 | Resolved | `test_13_reach_population_overlap_frequency_reconcile` PASSED (removed `1.35x` population hack; multi-date safeguard; exact independence reconciliation + bounds-only fallback) |
| 7 | **Geo-Lift & Experimental Design Integrity** | P0 | Resolved | `test_12_geolift_known_lift_null_scenario_and_strict_preconditions` PASSED (missing design rejected 400; +15% lift recovered; 0% null near zero; strict `Experimentally supported` gate) |
| 8 | **Post-LLM Deterministic Numerical Verifier** | P0 | Resolved | `test_14_15_gemini_mock_privacy_sanitizer_and_numerical_hallucination_rejection` PASSED (rejects invented numbers & `%`-vs-`pp` confusion; retries once then reverts to computed summary) |
| 9 | **KPI Decomposition Validation & Non-Double-Counting** | P0 | Resolved | `test_05_06_07_kpi_decomp_filtering_and_date_selection` PASSED (`reconciled` vs `partial_residual` vs `unavailable`; never reports `0.0` error when unavailable; View A vs View B strictly separated) |
| 10 | **Model Evaluation, Leakage Guard & Baselines** | P0 | Resolved | `test_08_forecasting_beats_naive_baseline_on_clean_seasonal_signal` + leakage guard + 3-way Train/Val/Holdout splits + baseline RMSE comparisons across Regression, ML & Forecasting |
| 11 | **Project Isolation & Elevated Agency Enforcement** | P0 | Resolved | `test_20_permission_enforcement_and_project_isolation` PASSED (403 on cross-project reads/joins/exports; non-privileged role & anonymous authorizer blocked from granting L2–L5) |
| 12 | **Centralized Outbound LLM Privacy & Env Credentials** | P0 | Resolved | `test_14_15_gemini_mock_privacy_sanitizer_and_numerical_hallucination_rejection` PASSED (PII, secrets & raw rows stripped with manifest; credentials read strictly from backend env/Secret Manager) |
| 13 | **Gemini Integration & Transparent Reasoning Mode** | P1 | Resolved | `test_14_15` PASSED (`gemini_assisted` vs `deterministic_fallback` displayed transparently; set `GEMINI_API_KEY` in Cloud Run Variables/Secret Manager or local `.env` to activate live Gemini calls) |
| 14 | **Multi-Step Analytical Reasoning Planner** | P1 | Resolved | Structured multi-step planner in `ask_isaac.py` executes & synthesizes multi-method diagnostic chains (Period Comparison + KPI Decomposition + Channel Ranking + Anomaly Detection) |
| 15 | **Persistent Inspectable Conversational Memory** | P1 | Resolved | `test_16_conversational_memory_across_followups` PASSED across 6 consecutive turns (exclude channel -> break down by market -> compare YoY -> +15% what-if -> save thread as blueprint) + Context Inspector UI |
| 16 | **Expanded Business Question Registry** | P1 | Resolved | Expanded `registry/business_questions/questions.yaml` to 36+ questions across all 16 business & marketing domains (Gemini remains unrestricted beyond registry) |
| 17 | **Expanded Multi-Step Blueprints & Run Comparison** | P1 | Resolved | `test_17_18_blueprints_reproducibility_and_non_destructive_transforms` PASSED (multi-step save from conversation/analysis, edit params/period/field remapping, run history & side-by-side comparison) |
| 18 | **Non-Destructive Data Preparation Pipeline** | P1 | Resolved | `test_17_18_blueprints_reproducibility_and_non_destructive_transforms` PASSED (dedupe, missing values, cast type, rename, AST-safe calculated columns, filter, aggregate, outlier cap, history & full revert to original upload) |
| 19 | **Rich Editable PowerPoint & Excel Reporting** | P1 | Resolved | `test_19_pptx_native_charts_and_metric_parity` PASSED (native editable PowerPoint charts + tables matching app numbers + audience narratives + branding + section ordering + Methodology & Assumptions appendix) |
| 20 | **Outcome-Based Automated Verification Suite** | P0 | Resolved | `pytest -v`: **25/25 PASSED** in ~60s across `test_isaac_backend.py`, `test_outcome_verification.py`, and `test_scale_benchmark.py` |

## Acceptance Criteria & Core Platform Status

| # | Capability | Status | Notes |
| :- | :--- | :--- | :--- |
| 1 | **Workspace (10 Modules, Navy/Blue/White)** | Operational | Branding: **Isaac — Always On Analytics**; `tsc -b && vite build` clean |
| 2 | **Scale (50k–150k+ rows via DuckDB/Parquet)** | Operational | 52k daily & 150k benchmark verified |
| 3 | **Deployment (GCP Cloud Run + GCS Mount)** | Deployed Live | Push to `ajafarey/isaac` `main` auto-triggers Cloud Build redeploy to `https://isaac-702560579217.us-east1.run.app` |
