# Isaac — Always On Analytics | Persistent Implementation Tracker

**Repository:** `c:/Users/aounj/OneDrive/Documents/AJ1/isaac` (`https://github.com/ajafarey/isaac`, branch `main`)  
**Live Cloud Run URL:** `https://isaac-702560579217.us-east1.run.app` (GCP Project: `media-suite-518602` | Region: `us-east1` | GCS Bucket: `media-suite-ajafarey` mounted at `/app/data`)  
**Local Server URL (when running):** `http://127.0.0.1:8010` (LAN: `http://<local-ip>:8010`)  
**Last Verified:** 2026-12-28 (**48/48** `pytest` passing | `tsc -b && vite build` clean | Live **`gemini-3.8-flash`** verified | ALL 6 Priorities Complete)

---

## 1. Completed Functionality

### Core Platform & Workspace (10 Operational Modules)
- **Branding & UI:** Navy / Blue / White analytical workspace branded **Isaac — Always On Analytics** across all 10 modules (`Home`, `Data`, `Explore`, `Ask Isaac`, `Analysis Studio`, `Scenario Lab`, `Blueprints`, `Reports`, `History`, `Settings`).
- **Four Interconnected YAML Registries:** Semantic dictionary (`registry/semantic_dictionary/`), Marketing & Owned-Channel KPIs (`registry/metrics/`, including Email/SMS KPIs), 36 Business Questions across 16 domains (`registry/business_questions/questions.yaml`), and 22+ Registered Analytical Methodologies (`registry/methodologies/`).
- **Scale & Storage:** DuckDB + Parquet columnar engine verified on 52k-row daily campaign dataset and 150k-row benchmark (`<1.2s` profiling), server-side pagination/sorting/search, and GCS-mount-safe SQLite (`ISAAC_STORAGE_MODE=gcs_mount` -> `journal_mode=DELETE`).
- **Cloud Deployment:** Multi-stage `Dockerfile` (Node frontend build + Python FastAPI backend) deployed on Google Cloud Run with continuous deploy from `ajafarey/isaac` `main` and passcode access gate (`ISAAC_ACCESS_PASSWORD`).

### Director Audit Remediation — All 20 P0/P1 Items Completed & Verified
| # | Audit Item | Priority | Status | Verification Evidence |
| :- | :--- | :--- | :--- | :--- |
| 1 | **Exact Model Transfer into Scenario Lab** | P0 | Complete | `test_01_02_equation_transfer_exact_and_negative_coefficients` PASSED (`predict_from_transferable_model` matches Scenario Lab `<1e-4`; preserves negative coefficients, nonlinear transforms, interactions, lags, operating ranges & fixed explanatory variables) |
| 2 | **Centralized Analytical Filtering Layer** | P0 | Complete | `test_05_06_07_kpi_decomp_filtering_and_date_selection` PASSED (enforced pre-execution across all modules; `applied_context` displayed in UI & exports) |
| 3 | **Automatic Period Selection (Latest Complete)** | P0 | Complete | `test_05_06_07_kpi_decomp_filtering_and_date_selection` PASSED (defaults to latest complete period, flags incomplete trailing periods, resolves multi-year months, YoY support) |
| 4 | **Centralized Assumption Management** | P0 | Complete | `backend/core/assumptions.py` + UI Disclosed Assumptions panel + automatic `Simulated` classification enforcement |
| 5 | **Honest 3-Mode CLV Engine** | P0 | Complete | `test_11_clv_observed_customer_mode_vs_aggregate_simulated` PASSED (`Observed` customer LTV exact `$175.00`; `Estimated` cohort model; aggregate campaign data strictly `Simulated`) |
| 6 | **Cross-Media Reach & Frequency Audit** | P0 | Complete | `test_13_reach_population_overlap_frequency_reconcile` PASSED (removed `1.35x` hack; multi-date safeguard; exact independence reconciliation & bounds-only fallback) |
| 7 | **Geo-Lift & Experimental Design Integrity** | P0 | Complete | `test_12_geolift_known_lift_null_scenario_and_strict_preconditions` PASSED (missing design rejected 400; +15% lift recovered; 0% null near zero; strict `Experimentally supported` gate) |
| 8 | **Post-LLM Deterministic Numerical Verifier** | P0 | Complete | `test_14_15` + live Gemini verification PASSED (rejects invented numbers & `%`-vs-`pp` confusion; retries once then reverts to computed summary) |
| 9 | **KPI Decomposition Validation** | P0 | Complete | `test_05_06_07` PASSED (`reconciled` / `partial_residual` / `unavailable`; never reports `0.0` error when unavailable; View A vs View B strictly separated) |
| 10 | **Model Evaluation, Leakage Guard & Baselines** | P0 | Complete | `test_08` + `detect_target_leakage` + chronological 3-way Train/Val/Holdout splits + baseline RMSE comparisons |
| 11 | **Project Isolation & Elevated Permissions** | P0 | Complete | `test_20_permission_enforcement_and_project_isolation` PASSED (`403` on cross-project reads/joins/exports; privileged role & named authorizer required for L2–L5; L2–L5 disabled by default) |
| 12 | **Outbound LLM Privacy & Credential Hygiene** | P0 | Complete | `backend/core/privacy.py` scrubs PII, `AIza*`/`AQ.*` keys, and raw rows; API keys read strictly from backend env / `.env` (gitignored) |
| 13 | **Live Gemini 3.5+ / 3.8 / 4.x Integration** | P1 | Complete | Upgraded default to **`gemini-3.8-flash`** + fallback chain (`3.8 -> 3.7 -> 3.6 -> 3.5 -> 3.5-flash-lite`) + live Settings model selector (3.5+ & 4.x). Verified live `gemini_assisted` end-to-end (`10/10` and `4/4` verified claims). |
| 14 | **Multi-Step Analytical Reasoning** | P1 | Complete | Live Gemini 3.8 Flash & deterministic planner execute & synthesize multi-step diagnostic chains into one `AnalysisResult` |
| 15 | **Persistent Inspectable Conversational Memory** | P1 | Complete | `test_16_conversational_memory_across_followups` + live Turn 2 verification PASSED (`session_context_json` + UI Context Inspector + reset) |
| 16 | **Expanded Business Question Registry** | P1 | Complete | 36 structured questions across all 16 domains in `registry/business_questions/questions.yaml` (Gemini remains unrestricted) |
| 17 | **Expanded Multi-Step Blueprints & Run Comparison** | P1 | Complete | `test_17_18` PASSED (save multi-step from conversation/analysis, edit params/period/field remapping, `blueprint_runs` history & side-by-side comparison) |
| 18 | **Non-Destructive Data Preparation** | P1 | Complete | `test_17_18` PASSED (`backend/ingestion/transforms.py` + `Data -> Prepare` UI: dedupe, missing values, type cast, rename, AST-safe calculated columns, filter, aggregate, outlier cap, history & full revert to original upload) |
| 19 | **Rich Editable PowerPoint & Excel Reports** | P1 | Complete | `test_19_pptx_native_charts_and_metric_parity` PASSED (native editable PowerPoint charts + tables matching app numbers, audience narratives, section ordering, branding, Methodology & Assumptions appendices, live Excel formulas) |
| 20 | **Outcome-Based Automated Verification Suite** | P0 | Complete | `pytest -v`: **25/25 PASSED** across `test_isaac_backend.py`, `test_outcome_verification.py`, and `test_scale_benchmark.py` |

---

## 2. Agreed Product Direction & Prioritized Build Roadmap

**Product Positioning:** Out-of-the-box **Always-On Intelligence Layer** deployable for any client (per-client isolated GCP Client Arcs handled by WPP infra via Isaac's portable container), fully compatible with **Newton Research** and human data scientists via Validation Packages and transparent methodology.

### Priority 1 — Engineer (Disparate Dataset Unification & Joining) — COMPLETED & VERIFIED (2026-12-27)
- **Delivered:** `backend/ingestion/engineer.py`, `join_recipes` SQLite table, 4 REST endpoints (`/api/v1/engineer/{suggest,execute,recipes,recipes/{id}/run}`), Ask Isaac NL joining, and `Data → Engineer (Multi-Join)` UI tab.
- **Capabilities Verified (`tests/test_priority1_engineer.py` — 3/3 PASSED):** 2–6 disparate dataset unification, composite keys, date grain alignment (`day`/`week`/`month`/`quarter`), US state abbreviation/name normalization, additive vs. non-additive pre-aggregation, channel column prefixing, per-step & end-to-end inflation audit, saved reusable recipes, and `403` cross-project isolation.
- **Director Review Artifact:** `priority_1_engineer_review.md`
- **Backlog (Deferred):** Drag-and-drop Visual Node Canvas for Engineer & Blueprints.

### Priority 2 — Clustering, Classification & PCA ↔ SyntheticUSA Bidirectional Bridge — COMPLETED & VERIFIED (2026-12-27)
- **Delivered:** Optimal-k (`auto_k` silhouette/elbow) clustering + PCA loadings in `backend/analytics/segmentation.py`, dedicated `pca_factor_analysis`, multi-class & auto-tiered `lookalike_classification` vs. Majority-Class Baseline in `backend/analytics/predictive.py`, Ask Isaac NL routing, bidirectional `adapters/ecosystem.py` (v1.0.0 SyntheticUSA Census PUMS spine + Common Ground `ClientCompany`/`FeedContribution`), 6 REST endpoints (`/api/v1/adapters/synthetic-usa/*`), automatic SyntheticUSA Census TAM grounding inside `reach_frequency_analysis`, and Settings + Result Action Bar export/sync UI.
- **Capabilities Verified (`tests/test_priority2_clustering_syntheticusa.py` — 4/4 PASSED):** Exact `k=3` recovery (`silhouette > 0.60`), `>=90%` top-2 PC variance capture, `>=85%` 3-class accuracy beating baseline, exact FIPS/age/income spine harmonization, offline fallback + mocked live `POST /api/score`, JSON & Parquet TAM ingestion, exact Sainsbury Reach/Frequency reconciliation from synced SyntheticUSA TAM, Common Ground `ClientCompany` sync, and `403` cross-project isolation.
- **Director Review Artifact:** `priority_2_clustering_syntheticusa_review.md`

### Priority 3 — Live Ad-Platform, Owned-Channel & Warehouse Connectors — COMPLETED & VERIFIED (2026-12-27)
- **Delivered:** Declarative 17-platform catalog (`registry/connectors/connectors.yaml`), `data_connections` + `connector_sync_runs` tables (`backend/storage/database.py`), live & sandbox runtime engine (`backend/connectors/engine.py`), 7 REST endpoints (`/api/v1/connectors/*`), and `Data → Connectors (17)` UI (`frontend/src/components/ConnectorsPanel.tsx`).
- **Platforms Covered (17):** Cloud Warehouses (`BigQuery`, `Snowflake`, `Databricks`), Paid Media (`Meta Ads`, `Google Ads`, `DV360`, `CM360`, `TikTok Ads`, `LinkedIn Ads`, `Amazon Ads`, `The Trade Desk`), Owned & Commerce (`Klaviyo`, `Braze`, `SFMC`, `Attentive`, `Shopify`, `GA4`).
- **Capabilities Verified (`tests/test_priority3_connectors.py` — 4/4 PASSED):** All 17 platforms + public API metric catalogs, governed read-only SQL pushdown (blocks DDL/DML & stacked queries), zero-secret SQLite config guard, mocked live BigQuery/Meta/Klaviyo HTTP syncs, cross-project `403` isolation, and end-to-end Meta + Klaviyo + Shopify sync → Priority 1 Engineer unification with 0% inflation.
- **Director Review Artifact:** `priority_3_connectors_review.md`

### Priority 4 — Advanced Marketing Science (Progressive, Compatible with Newton) — COMPLETED & VERIFIED (2026-12-27)
- **Delivered:** `backend/analytics/advanced_science.py` adding 6 new registered methodologies (bringing Isaac to **31 methodologies**): `bayesian_mmm` (multi-chain MCMC with 90% credible intervals, R-hat/ESS, experiment calibration priors & Scenario Lab transfer), `causal_dml_hte` (5-fold cross-fitted Chernozhukov DML ATE + R-Learner Causal Forest CATE + propensity overlap check), `shap_feature_attribution` (Boosted Trees + exact efficiency-preserving signed SHAP & local Waterfall), `survival_bgnbd_clv` (Kaplan-Meier Greenwood 95% CI + BG/NBD probabilistic P(Alive) & future CLV), `experiment_power_planner` (empirical MDE & sample/duration planner), and `clean_room_reach_curve` (concave reach saturation transferable to Scenario Lab via `Exponential Reach`).
- **Newton Research Compatibility:** Upgraded `build_validation_package` (`backend/reporting/exporter.py`) to include `advanced_science_metadata` (MCMC convergence, calibration priors, DML positivity, SHAP efficiency error, BG/NBD parameters, PySR availability).
- **Capabilities Verified (`tests/test_priority4_advanced_science.py` — 5/5 PASSED):** Ground-truth Bayesian MMM + calibration + Scenario Lab transfer, confounded DML ATE + CATE moderation recovery, exact Shapley additivity (`<1e-4`) + signed directions, strict `400` precondition rejections (missing treatment / aggregate CLV), monotonic KM curve & Power Planner, exact reach curve recovery (`R² > 0.99`), and Ask Isaac NL routing.
- **Director Review Artifact:** `priority_4_advanced_science_review.md`

### Priority 5 — Enterprise Hardening & Backlog — COMPLETED & VERIFIED (2026-12-27)
- **Delivered:** WPP SSO / Google Cloud IAP identity passthrough & 4-tier RBAC (`backend/core/auth.py`, `GET /api/v1/auth/me`), Cloud SQL PostgreSQL metadata adapter (`ISAAC_DATABASE_URL`, `translate_sqlite_to_postgres_sql`, `[enterprise]` extra in `pyproject.toml`), permissioned L2–L5 Scheduled Monitoring & Autonomous Discovery Runner (`backend/core/scheduler.py`, `scheduled_jobs`/`scheduled_job_runs`, live revocation enforcement), pure-Python Direct Native PDF 1.4 Report Exporter (`backend/reporting/pdf_exporter.py`, `POST /api/v1/reports/export/pdf`), and interactive drag-and-drop **Visual Node Canvas** (`frontend/src/components/VisualNodeCanvas.tsx`) integrated into Engineer & Blueprints.
- **Capabilities Verified (`tests/test_priority5_enterprise.py` — 4/4 PASSED):** Google IAP/SSO RBAC resolution & enforcement, PostgreSQL bind translation & `/health` storage telemetry, L3 schedule RBAC/grant/alerting/immediate-revocation blocking, and valid `%PDF-1.4` native PDF output with project isolation.
- **Director Review Artifact:** `priority_5_enterprise_review.md`

### Priority 6 — L5 Digital Activation & Investment Execution Hub (16 Outbound Platforms) — COMPLETED & VERIFIED (2026-12-28)
- **Delivered:** Declarative 16-platform outbound registry (`registry/activations/activations.yaml`), `activation_proposals` SQLite/Postgres table, full request/rollback compiler & governance engine (`backend/activation/engine.py`), 8 REST endpoints (`/api/v1/activations/*`), 1-click **Scenario Lab → Propose L5 Activations** batch push, and interactive **Activation Hub UI** (`frontend/src/components/ActivationHubPanel.tsx`).
- **Platforms Connected (16):** Paid Media (`Meta Ads v21`, `Google Ads v18`, `TikTok v1.3`, `LinkedIn`, `Amazon Ads v3`), Programmatic DSP (`DV360 v3`, `The Trade Desk v3`), Owned/Lifecycle (`Klaviyo`, `Braze`, `Attentive`, `SFMC`), Investment Planning & Agency Contracts (`BigQuery Investment Mart`, `Google Sheets Flowchart`, `Slack/Teams Approval Webhook`, `MediaOS/Common Ground/SyntheticUSA Push`, `Mediaocean Prisma / WPP Open / Linear TV Flighting IO Contracts`).
- **Capabilities Verified (`tests/test_priority6_activation.py` — 3/3 PASSED):** Exact request & rollback compilation across all 16 platforms (Meta cents, Google Ads/DV360 micros), `+/-25%` spend guardrail enforcement, Director RBAC approval requirement, active L5 permission grant & immediate revocation halt (`403`), zero-secret SQLite persistence, mocked live HTTP execution, Scenario Lab 5-channel + BigQuery + Slack auto-mapping, and cross-project `403` isolation.
- **Director Review Artifact:** `priority_6_activation_review.md`

---

## 3. Exact Instructions to Resume Development Tomorrow (After Reboot)

All code, registries, tests, and this tracker are committed and pushed to `https://github.com/ajafarey/isaac` (`main`). Your local Gemini key is persisted safely in the gitignored `c:\Users\aounj\OneDrive\Documents\AJ1\isaac\.env` file.

### Step 1 — Open Terminal in the Isaac Repository
```powershell
Set-Location "c:\Users\aounj\OneDrive\Documents\AJ1\isaac"
git status
git log -n 5 --oneline
```

### Step 2 — Start the Local Isaac Server (Backend + Built Frontend)
```powershell
Set-Location "c:\Users\aounj\OneDrive\Documents\AJ1\isaac"
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8010
```
- Open in browser: **http://127.0.0.1:8010**
- Verify live Gemini status: **http://127.0.0.1:8010/api/v1/health** (should show `"llm_provider": "gemini"`, `"llm_ready": true`, `"credential_source": "backend_env"`).

### Step 3 — Run the Full Automated Verification Suite
```powershell
Set-Location "c:\Users\aounj\OneDrive\Documents\AJ1\isaac"
.\.venv\Scripts\python.exe -m pytest -v
```
- Expected result: **48 passed** in ~95 seconds.

### Step 4 — Rebuild Frontend (only needed after editing `frontend/src/*`)
```powershell
Set-Location "c:\Users\aounj\OneDrive\Documents\AJ1\isaac\frontend"
npm.cmd run build
```
*(Use `npm.cmd` on Windows PowerShell 5.1.)*

### Step 5 — Deploy Any New Changes to Cloud Run
```powershell
git -C "c:\Users\aounj\OneDrive\Documents\AJ1\isaac" add <changed_files>
git -C "c:\Users\aounj\OneDrive\Documents\AJ1\isaac" commit -m "Describe change"
git -C "c:\Users\aounj\OneDrive\Documents\AJ1\isaac" push origin main
```
Pushing to `main` automatically triggers Google Cloud Build to rebuild and redeploy `https://isaac-702560579217.us-east1.run.app`.
