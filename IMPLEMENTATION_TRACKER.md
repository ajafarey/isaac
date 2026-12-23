# Isaac — Always On Analytics | Persistent Implementation Tracker

**Repository:** `c:/Users/aounj/OneDrive/Documents/AJ1/isaac` (`https://github.com/ajafarey/isaac`, branch `main`)  
**Live Cloud Run URL:** `https://isaac-702560579217.us-east1.run.app` (GCP Project: `media-suite-518602` | Region: `us-east1` | GCS Bucket: `media-suite-ajafarey` mounted at `/app/data`)  
**Local Server URL (when running):** `http://127.0.0.1:8010` (LAN: `http://<local-ip>:8010`)  
**Last Verified:** 2026-12-23 (**25/25** `pytest` passing | `tsc -b && vite build` clean | Live **`gemini-3.8-flash`** verified end-to-end)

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

## 2. Outstanding Tasks & Next Priorities

1. **Cloud Run `GEMINI_API_KEY` Variable (2-minute manual step):**
   - In Google Cloud Console → **Cloud Run** → **isaac** → **Edit & deploy new revision** → **Variables & Secrets** → add `GEMINI_API_KEY` with your active AI Studio key → click **Deploy** so the live cloud URL runs `gemini-3.8-flash` (local `.env` already has it).
2. **Refresh Code Audit Bundle (optional, for Director re-audit):**
   - Regenerate `documentation/ISAAC_CODE_AUDIT_BUNDLE.md` if your Director wants a fresh full-code snapshot reflecting all 20 remediated items.
3. **Interactive Browser Walkthrough / Demo Polish:**
   - Test a live demo run on `https://isaac-702560579217.us-east1.run.app` (Ask Isaac multi-step Q&A, Data -> Prepare reversible transforms, Scenario Lab transferred model, Blueprints run comparison, and PPTX export with native charts).
4. **Future Phase 7 / Phase 8 Roadmap Enhancements (when ready):**
   - Optional heavy statistical extras in `pyproject.toml`: Bayesian MCMC MMM (`pymc-marketing`), symbolic regression (`pysr`), `xgboost`/`lightgbm`, causal forests (`econml`/`doubleml`).
   - Enterprise connectors: BigQuery / Snowflake / Databricks governed SQL adapters, Meta Ads / DV360 / Google Ads API ingestion connectors.
   - Live ecosystem adapters: Common Ground context sync, Synthetic USA Census population & segment denominators, Newton Research validation API handoff.
   - Multi-user SSO / RBAC (Google Identity / Okta / WPP IAM) & PostgreSQL migration when moving from solo demo to multi-team enterprise deployment.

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
- Expected result: **25 passed** in ~60 seconds.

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
