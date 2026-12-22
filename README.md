# Isaac — Analytics & Decision-Support Platform

Isaac is an open-source-first, modular analytics, marketing science, and decision-support platform that separates **language intelligence** (intent parsing, methodology selection, interpretation) from **deterministic computational execution** (DuckDB, Parquet, SciPy, Statsmodels, Scikit-learn, optimization, causal inference).

## Architecture

- **Four Interconnected Registries (`registry/`):**
  - `registry/semantic_dictionary/` — Business terminology, synonyms, units, aggregation rules
  - `registry/metrics/` — Marketing & business KPIs with safe ratio recalculation from base totals
  - `registry/business_questions/` — Extensible mapping from business questions to candidate methodologies
  - `registry/methodologies/` — Declarative methodology specs (library, function, inputs, preconditions, checks, limitations)
- **Three Interaction Modes:**
  - **Explore** — Instant automated dataset profiling, KPIs, trends, eligibility matrix, and **Discovery Engine**
  - **Ask Isaac** — Split-pane conversational analytics powered by a provider-independent orchestrator (Gemini default + OpenAI/Anthropic/Ollama/Deterministic fallback)
  - **Run (Analysis Studio & Scenario Lab)** — Point-and-click execution across descriptive, diagnostic, KPI decomposition, regression, equation discovery, forecasting, ML, segmentation, optimization, Monte Carlo simulation, and marketing science
- **Permissioned Agency (L0–L5):** Backend-enforced permission matrix by organization, client, project, dataset, user, and capability.

## Quick Start (Local)

```powershell
# 1. Install Python backend dependencies
.\.venv\Scripts\python.exe -m pip install -e .

# 2. Generate synthetic benchmark datasets (3-year weekly MMM + 50k-row daily campaign/geo/creative)
.\.venv\Scripts\python.exe -m sample_data.generate_fixtures

# 3. Build React frontend
cd frontend
npm.cmd install
npm.cmd run build
cd ..

# 4. Run Isaac (serves API + built React UI on http://127.0.0.1:8010)
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8010

# 5. Run automated verification suite
.\.venv\Scripts\python.exe -m pytest -v
```
