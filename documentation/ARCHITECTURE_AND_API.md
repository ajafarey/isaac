# Isaac — Architecture, Versioned API & Ecosystem Interoperability Contracts

## 1. Core Architectural Guarantees
- **Separation of Intelligence from Computation:** LLMs select registered methodologies and summarize verified computed outputs using metadata-only payloads (`allow_raw_rows_to_llm = False`). All numerical findings originate from registered Python/DuckDB execution (`backend/analytics/*`).
- **Four Interconnected YAML Registries (`registry/`):**
  1. `registry/semantic_dictionary/concepts.yaml`
  2. `registry/metrics/kpis.yaml`
  3. `registry/business_questions/questions.yaml`
  4. `registry/methodologies/methods.yaml`
- **Unified 5-Layer `AnalysisResult` Contract:** Every mode (Explore, Ask Isaac, Analysis Studio, Blueprints, History, Reports) shares one canonical JSON structure containing Executive Summary, Supporting Evidence, Business Implications, Recommended Actions, Methodology/Diagnostics, Evidentiary Classification, and SHA-256 Provenance Hash.
- **Permissioned Agency (L0–L5):** Enforced server-side in `backend/core/permissions.py`. Levels L0 and L1 default enabled; L2–L5 default disabled and require explicit `authorizing_party` and `scope_description`, with full revocation and audit logging.

## 2. Versioned REST API (`/api/v1`)
Interactive OpenAPI documentation is served live at `/api/docs`.

| Domain | Endpoints |
| :--- | :--- |
| **System & Registries** | `GET /api/v1/health`, `GET /api/v1/registries` |
| **Projects & Context** | `GET/POST /api/v1/projects`, `PUT /api/v1/projects/{id}/context`, `POST /api/v1/projects/{id}/load-sample` |
| **Data & Joins** | `POST /api/v1/datasets/upload`, `GET /api/v1/datasets`, `GET /api/v1/datasets/{id}`, `GET /api/v1/datasets/{id}/rows`, `PUT /api/v1/datasets/{id}/mappings`, `POST /api/v1/datasets/join`, `DELETE /api/v1/datasets/{id}` |
| **Explore & Discovery** | `GET /api/v1/datasets/{id}/explore`, `POST /api/v1/datasets/{id}/discover` |
| **Analysis Studio & History** | `POST /api/v1/analytics/run`, `GET /api/v1/analyses`, `GET /api/v1/analyses/{id}`, `POST /api/v1/analyses/{id}/save` |
| **Ask Isaac** | `POST /api/v1/ask`, `GET /api/v1/conversations`, `GET /api/v1/conversations/{id}/messages` |
| **Scenario Lab** | `POST /api/v1/scenarios/template`, `POST /api/v1/scenarios/evaluate`, `POST /api/v1/scenarios/save`, `GET /api/v1/scenarios` |
| **Blueprints** | `GET /api/v1/blueprints`, `POST /api/v1/blueprints/from-analysis`, `PUT /api/v1/blueprints/{id}`, `POST /api/v1/blueprints/{id}/run` |
| **Reports & Validation** | `POST /api/v1/reports/export/xlsx`, `POST /api/v1/reports/export/pptx`, `GET /api/v1/analyses/{id}/export/csv`, `GET /api/v1/analyses/{id}/validation-package` |
| **Permissions & Settings** | `GET/POST /api/v1/permissions`, `POST /api/v1/permissions/{id}/revoke`, `GET /api/v1/permissions/audit`, `GET/PUT /api/v1/settings/llm`, `GET/POST /api/v1/kpis` |
| **Ecosystem Adapters** | `GET /api/v1/adapters`, `GET /api/v1/adapters/common-ground/brief/{project_id}/{analysis_id}`, `POST /api/v1/adapters/common-ground/context/{project_id}` |

## 3. Deployment Architecture
- **Frontend:** Deploy `frontend/` to **Vercel** (`vercel.json` included). Set `VITE_API_BASE` to the backend container URL when deployed separately, or serve unified via FastAPI.
- **Backend:** Deploy `docker/Dockerfile.backend` (or `docker-compose.yml`) to **Railway**, **Render**, **Fly.io**, or **GCP Cloud Run** with a persistent volume mounted at `/app/data`.
