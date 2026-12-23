# Multi-stage production Dockerfile for Google Cloud Run (unified React UI + FastAPI/DuckDB backend)
FROM node:22-slim AS frontend-build
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend ./
RUN npm run build

FROM python:3.12-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ISAAC_DATA_DIR=/app/data/isaac \
    ISAAC_STORAGE_MODE=gcs_mount \
    PORT=8080

COPY pyproject.toml README.md ./
COPY backend ./backend
COPY registry ./registry
COPY blueprints ./blueprints
COPY adapters ./adapters
COPY sample_data ./sample_data
COPY --from=frontend-build /frontend/dist ./frontend/dist

RUN pip install --no-cache-dir -e . && python -m sample_data.generate_fixtures

EXPOSE 8080

CMD ["sh", "-c", "uvicorn backend.api.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
