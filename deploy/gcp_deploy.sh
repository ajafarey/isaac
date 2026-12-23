#!/usr/bin/env bash
# Deploy Isaac (unified React UI + FastAPI/DuckDB backend) to Google Cloud Run
# Pre-configured for GCP Project: media-suite-518602 | GCS Bucket: media-suite-ajafarey
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:-media-suite-518602}"
REGION="${GCP_REGION:-us-east1}"
SERVICE_NAME="${CLOUD_RUN_SERVICE:-isaac}"
GCS_BUCKET="${GCS_BUCKET:-media-suite-ajafarey}"
ACCESS_PASSWORD="${ISAAC_ACCESS_PASSWORD:?Set ISAAC_ACCESS_PASSWORD before deploying publicly}"
GEMINI_KEY="${GEMINI_API_KEY:-}"

gcloud config set project "${PROJECT_ID}"

gcloud run deploy "${SERVICE_NAME}" \
  --source . \
  --region "${REGION}" \
  --allow-unauthenticated \
  --memory 4Gi \
  --cpu 2 \
  --min-instances 0 \
  --max-instances 1 \
  --timeout 300 \
  --execution-environment gen2 \
  --add-volume "name=isaac-storage,type=cloud-storage,bucket=${GCS_BUCKET}" \
  --add-volume-mount "volume=isaac-storage,mount-path=/app/data" \
  --set-env-vars "ISAAC_DATA_DIR=/app/data/isaac,ISAAC_STORAGE_MODE=gcs_mount,ISAAC_ACCESS_PASSWORD=${ACCESS_PASSWORD},GEMINI_API_KEY=${GEMINI_KEY}"
