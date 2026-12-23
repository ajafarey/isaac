# Deploying Isaac to Google Cloud Run (`media-suite-518602`)

Isaac packages both the **React UI** and **FastAPI + DuckDB backend** into the root multi-stage [`Dockerfile`](../Dockerfile), pre-configured for **GCP Cloud Run** with persistent Cloud Storage (`media-suite-ajafarey`) and passcode protection.

## Option A — 1-Click Deploy in the Google Cloud Console (No CLI Required)

1. Open **https://console.cloud.google.com/run/create?project=media-suite-518602**
2. Select **GitHub** ("Continuously deploy from a repository") $\rightarrow$ click **Set up with Cloud Build** $\rightarrow$ select **`ajafarey/isaac`**, branch **`main`**, Build Type: **Dockerfile** (`/Dockerfile`).
3. **Service name:** `isaac` | **Region:** same region as your `media-suite-ajafarey` bucket (e.g. `us-east1`).
4. **Authentication:** Select **Allow public access** *(Isaac's built-in `ISAAC_ACCESS_PASSWORD` login screen protects the app so you can demo from any browser; when moving to WPP GCP, remove the passcode and enable Cloud IAP SSO).*
5. Expand **Container(s), Volumes, Networking, Security**:
   - **Container tab → Capacity:** Memory = **`4 GiB`**, CPU = **`2`**, Request timeout = **`300`** seconds.
   - **Container tab → Scaling:** Minimum instances = **`0`** (set to `1` temporarily on major demo days for zero cold-start), Maximum instances = **`1`**.
   - **Container tab → Variables & Secrets:** Add:
     - `ISAAC_ACCESS_PASSWORD` = `<choose-a-strong-demo-passcode>`
     - `ISAAC_DATA_DIR` = `/app/data/isaac`
     - `ISAAC_STORAGE_MODE` = `gcs_mount`
     - `GEMINI_API_KEY` = `<optional-gemini-key>`
   - **Volumes tab:** Add Volume $\rightarrow$ Type: **Cloud Storage bucket** $\rightarrow$ Name: `isaac-storage` $\rightarrow$ Bucket: **`media-suite-ajafarey`**.
   - **Container tab → Volume Mounts:** Mount `isaac-storage` at **`/app/data`**.
6. Click **Create**. Cloud Build compiles the React frontend + Python backend (~3–4 minutes) and outputs your live HTTPS URL (`https://isaac-xxxx.run.app`).

## Option B — Single-Command CLI Deploy
```bash
export ISAAC_ACCESS_PASSWORD="your-demo-passcode"
export GEMINI_API_KEY="optional-gemini-key"
bash deploy/gcp_deploy.sh
```
