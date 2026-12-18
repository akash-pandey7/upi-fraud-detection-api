# UPI Fraud Detection MLOps Pipeline & API

An end-to-end fraud detection service and automated monitoring pipeline trained on a 550K multi-channel banking dataset. It combines real-time FastAPI inference, Evidently drift detection, MLflow experiment tracking, and a business cost-aware Challenger-vs-Champion promotion gate—all reproducible via Docker Compose and verified with GitHub Actions CI.

## Architecture Overview

1. **Inference API (`src/api.py`)**: FastAPI service serving the 22-feature LightGBM Champion bundle (`models/lgbm_model_bundle.joblib`) with health checks and interactive Swagger docs (`/docs`).
2. **Drift Monitoring (`src/monitor_and_retrain.py`)**: Runs Evidently data drift checks against incoming transaction streams using a calibrated drift threshold of **`0.44`**.
3. **Cost-Aware Retraining Gate**: When drift crosses `0.44`, a Challenger model is trained and evaluated against the Champion. Promotion requires **both** superior PR-AUC **and** higher net savings (in INR).
4. **Experiment Tracking**: MLflow UI logs parameters, metrics, drift summaries, and artifacts under the `upi_fraud_mlops_monitoring` experiment.
5. **Containerization & CI**: Docker Compose orchestrates `api`, `mlflow`, and the on-demand `monitor` job; GitHub Actions runs `pytest` smoke tests and validates the Docker image build on every push.

## Verified Results

### 1. Drift Detection Gating (`drift_threshold = 0.44`)

| Stream Source | Drift Share | Drifted Columns | Retraining Triggered? | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `stream_normal` | `42.42%` | 12 | **No** (`retrain=False`) | Below threshold; no-op |
| `stream_drifted` | `45.45%` | 14 | **Yes** (`retrain=True`) | Adds `credit_score` and `is_late_night` |

### 2. Cost-Aware Promotion Gate Proof (`stream_drifted`)

Rather than promoting solely on statistical metrics, the gate enforces net business savings in INR:

| Model | PR-AUC | Net Savings (INR) | Decision |
| :--- | :---: | :---: | :--- |
| **Champion** (22 features) | `0.017700` | `INR 36,343,051.48` | Retained |
| **Challenger** | `0.019222` | `INR 35,621,000.72` | **Rejected** (higher PR-AUC, lower net savings) |

## Quickstart: Docker Compose (Recommended)

Make sure `mlruns/` exists before starting the stack so Docker bind-mounts a directory cleanly:

```powershell
if (-not (Test-Path "mlruns")) { New-Item -ItemType Directory -Path "mlruns" | Out-Null }
docker compose up --build -d api mlflow
docker compose ps
