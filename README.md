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
```

* **API Health Check:** `http://127.0.0.1:8000/health`
* **Swagger UI (Interactive Docs):** `http://127.0.0.1:8000/docs`
* **MLflow UI:** `http://127.0.0.1:5000` (check experiment `upi_fraud_mlops_monitoring`)

### Run Containerized Drift & Retraining Checks

```powershell
# Normal stream (expected: retrain=False)
docker compose --profile jobs run --rm monitor --stream-source stream_normal --drift-threshold 0.44

# Drifted stream (expected: retrain=True, evaluates Challenger vs. Champion)
docker compose --profile jobs run --rm monitor --stream-source stream_drifted --drift-threshold 0.44
```

Updated drift metadata is written to `data/processed/evidently_drift_summary.json`.

## Local Development (Without Docker)

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

> `PYTHONUTF8=1` is recommended on Windows to prevent Unicode encoding errors with the Rupee (`₹`) symbol.

## Testing & CI

Smoke tests in `tests/test.py` (discovered via `pytest.ini`) verify:

* The Champion bundle loads and scores a 22-feature DataFrame without shape errors.
* The FastAPI `/health` endpoint returns `200 OK`.
* `data/processed/evidently_drift_summary.json` contains valid `drift_share` and `drifted_columns` fields.

Run locally:

```powershell
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\python.exe -m pytest -v tests\test.py
```

On every push or pull request to `main`/`master`, `.github/workflows/ci.yml`:

1. Installs Python 3.12, `libgomp1` (for LightGBM), and dependencies.
2. Runs `py_compile` on `src/api.py` and `src/monitor_and_retrain.py`.
3. Executes `pytest -v tests/test.py`.
4. Builds the Docker image (`docker build -t upi-fraud-detection-api:ci .`).

## Project Structure

```text
├── .github/workflows/ci.yml      # GitHub Actions smoke tests & Docker build CI
├── data/processed/               # Drift summary outputs (evidently_drift_summary.json)
├── models/                       # Serialized 22-feature LightGBM bundle
├── src/
│   ├── api.py                    # FastAPI inference service
│   ├── monitor_and_retrain.py    # Evidently drift check & INR cost-gate retraining
│   ├── simulator.py              # Replay normal and drifted streams against the API and log predictions
│   ├── split_dataset.py          # Clean the raw dataset and split into training, validation, normal and drifted
│   └── train.py                  # Train the model
├── tests/test.py                 # Pytest smoke suite
├── Dockerfile
├── docker-compose.yml
├── pytest.ini                    # Discovers tests/test.py
└── requirements.txt
```
