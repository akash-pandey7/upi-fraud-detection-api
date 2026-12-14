import json
import time
from pathlib import Path
from typing import Any
import joblib
import numpy as np
from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = PROJECT_ROOT / "models" / "lgbm_model_bundle.joblib"
DRIFT_LOG_PATH = PROJECT_ROOT / "data" / "processed" / "api_background.jsonl"

app = FastAPI(
    title = "UPI & Banking Fraud Inference API",
    version = "1.0.0",
    description = "Low-latency LightGBM fraud scoring service with native TreeSHAP top-3 explanations.",
)

class TransactionPayload(BaseModel):
    transaction_id: str = Field(..., min_length=1)
    transaction_amount: float = Field(..., ge=0.0)
    account_balance: float = Field(..., ge=0.0)
    credit_score: float = Field(650.0, ge=300.0, le=900.0)
    has_loan: int = Field(0, ge=0, le=1)
    emi_amount: float = Field(0.0, ge=0.0)
    hour_sin: float
    hour_cos: float
    is_late_night: int = Field(0, ge=0, le=1)
    amount_to_avg_ratio: float = Field(1.0, ge=0.0)
    seconds_since_last_txn: float = Field(86400.0, ge=0.0)
    tx_count_1h: int = Field(1, ge=1)
    balance_drain_ratio: float = Field(0.0, ge=0.0, le=1.0)
    emi_to_balance_ratio: float = Field(0.0, ge=0.0)
    is_first_time_merchant_cat: int = Field(0, ge=0, le=1)

class ShapReason(BaseModel):
    feature: str
    shap_value: float
    feature_value: float

class PredictionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    is_flagged: bool
    threshold_used: float
    top_3_contributing_features: list[ShapReason]
    latency_ms: float

def _load_bundle(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Model bundle not found at {path}. Run src/train.py first.")
    bundle = joblib.load(path)
    model = bundle.get("model")
    if model is None or not hasattr(model, "booster_"):
        raise ValueError("Bundle is missing a fitted LightGBM model with booster_.")
    return bundle

BUNDLE = _load_bundle(BUNDLE_PATH)
BOOSTER = BUNDLE["model"].booster_
FEATURE_NAMES: list[str] = list(BUNDLE["feature_names"])
CATEGORY_MAPPINGS: dict[str, dict[str, int]] = BUNDLE.get("category_mappings", {})
THRESHOLD: float = float(BUNDLE.get("threshold", 0.5))

CODE_TO_RAW_FIELD = {
    f"{col}_code": col for col in BUNDLE.get("categorical_cols", [])
}


def _build_feature_vector(tx: TransactionPayload) -> np.ndarray:
    payload = tx.model_dump()
    row = np.empty((1, len(FEATURE_NAMES)), dtype=np.float32)

    for idx, feat in enumerate(FEATURE_NAMES):
        if feat in CODE_TO_RAW_FIELD:
            direct_code = payload.get(feat)
            if direct_code is not None:
                row[0, idx] = float(direct_code)
            else:
                raw_col = CODE_TO_RAW_FIELD[feat]
                raw_val = str(payload.get(raw_col, "none"))
                mapping = CATEGORY_MAPPINGS.get(raw_col, {})
                row[0, idx] = float(mapping.get(raw_val, -1))
        else:
            val = payload.get(feat, 0.0)
            row[0, idx] = float(0.0 if val is None else val)

    return row


def _top_k_shap(x_row: np.ndarray, k: int = 3) -> list[ShapReason]:
    # pred_contrib=True returns shape (1, n_features + 1); last column is expected base value
    contrib = BOOSTER.predict(x_row, pred_contrib=True)[0, :-1]
    top_indices = np.argsort(np.abs(contrib))[::-1][:k]
    return [
        ShapReason(
            feature=FEATURE_NAMES[i],
            shap_value=round(float(contrib[i]), 5),
            feature_value=round(float(x_row[0, i]), 5),
        )
        for i in top_indices
    ]


def _append_prediction_log(record: dict[str, Any]) -> None:
    DRIFT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with DRIFT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "num_features": len(FEATURE_NAMES),
        "threshold": THRESHOLD,
        "bundle_metrics": BUNDLE.get("metrics", {}),
    }

@app.get("/")
def root() -> dict[str, str]:
    return {"service": "UPI & Banking Fraud Inference API", "docs": "/docs", "health": "/health"}

@app.post("/predict", response_model=PredictionResponse)
def predict(tx: TransactionPayload, background_tasks: BackgroundTasks) -> PredictionResponse:
    start = time.perf_counter()
    try:
        x_row = _build_feature_vector(tx)
        prob = float(BOOSTER.predict(x_row)[0])
        is_flagged = prob >= THRESHOLD
        top_reasons = _top_k_shap(x_row, k=3) if is_flagged else []
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    background_tasks.add_task(
        _append_prediction_log,
        {
            "transaction_id": tx.transaction_id,
            "fraud_probability": round(prob, 6),
            "is_flagged": int(is_flagged),
            "latency_ms": latency_ms,
            **{name: float(x_row[0, i]) for i, name in enumerate(FEATURE_NAMES)},
        },
    )

    return PredictionResponse(
        transaction_id=tx.transaction_id,
        fraud_probability=round(prob, 6),
        is_flagged=is_flagged,
        threshold_used=THRESHOLD,
        top_3_contributing_features=top_reasons,
        latency_ms=latency_ms,
    )