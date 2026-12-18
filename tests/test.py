import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "models" / "lgbm_model_bundle.joblib"
DRIFT_SUMMARY_PATH = ROOT / "data" / "processed" / "evidently_drift_summary.json"


def test_champion_bundle_loads_and_scores_22_features():
    assert BUNDLE_PATH.exists(), f"Missing model bundle at {BUNDLE_PATH}"
    bundle = joblib.load(BUNDLE_PATH)

    assert "model" in bundle, "Expected 'model' key in bundle"
    model = bundle["model"]

    names = getattr(model, "feature_name_", None)
    if not names and hasattr(model, "booster_"):
        names = model.booster_.feature_name()

    assert names is not None and len(names) == 22, (
        f"Expected 22 model features, got {len(names) if names else None}"
    )

    dummy_X = pd.DataFrame(np.zeros((2, len(names))), columns=names)
    probs = model.predict_proba(dummy_X)[:, 1]
    assert probs.shape == (2,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_api_health_endpoint():
    from src.api import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200, f"Unexpected status: {resp.status_code} ({resp.text})"


@pytest.mark.skipif(
    not DRIFT_SUMMARY_PATH.exists(),
    reason="evidently_drift_summary.json not present in CI checkout",
)
def test_evidently_drift_summary_schema():
    data = json.loads(DRIFT_SUMMARY_PATH.read_text(encoding="utf-8"))
    assert "drift_share" in data
    assert "drifted_columns" in data
    assert 0.0 <= float(data["drift_share"]) <= 1.0
    assert isinstance(data["drifted_columns"], list)