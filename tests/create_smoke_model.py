from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "models" / "lgbm_model_bundle.joblib"
FEATURE_NAMES = [
    "transaction_amount",
    "account_balance",
    "credit_score",
    "has_loan",
    "emi_amount",
    "hour_sin",
    "hour_cos",
    "is_late_night",
    "amount_to_avg_ratio",
    "seconds_since_last_txn",
    "tx_count_1h",
    "balance_drain_ratio",
    "emi_to_balance_ratio",
    "is_first_time_merchant_cat",
    "account_type_code",
    "transaction_type_code",
    "transaction_direction_code",
    "merchant_category_code",
    "state_code",
    "loan_type_code",
    "channel_code",
    "kyc_status_code",
]


def main() -> None:
    if BUNDLE_PATH.exists():
        return

    X = pd.DataFrame(
        np.arange(8 * len(FEATURE_NAMES), dtype=np.float32).reshape(8, -1),
        columns=FEATURE_NAMES,
    )
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    model = lgb.LGBMClassifier(
        n_estimators=2,
        min_child_samples=1,
        num_leaves=3,
        random_state=42,
        verbosity=-1,
    )
    model.fit(X, y)

    BUNDLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_names": FEATURE_NAMES,
            "categorical_cols": [],
            "category_mappings": {},
            "threshold": 0.5,
            "metrics": {},
        },
        BUNDLE_PATH,
    )


if __name__ == "__main__":
    main()
