import json
import joblib
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "is_fraud"
AMOUNT_COL = "transaction_amount"

NUMERIC_FEATURES = [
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
]

CATEGORICAL_CODE_FEATURES = [
    "account_type_code",
    "transaction_type_code",
    "transaction_direction_code",
    "merchant_category_code",
    "state_code",
    "loan_type_code",
    "channel_code",
    "kyc_status_code",
]

FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_CODE_FEATURES

def optimize_threshold_by_cost(y_true: np.ndarray, y_probs: np.ndarray, amounts: np.ndarray, fp_friction_rate: float = 0.02, fixed_review_cost: float = 15.0,) -> dict:
    """
    Finds the probability threshold that minimizes total financial loss:
    - False Negative (Missed Fraud): 100% of transaction_amount lost.
    - False Positive (False Decline): 2% of transaction_amount + ₹15 step-up/OTP friction cost.
    Compares optimal threshold against the naive 0.50 cutoff to quantify exact savings.
    """
    thresholds = np.linspace(0.005, 0.50, 200)
    
    def compute_loss(thresh: float)-> float:
        preds = (y_probs >= thresh).astype(int)
        fn_mask = (y_true == 1) & (preds == 0)
        fp_mask = (y_true == 0) & (preds == 1)
        
        fn_loss = np.sum(amounts[fn_mask])  # 100% of transaction_amount lost
        fp_loss = np.sum(amounts[fp_mask] * fp_friction_rate + fixed_review_cost)
        return float(fn_loss + fp_loss)
    
    default_loss = compute_loss(0.50)
    losses = [compute_loss(t) for t in thresholds]
    best_idx = int(np.argmin(losses))
    opt_thresh = float(thresholds[best_idx])
    opt_loss = float(losses[best_idx])
    
    savings_vs_default = default_loss - opt_loss
    
    return {
        "optimal_threshold": round(opt_thresh, 4),
        "optimal_loss": round(opt_loss, 2),
        "default_loss": round(default_loss, 2),
        "savings_vs_default_inr": round(savings_vs_default, 2),
    }

def train_model():
    print("1. Loading training and validation datasets...")
    train_df = pd.read_parquet(DATA_DIR / "training.parquet")
    val_df = pd.read_parquet(DATA_DIR / "validation.parquet")
    
    available_features = [c for c in FEATURE_COLS if c in train_df.columns]
    cat_features = [c for c in CATEGORICAL_CODE_FEATURES if c in available_features]
    
    X_train = train_df[available_features]
    y_train = train_df[TARGET_COL].to_numpy()
    X_val = val_df[available_features]
    y_val = val_df[TARGET_COL].to_numpy()
    val_amounts = val_df[AMOUNT_COL].to_numpy()
    
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    
    scale_pos_weight = 10.0
    
    params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": 200,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 5,
        "min_child_samples": 150,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "scale_pos_weight": scale_pos_weight,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }
    
    # Configure local SQLite/folder MLflow tracking (works even without a running server)
    mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}")
    mlflow.set_experiment("UPI_Fraud_Detection")
    
    with mlflow.start_run(run_name="Lightgbm_v1"):
        print("2. Training LightGBM model...")
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="binary_logloss",
            categorical_feature=cat_features,
            # callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
        )
        
        # Evaluate model on validation set
        val_probs = model.predict_proba(X_val)[:, 1]
        pr_auc = float(average_precision_score(y_val, val_probs))
        roc_auc = float(roc_auc_score(y_val, val_probs))
        
        # Optimize threshold based on financial cost matrix & F2-Score
        cost_info = optimize_threshold_by_cost(y_val, val_probs, val_amounts)
        opt_thresh = cost_info["optimal_threshold"]
        
        precisions, recalls, thresholds = precision_recall_curve(y_val, val_probs)
        f2_scores = (5 * precisions * recalls) / (4 * precisions + recalls + 1e-8)
        best_f2 = float(np.max(f2_scores))
        
        val_preds = (val_probs >= opt_thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, val_preds).ravel()
        
        # Log parameters & Metrics to MLflow
        mlflow.log_params(params)
        mlflow.log_metrics({
            "val_pr_auc": round(pr_auc, 4),
            "val_roc_auc": round(roc_auc, 4),
            "val_best_f2": round(best_f2, 4),
            "optimal_threshold": opt_thresh,
            "savings_vs_default_inr": cost_info["savings_vs_default_inr"],
            "true_positives": int(tp),
            "false_positives": int(fp),
            "false_negatives": int(fn),
        })
        
        mlflow.lightgbm.log_model(
            model,
            name="model",
            registered_model_name="UPI_Fraud_Detection",
        )
        
        # Export Lightweight Joblib bundle for inference in production
        cat_map_path = DATA_DIR / "category_mappings.json"
        cat_mappings = json.loads(cat_map_path.read_text()) if cat_map_path.exists() else {}
        
        bundle = {
            "model": model,
            "feature_names": available_features,
            "numeric_features": [c for c in NUMERIC_FEATURES if c in available_features],
            "categorical_cols": [c for c in cat_features],
            "category_mappings": cat_mappings,
            "threshold": opt_thresh,
            "metrics": {
                "pr_auc": round(pr_auc, 4),
                "roc_auc": round(roc_auc, 4),
                "savings_vs_default_inr": cost_info["savings_vs_default_inr"],
            },
        }
        bundle_path = MODEL_DIR / "lgbm_model_bundle.joblib"
        joblib.dump(bundle, bundle_path)
        
        print("\n" + "=" * 70)
        print("CHAMPION MODEL VALIDATION SUMMARY (Jan 2022 - Jun 2022)")
        print("=" * 70)
        best_iter = model.best_iteration_ if model.best_iteration_ else model.n_estimators_
        print(f"Best Iteration          : {best_iter}")
        print(f"Validation PR-AUC       : {pr_auc:.4f}")
        print(f"Validation ROC-AUC      : {roc_auc:.4f}")
        print(f"Cost-Optimal Threshold  : {opt_thresh:.4f}")
        print(f"Savings vs 0.50 Cutoff  : ₹{cost_info['savings_vs_default_inr']:,.2f}")
        print("-" * 70)
        print(classification_report(y_val, val_preds, target_names=["Legit (0)", "Fraud (1)"], digits=4))
        print(f"Saved inference artifact to: {bundle_path}")
        print("=" * 70)


if __name__ == "__main__":
    train_model()