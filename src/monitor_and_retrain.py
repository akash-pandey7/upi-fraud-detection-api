import argparse
import json
import os
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

TRAINING_DATA_PATH = DATA_DIR / "training.parquet"
VALIDATION_DATA_PATH = DATA_DIR / "validation.parquet"
LIVE_LOG_PATH = DATA_DIR / "live_predictions.jsonl"
CHAMPION_MODEL_PATH = MODELS_DIR / "lgbm_model_bundle.joblib"
DRIFT_REPORT_PATH = DATA_DIR / "evidently_drift_summary.json"
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"

CATEGORICAL_COLS = [
    "account_type",
    "transaction_type",
    "transaction_direction",
    "merchant_category",
    "state",
    "loan_type",
    "channel",
    "kyc_status",
]

def _load_live_predictions(log_path: Path, stream_source: str) -> pd.DataFrame:
    if not log_path.exists():
        raise FileNotFoundError(f"Live predictions log not found at {log_path}")

    records: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                records.append(obj)
        except json.JSONDecodeError:
            continue

    if not records:
        raise ValueError(f"No valid JSON records found in {log_path}")

    df = pd.DataFrame(records)
    if stream_source != "all" and "stream_source" in df.columns:
        filtered = df[df["stream_source"] == stream_source]
        if not filtered.empty:
            df = filtered.copy()
    return df


def _prepare_features(df: pd.DataFrame, feature_cols: list[str], cat_maps: dict[str, list[str]]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    for col in feature_cols:
        if col.endswith("_code"):
            base_col = col[: -len("_code")]
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                out[col] = df[col].fillna(0).astype(int)
            elif base_col in df.columns:
                cats = cat_maps.get(base_col, [])
                cat_to_id = {c: i for i, c in enumerate(cats)}
                series_str = df[base_col].fillna("none").astype(str)
                out[col] = series_str.map(cat_to_id).fillna(len(cats)).astype(int)
            else:
                out[col] = 0
        else:
            if col in df.columns:
                out[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
            else:
                out[col] = 0.0

    return out[feature_cols]


def _run_evidently_drift(
    ref_df: pd.DataFrame,
    curr_df: pd.DataFrame,
    monitor_cols: list[str],
) -> dict[str, Any]:
    common_cols = [c for c in monitor_cols if c in ref_df.columns and c in curr_df.columns]
    if not common_cols:
        return {"engine": "none", "drift_share": 0.0, "drifted_share": 0.0, "drifted_columns": [], "column_scores": {}}

    # Cap reference sample size to keep Evidently drift runs fast and balanced against stream slices
    ref_sub = ref_df[common_cols].sample(n=min(len(ref_df), 5000), random_state=42).copy()
    curr_sub = curr_df[common_cols].copy()

    try:
        import warnings
        from evidently import Report
        from evidently.presets import DataDriftPreset

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning)
            report = Report(metrics=[DataDriftPreset()])
            snapshot = report.run(reference_data=ref_sub, current_data=curr_sub)

        raw_dict = snapshot.dict() if hasattr(snapshot, "dict") else json.loads(snapshot.model_dump_json())

        drifted_cols: list[str] = []
        col_scores: dict[str, float] = {}
        drift_share: float | None = None

        def _extract_from_metrics(metrics_obj: Any) -> None:
            nonlocal drift_share
            if not isinstance(metrics_obj, list):
                return
            for entry in metrics_obj:
                if not isinstance(entry, dict):
                    continue
                metric_id = str(entry.get("metric_id") or entry.get("metric") or entry.get("type") or "")
                val = entry.get("value")

                # DriftedColumnsCount payload in Evidently 0.7.x
                if isinstance(val, dict):
                    if "share" in val and isinstance(val["share"], (int, float)):
                        drift_share = float(val["share"])
                    elif "count" in val and isinstance(val["count"], (int, float)):
                        drift_share = float(val["count"]) / max(len(common_cols), 1)

                # Per-column drift entries (e.g. ValueDrift / DriftedValueCount / column field)
                col_name = (
                    entry.get("column")
                    or entry.get("column_name")
                    or (entry.get("config", {}) or {}).get("column")
                )
                if col_name and str(col_name) in common_cols:
                    c_str = str(col_name)
                    score = entry.get("drift_score") if isinstance(entry.get("drift_score"), (int, float)) else val
                    if isinstance(score, (int, float)):
                        col_scores[c_str] = round(float(score), 6)

                    detected = entry.get("drift_detected")
                    if detected is True:
                        drifted_cols.append(c_str)
                    elif detected is None and isinstance(score, (int, float)) and "Share" not in metric_id:
                        # For p-value style drift metrics, < 0.05 indicates drift
                        if float(score) < 0.05:
                            drifted_cols.append(c_str)

        if isinstance(raw_dict, dict):
            _extract_from_metrics(raw_dict.get("metrics"))
            if "current" in raw_dict and isinstance(raw_dict["current"], dict):
                _extract_from_metrics(raw_dict["current"].get("metrics"))

        if drift_share is None:
            drift_share = len(set(drifted_cols)) / max(len(common_cols), 1)

        drift_share = round(float(drift_share), 4)
        return {
            "engine": "evidently",
            "drift_share": drift_share,
            "drifted_share": drift_share,
            "drifted_columns": sorted(set(drifted_cols)),
            "column_scores": col_scores,
        }
    except Exception as exc:
        drifted_cols = []
        col_scores = {}
        for col in common_cols:
            r_s = ref_sub[col].dropna()
            c_s = curr_sub[col].dropna()
            if r_s.empty or c_s.empty:
                continue
            if pd.api.types.is_numeric_dtype(r_s) and r_s.nunique() > 10:
                _, p_val = stats.ks_2samp(r_s.to_numpy(), c_s.to_numpy())
                col_scores[col] = round(float(p_val), 6)
                if p_val < 0.05:
                    drifted_cols.append(col)
            else:
                r_vc = r_s.astype(str).value_counts()
                c_vc = c_s.astype(str).value_counts()
                all_idx = r_vc.index.union(c_vc.index)
                r_arr = r_vc.reindex(all_idx, fill_value=0).to_numpy() + 1e-6
                c_arr = c_vc.reindex(all_idx, fill_value=0).to_numpy() + 1e-6
                expected = r_arr * (c_arr.sum() / r_arr.sum())
                _, p_val = stats.chisquare(f_obs=c_arr, f_exp=expected)
                col_scores[col] = round(float(p_val), 6)
                if p_val < 0.05:
                    drifted_cols.append(col)

        share = round(float(len(set(drifted_cols)) / max(len(common_cols), 1)), 4)
        return {
            "engine": f"scipy_fallback ({type(exc).__name__})",
            "drift_share": share,
            "drifted_share": share,
            "drifted_columns": sorted(set(drifted_cols)),
            "column_scores": col_scores,
        }


def _compute_cost_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tx_amounts: np.ndarray,
    threshold: float,
    default_threshold: float = 0.50,
    review_cost_inr: float = 50.0,
) -> dict[str, float]:
    def expected_loss(th: float) -> float:
        pred = (y_prob >= th).astype(int)
        fn_loss = float(np.sum(tx_amounts[(y_true == 1) & (pred == 0)]))
        fp_loss = float(np.sum((y_true == 0) & (pred == 1))) * review_cost_inr
        return fn_loss + fp_loss

    loss_opt = expected_loss(threshold)
    loss_def = expected_loss(default_threshold)
    savings = loss_def - loss_opt
    return {
        "loss_at_threshold": round(loss_opt, 2),
        "loss_at_default_050": round(loss_def, 2),
        "savings_vs_default_inr": round(savings, 2),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
    }


def _find_best_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    tx_amounts: np.ndarray,
    fallback_threshold: float = 0.2189,
    review_cost_inr: float = 50.0,
) -> float:
    if len(np.unique(y_true)) < 2:
        return fallback_threshold
    candidates = np.linspace(0.05, 0.80, 151)
    best_th = fallback_threshold
    best_loss = float("inf")
    for th in candidates:
        pred = (y_prob >= th).astype(int)
        fn_loss = float(np.sum(tx_amounts[(y_true == 1) & (pred == 0)]))
        fp_loss = float(np.sum((y_true == 0) & (pred == 1))) * review_cost_inr
        total_loss = fn_loss + fp_loss
        if total_loss < best_loss:
            best_loss = total_loss
            best_th = float(th)
    return round(best_th, 4)


def _train_challenger(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    cat_maps: dict[str, list[str]],
    scale_pos_weight: float = 10.0,
    n_estimators: int = 200,
    fallback_threshold: float = 0.2189,
) -> tuple[lgb.LGBMClassifier, float, dict[str, float]]:
    X_train = _prepare_features(train_df, feature_cols, cat_maps)
    y_train = pd.to_numeric(train_df["is_fraud"], errors="coerce").fillna(0).astype(int).to_numpy()

    X_val = _prepare_features(val_df, feature_cols, cat_maps)
    y_val = pd.to_numeric(val_df["is_fraud"], errors="coerce").fillna(0).astype(int).to_numpy()
    val_amounts = pd.to_numeric(val_df.get("transaction_amount", 0.0), errors="coerce").fillna(0.0).to_numpy()

    clf = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        scale_pos_weight=scale_pos_weight,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(X_train, y_train)

    val_probs = clf.predict_proba(X_val)[:, 1]
    best_th = _find_best_threshold(y_val, val_probs, val_amounts, fallback_threshold=fallback_threshold)
    metrics = _compute_cost_metrics(y_val, val_probs, val_amounts, threshold=best_th)
    return clf, best_th, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect data drift with EvidentlyAI and retrain/promote in MLflow.")
    parser.add_argument("--stream-source", choices=["stream_drifted", "stream_normal", "all"], default="stream_drifted")
    parser.add_argument("--drift-threshold", type=float, default=0.25, help="Retrain if drifted feature share > threshold.")
    parser.add_argument("--force-retrain", action="store_true", help="Trigger retraining regardless of drift threshold.")
    parser.add_argument("--promote-min-savings-delta", type=float, default=0.0, help="Min INR savings gain to promote.")
    parser.add_argument("--n-estimators", type=int, default=200)
    args = parser.parse_args()

    os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("upi_fraud_mlops_monitoring")

    if not CHAMPION_MODEL_PATH.exists():
        raise FileNotFoundError(f"Champion model missing: {CHAMPION_MODEL_PATH}")
    if not TRAINING_DATA_PATH.exists() or not VALIDATION_DATA_PATH.exists():
        raise FileNotFoundError("Missing training.parquet or validation.parquet in data/processed/")

    bundle = joblib.load(CHAMPION_MODEL_PATH)
    feature_cols: list[str] = list(bundle.get("feature_cols") or bundle.get("features") or [])
    cat_maps: dict[str, list[str]] = dict(bundle.get("cat_maps", {}))
    champion_threshold: float = float(bundle.get("threshold", 0.2189))
    champion_metrics: dict[str, Any] = dict(bundle.get("metrics", {}))
    scale_pos_weight: float = float(bundle.get("scale_pos_weight", 10.0))

    train_df = pd.read_parquet(TRAINING_DATA_PATH)
    val_df = pd.read_parquet(VALIDATION_DATA_PATH)
    live_df = _load_live_predictions(LIVE_LOG_PATH, args.stream_source)

    if not feature_cols:
        feature_cols = [c for c in train_df.columns if c != "is_fraud"]

    exclude_cols = {
        "customer_id",
        "transaction_id",
        "transaction_date",
        "transaction_time",
        "transaction_status",
        "is_fraud",
        "actual_is_fraud",
    }
    feature_cols = [c for c in feature_cols if c not in exclude_cols]
    
    ref_feat = _prepare_features(train_df, feature_cols, cat_maps)
    curr_feat = _prepare_features(live_df, feature_cols, cat_maps)

    model = bundle.get("model")
    raw_names = getattr(model, "feature_name_", None) if model is not None else None
    if not raw_names and model is not None and hasattr(model, "booster_"):
        raw_names = model.booster_.feature_name()
    model_cols = list(raw_names) if raw_names and all(n in ref_feat.columns for n in raw_names) else feature_cols[: int(getattr(model, "n_features_in_", len(feature_cols)))]
    ref_monitor = ref_feat.copy()
    curr_monitor = curr_feat.copy()
    monitor_cols = list(feature_cols)
    if "fraud_probability" in live_df.columns and model is not None:
        ref_monitor["fraud_probability"] = model.predict_proba(ref_feat[model_cols])[:, 1]
        curr_monitor["fraud_probability"] = pd.to_numeric(live_df["fraud_probability"], errors="coerce").fillna(0.0)
        monitor_cols.append("fraud_probability")
    drift_summary = _run_evidently_drift(ref_monitor, curr_monitor, monitor_cols)
    drift_share = float(drift_summary["drift_share"])
    should_retrain = args.force_retrain or (drift_share > args.drift_threshold)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    report_record = {
        "stream_source": args.stream_source,
        "reference_rows": int(len(ref_feat)),
        "current_rows": int(len(curr_feat)),
        "drift_threshold": args.drift_threshold,
        "should_retrain": bool(should_retrain),
        **drift_summary,
    }
    DRIFT_REPORT_PATH.write_text(json.dumps(report_record, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name=f"drift_check_{args.stream_source}"):
        mlflow.log_param("stream_source", args.stream_source)
        mlflow.log_param("drift_threshold", args.drift_threshold)
        mlflow.log_param("drift_engine", drift_summary["engine"])
        mlflow.log_metric("drift_share", drift_share)
        mlflow.log_metric("drifted_columns_count", float(len(drift_summary["drifted_columns"])))
        mlflow.log_metric("should_retrain", 1.0 if should_retrain else 0.0)
        mlflow.log_artifact(str(DRIFT_REPORT_PATH))

        print(
            f"Drift Check [{args.stream_source}] ({drift_summary['engine']}): "
            f"drift_share={drift_share:.2%} (threshold={args.drift_threshold:.2%}), "
            f"drifted_cols={len(drift_summary['drifted_columns'])} -> retrain={should_retrain}"
        )

        if not should_retrain:
            print("Drift below threshold; keeping current Champion model.")
            return

        combined_train = train_df.copy()
        if "actual_is_fraud" in live_df.columns:
            labeled_live = live_df.dropna(subset=["actual_is_fraud"]).copy()
            if not labeled_live.empty:
                labeled_live["is_fraud"] = labeled_live["actual_is_fraud"].astype(int)
                combined_train = pd.concat([train_df, labeled_live], ignore_index=True)

        challenger_model, challenger_th, challenger_metrics = _train_challenger(
            train_df=combined_train,
            val_df=val_df,
            feature_cols=feature_cols,
            cat_maps=cat_maps,
            scale_pos_weight=scale_pos_weight,
            n_estimators=args.n_estimators,
            fallback_threshold=champion_threshold,
        )

        champ_savings = float(champion_metrics.get("savings_vs_default_inr", 0.0))
        champ_pr_auc = float(champion_metrics.get("pr_auc", 0.0))
        chall_savings = float(challenger_metrics["savings_vs_default_inr"])
        chall_pr_auc = float(challenger_metrics["pr_auc"])

        mlflow.log_param("challenger_threshold", challenger_th)
        mlflow.log_metric("challenger_savings_inr", chall_savings)
        mlflow.log_metric("champion_savings_inr", champ_savings)
        mlflow.log_metric("challenger_pr_auc", chall_pr_auc)
        mlflow.log_metric("champion_pr_auc", champ_pr_auc)

        promoted = (chall_savings - champ_savings) >= args.promote_min_savings_delta and (
            chall_savings > champ_savings or chall_pr_auc > champ_pr_auc
        )
        mlflow.log_metric("promoted", 1.0 if promoted else 0.0)

        msg = (
            f"Challenger vs Champion -> Savings: INR {chall_savings:,.2f} vs INR {champ_savings:,.2f} | "
            f"PR-AUC: {chall_pr_auc:.6f} vs {champ_pr_auc:.6f}"
        )
        try:
            print(msg)
        except UnicodeEncodeError:
            print(msg.encode("ascii", errors="replace").decode("ascii"))

        if promoted:
            updated_bundle = dict(bundle)
            updated_bundle["model"] = challenger_model
            updated_bundle["threshold"] = challenger_th
            updated_bundle["metrics"] = {**champion_metrics, **challenger_metrics}
            joblib.dump(updated_bundle, CHAMPION_MODEL_PATH)
            mlflow.log_artifact(str(CHAMPION_MODEL_PATH))
            print(f"PROMOTED Challenger to {CHAMPION_MODEL_PATH} (new threshold={challenger_th}).")
        else:
            print("Challenger did not beat Champion; keeping existing Champion bundle.")


if __name__ == "__main__":
    main()