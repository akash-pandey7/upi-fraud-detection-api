import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent   # goes up from src/ to repo root
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "indian_banking_transactions.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

# Create the output directory if it doesn't exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COL_SENDER    = "customer_id"
COL_RECEIVER  = "receiver_id"        # doesn't exist in your CSV, see note below
COL_AMOUNT    = "transaction_amount"
COL_CHANNEL   = "channel"
COL_TARGET    = "is_fraud"
COL_TIMESTAMP = "timestamp"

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

def prepare_and_split_dataset(filter_upi_only: bool = False):
    df = pd.read_csv(RAW_PATH)
    print(f"Loaded {len(df):,} rows")
    
    required = ["transaction_date", "transaction_time", COL_AMOUNT, COL_TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Not in CSV : {missing}. Columns are: {df.columns.tolist()}")
    
    df[COL_TIMESTAMP] = pd.to_datetime(df["transaction_date"].astype(str) + " " + df["transaction_time"].astype(str))
    
    if filter_upi_only and COL_CHANNEL in df.columns:
        df = df[df[COL_CHANNEL].str.upper() == "UPI"].copy()
        
    df[COL_TIMESTAMP] = pd.to_datetime(df[COL_TIMESTAMP])
    df = df.sort_values(COL_TIMESTAMP).reset_index(drop=True)
    
    df[COL_AMOUNT] = pd.to_numeric(df[COL_AMOUNT], downcast="float")
    df[COL_TARGET] = df[COL_TARGET].astype('int8')
    
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("none").astype("category")
    
    # Time Features
    hour = df[COL_TIMESTAMP].dt.hour
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0).astype("float32")
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0).astype("float32")
    df["is_late_night"] = hour.isin([1,2,3,4,5]).astype("int8")
    
    if COL_SENDER in df.columns:
        g = df.groupby(COL_SENDER)
        
        past_sum = g[COL_AMOUNT].cumsum() - df[COL_AMOUNT]
        past_count = g.cumcount()
        past_avg = (past_sum / past_count.replace(0, np.nan)).fillna(df[COL_AMOUNT])
        df["amount_to_avg_ratio"] = (df[COL_AMOUNT] / (past_avg + 1.0)).astype("float32")
        
        df["seconds_since_last_txn"] = g[COL_TIMESTAMP].diff().dt.total_seconds().fillna(86400.0).astype("float32")
        
        # Rolling 1h transaction count per sender (window = (t - 1h, t], includes current tx)
        gid = df[COL_SENDER].astype("category").cat.codes.to_numpy().astype("int64")
        secs = (df[COL_TIMESTAMP] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy().astype("int64")

        key = gid * 10**10 + secs              # groups can't overlap in time, so one sorted array works
        order = np.argsort(key, kind="stable")
        k = key[order]

        left = np.searchsorted(k, k - 3600, side="right")   # first row still inside the 1h window
        counts_sorted = np.arange(len(k)) - left + 1

        counts = np.empty(len(k), dtype="int16")
        counts[order] = counts_sorted                       # put results back in original row order
        df["tx_count_1h"] = counts
        
    if COL_SENDER in df.columns and COL_RECEIVER in df.columns:
        df["is_first_time_payee"] = (~df.duplicated(subset=[COL_SENDER, COL_RECEIVER], keep="first")).astype("int8")
    
    df["account_balance"] = pd.to_numeric(df["account_balance"], downcast="float")
    df["credit_score"]    = pd.to_numeric(df["credit_score"], downcast="float")
    df["emi_amount"]      = pd.to_numeric(df["emi_amount"], downcast="float")
    df["has_loan"]        = df["has_loan"].astype(str).str.lower().isin(["1", "true", "yes"]).astype("int8")

    df["balance_drain_ratio"] = (
        df[COL_AMOUNT] / (df["account_balance"] + df[COL_AMOUNT] + 1.0)
    ).astype("float32")

    df["emi_to_balance_ratio"] = (
        df["emi_amount"] / (df["account_balance"] + 1.0)
    ).astype("float32")

    # Proxy for receiver novelty: First time customer transacts in this merchant_category
    df["is_first_time_merchant_cat"] = (
        ~df.duplicated(subset=[COL_SENDER, "merchant_category"], keep="first")
    ).astype("int8")

    # 2. Deterministic Integer Encoding (fit strictly on training window < 2022-01-01)
    train_mask = df[COL_TIMESTAMP] < "2022-01-01"
    category_mappings = {}

    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).fillna("none")
        train_vocab = sorted(df.loc[train_mask, col].unique())
        val_to_code = {val: idx for idx, val in enumerate(train_vocab)}
        category_mappings[col] = val_to_code
        df[f"{col}_code"] = df[col].map(val_to_code).fillna(-1).astype("int16")

    with open(OUTPUT_DIR / "category_mappings.json", "w") as f:
        json.dump(category_mappings, f, indent=2)
    
    splits = {
        "training": df[df[COL_TIMESTAMP] < "2022-01-01"],
        "validation": df[(df[COL_TIMESTAMP] >= "2022-01-01") & (df[COL_TIMESTAMP] < "2022-07-01")],
        "stream_normal": df[(df[COL_TIMESTAMP] >= "2022-07-01") & (df[COL_TIMESTAMP] < "2023-01-01")],
        "stream_drifted": df[df[COL_TIMESTAMP] >= "2023-01-01"],
    }
    
    for name, split in splits.items():
        subset = split
        subset.to_parquet(OUTPUT_DIR / f"{name}.parquet", index=False)
        n = len(subset)
        fraud = int(subset[COL_TARGET].sum())
        print(f"{name:<22} rows={n:>9,} fraud={fraud:>7,} rate={fraud / max(n, 1) * 100:.3f}%")

if __name__ == "__main__":
    prepare_and_split_dataset(filter_upi_only=False)