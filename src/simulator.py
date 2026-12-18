import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
NORMAL_STREAM_PATH = DATA_DIR / "stream_normal.parquet"
DRIFTED_STREAM_PATH = DATA_DIR / "stream_drifted.parquet"
SIM_LOG_PATH = DATA_DIR / "live_predictions.jsonl"

NUMERIC_PAYLOAD_DEFAULTS: dict[str, Any] = {
    "transaction_amount": 0.0,
    "account_balance": 0.0,
    "credit_score": 650.0,
    "has_loan": 0,
    "emi_amount": 0.0,
    "hour_sin": 0.0,
    "hour_cos": 1.0,
    "is_late_night": 0,
    "amount_to_avg_ratio": 1.0,
    "seconds_since_last_txn": 86400.0,
    "tx_count_1h": 1,
    "balance_drain_ratio": 0.0,
    "emi_to_balance_ratio": 0.0,
    "is_first_time_merchant_cat": 0,
}

CATEGORICAL_PAYLOAD_DEFAULTS: dict[str, str] = {
    "account_type": "none",
    "transaction_type": "none",
    "transaction_direction": "none",
    "merchant_category": "none",
    "state": "none",
    "loan_type": "none",
    "channel": "none",
    "kyc_status": "none",
}

CODE_FIELDS = [f"{col}_code" for col in CATEGORICAL_PAYLOAD_DEFAULTS]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url}/health"
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
            time.sleep(0.25)
    raise RuntimeError(f"API did not become healthy at {health_url} within {timeout_s}s: {last_err}")


def _start_server(port: int) -> subprocess.Popen[bytes]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "src.api:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    return subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _stop_server(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _clean_scalar(val: Any, fallback: Any) -> Any:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return fallback
    if pd.isna(val):
        return fallback
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, (np.bool_,)):
        return bool(val)
    return val


def _row_to_payload(row: dict[str, Any], idx: int, stream_name: str) -> dict[str, Any]:
    raw_tx_id = row.get("transaction_id")
    tx_id = str(raw_tx_id) if raw_tx_id is not None and not pd.isna(raw_tx_id) else f"{stream_name}_{idx}"

    payload: dict[str, Any] = {"transaction_id": tx_id}

    for key, default_val in NUMERIC_PAYLOAD_DEFAULTS.items():
        val = _clean_scalar(row.get(key), default_val)
        if isinstance(default_val, int):
            payload[key] = int(round(float(val)))
        else:
            payload[key] = float(val)

    for key, default_val in CATEGORICAL_PAYLOAD_DEFAULTS.items():
        val = _clean_scalar(row.get(key), default_val)
        payload[key] = str(val)

    for code_key in CODE_FIELDS:
        val = row.get(code_key)
        if val is not None and not pd.isna(val):
            payload[code_key] = int(round(float(val)))

    return payload


def _post_predict(url: str, payload: dict[str, Any], timeout_s: float = 5.0) -> tuple[dict[str, Any], float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(raw), rtt_ms


def _replay_stream(
    parquet_path: Path,
    stream_name: str,
    predict_url: str,
    limit: int | None,
    sleep_ms: float,
    log_file: Any,
) -> dict[str, Any]:
    if not parquet_path.exists():
        raise FileNotFoundError(f"Stream parquet not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    if limit is not None:
        df = df.head(limit)

    latencies: list[float] = []
    flagged_count = 0
    errors = 0
    rows = df.to_dict(orient="records")

    for idx, row in enumerate(rows):
        payload = _row_to_payload(row, idx, stream_name)
        try:
            res, rtt_ms = _post_predict(predict_url, payload)
            api_ms = float(res.get("latency_ms", rtt_ms))
            latencies.append(api_ms)
            is_flagged = bool(res.get("is_flagged", False))
            if is_flagged:
                flagged_count += 1

            record = {
                "stream_source": stream_name,
                "transaction_id": res.get("transaction_id", payload["transaction_id"]),
                "fraud_probability": res.get("fraud_probability"),
                "is_flagged": int(is_flagged),
                "threshold_used": res.get("threshold_used"),
                "api_latency_ms": api_ms,
                "client_rtt_ms": round(rtt_ms, 3),
                "top_3_contributing_features": res.get("top_3_contributing_features", []),
                **{k: payload[k] for k in NUMERIC_PAYLOAD_DEFAULTS},
                "channel": payload["channel"],
                "merchant_category": payload["merchant_category"],
                "transaction_type": payload["transaction_type"],
            }
            if "is_fraud" in row and not pd.isna(row["is_fraud"]):
                record["actual_is_fraud"] = int(row["is_fraud"])

            log_file.write(json.dumps(record) + "\n")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as exc:
            errors += 1
            if errors <= 5:
                print(f"[{stream_name}] Row {idx} error: {exc}")

        if sleep_ms > 0:
            time.sleep(sleep_ms / 1000.0)

    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p95 = float(np.percentile(latencies, 95)) if latencies else 0.0
    return {
        "stream": stream_name,
        "sent": len(rows),
        "succeeded": len(latencies),
        "errors": errors,
        "flagged": flagged_count,
        "flag_rate": round(flagged_count / max(len(latencies), 1), 4),
        "api_p50_ms": round(p50, 3),
        "api_p95_ms": round(p95, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay normal and drifted transaction streams against src.api:app.")
    parser.add_argument("--limit", type=int, default=500, help="Max rows per stream (use 0 or negative for all rows).")
    parser.add_argument("--sleep-ms", type=float, default=0.0, help="Optional delay in ms between requests.")
    parser.add_argument("--log-path", type=Path, default=SIM_LOG_PATH, help="Output JSONL log path.")
    parser.add_argument("--truncate-log", action="store_true", help="Overwrite log file instead of appending.")
    parser.add_argument("--no-spawn-server", action="store_true", help="Assume server is already running on --port.")
    parser.add_argument("--port", type=int, default=0, help="Port to use (0 picks a free port automatically).")
    args = parser.parse_args()

    limit = None if args.limit is not None and args.limit <= 0 else args.limit
    port = args.port if args.port > 0 else (_find_free_port() if not args.no_spawn_server else 8000)
    base_url = f"http://127.0.0.1:{port}"
    predict_url = f"{base_url}/predict"

    proc: subprocess.Popen[bytes] | None = None
    try:
        if not args.no_spawn_server:
            proc = _start_server(port)
        _wait_for_health(base_url)

        args.log_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if args.truncate_log else "a"
        summaries = []

        with args.log_path.open(mode, encoding="utf-8") as log_file:
            for stream_name, path in [
                ("stream_normal", NORMAL_STREAM_PATH),
                ("stream_drifted", DRIFTED_STREAM_PATH),
            ]:
                summary = _replay_stream(
                    parquet_path=path,
                    stream_name=stream_name,
                    predict_url=predict_url,
                    limit=limit,
                    sleep_ms=args.sleep_ms,
                    log_file=log_file,
                )
                summaries.append(summary)

        print("\nStream Replay Summary:")
        for s in summaries:
            print(
                f"  {s['stream']:15s} | sent={s['sent']} ok={s['succeeded']} err={s['errors']} "
                f"| flagged={s['flagged']} ({s['flag_rate']:.2%}) | p50={s['api_p50_ms']}ms p95={s['api_p95_ms']}ms"
            )
        print(f"Logged predictions to: {args.log_path}")
    finally:
        _stop_server(proc)


if __name__ == "__main__":
    main()