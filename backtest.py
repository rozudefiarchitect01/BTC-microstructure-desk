"""
backtest.py
Red-team audited backtester for CSV time-series snapshots.

Built-in protections:
1. Strict UTC sorting & duplicate timestamp removal.
2. Drops stale/partial rows (`is_stale == True` or `venue_count < min_venues`) when columns exist.
3. Zero look-ahead bias: forward returns use `shift(-horizon)` strictly after signal time `t`.
4. Deducts realistic round-trip taker fees + slippage (in bps).

Expected CSV columns (minimum):
    timestamp_utc, price, score

Optional safety columns:
    is_stale (bool), venue_count (int)

Run standalone:
    python backtest.py data/regime_log.csv
"""

import sys
import numpy as np
import pandas as pd


def run_backtest(
    csv_path: str,
    horizon_rows: int = 24,
    long_thresh: float = 35.0,
    short_thresh: float = -35.0,
    fee_bps_roundtrip: float = 10.0,
    slippage_bps_roundtrip: float = 4.0,
    min_venues: int = 4,
) -> dict:
    df = pd.read_csv(csv_path)
    required = {"timestamp_utc", "price", "score"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df = df.dropna(subset=["timestamp_utc", "price", "score"])
    df = df.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="last")

    raw_rows = len(df)

    # Filter stale or partial snapshots if logged
    if "is_stale" in df.columns:
        df = df[~df["is_stale"].astype(bool)]
    if "venue_count" in df.columns:
        df = df[pd.to_numeric(df["venue_count"], errors="coerce").fillna(0) >= min_venues]

    clean_rows = len(df)
    if clean_rows <= horizon_rows:
        raise ValueError(f"Not enough clean rows ({clean_rows}) for horizon={horizon_rows}.")

    df = df.reset_index(drop=True)

    # Signal at time t (only uses info known at time t)
    df["signal"] = 0
    df.loc[df["score"] >= long_thresh, "signal"] = 1
    df.loc[df["score"] <= short_thresh, "signal"] = -1

    # Forward return from t to t + horizon
    df["fwd_ret"] = (df["price"].shift(-horizon_rows) / df["price"]) - 1.0
    trades = df[(df["signal"] != 0) & df["fwd_ret"].notna()].copy()

    cost = (fee_bps_roundtrip + slippage_bps_roundtrip) / 10000.0
    trades["gross_ret"] = trades["signal"] * trades["fwd_ret"]
    trades["net_ret"] = trades["gross_ret"] - cost

    if len(trades) == 0:
        return {
            "raw_rows": raw_rows,
            "clean_rows": clean_rows,
            "num_trades": 0,
            "note": "No signals crossed thresholds.",
        }

    eq_curve = (1.0 + trades["net_ret"]).cumprod()
    running_max = eq_curve.cummax()
    max_dd = float(((eq_curve / running_max) - 1.0).min() * 100.0)
    win_rate = float((trades["net_ret"] > 0).mean() * 100.0)
    mean_ret = float(trades["net_ret"].mean())
    std_ret = float(trades["net_ret"].std(ddof=1)) if len(trades) > 1 else 0.0
    sharpe_per_trade = (mean_ret / std_ret) * np.sqrt(len(trades)) if std_ret > 0 else 0.0

    return {
        "raw_rows": raw_rows,
        "clean_rows": clean_rows,
        "dropped_bad_rows": raw_rows - clean_rows,
        "num_trades": int(len(trades)),
        "long_trades": int((trades["signal"] == 1).sum()),
        "short_trades": int((trades["signal"] == -1).sum()),
        "win_rate_pct": round(win_rate, 2),
        "avg_net_ret_pct": round(mean_ret * 100.0, 4),
        "total_net_ret_pct": round(float((eq_curve.iloc[-1] - 1.0) * 100.0), 2),
        "max_drawdown_pct": round(max_dd, 2),
        "t_stat_like_sharpe": round(float(sharpe_per_trade), 3),
        "cost_bps_roundtrip": fee_bps_roundtrip + slippage_bps_roundtrip,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python backtest.py <path_to_csv>")
        sys.exit(1)
    result = run_backtest(sys.argv[1])
    for k, v in result.items():
        print(f"{k}: {v}")
