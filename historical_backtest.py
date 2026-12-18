"""
historical_backtest.py
Downloads 90 days of BTCUSDT 1h Spot klines, Perp klines, and Funding Rates
from Binance public APIs and runs an audited, no-lookahead backtest.

Run:
    python historical_backtest.py
"""

import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "BTC-Microstructure-Desk/2.3"})

DAYS = 90
SYMBOL = "BTCUSDT"
FEE_BPS = 5.0       # 0.05% taker fee per side
SLIPPAGE_BPS = 2.0  # 0.02% slippage per side
COST_PER_TURN = (FEE_BPS + SLIPPAGE_BPS) / 10000.0


def _fetch_klines(url: str, days: int = DAYS) -> pd.DataFrame:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows = []
    cur = start_ms

    while cur < end_ms:
        r = SESSION.get(
            url,
            params={"symbol": SYMBOL, "interval": "1h", "startTime": cur, "endTime": end_ms, "limit": 1000},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, list) or len(data) == 0:
            break
        rows.extend(data)
        last_open = int(data[-1][0])
        if last_open <= cur:
            break
        cur = last_open + 3600 * 1000
        time.sleep(0.15)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No kline data returned from {url}")
    df = df.iloc[:, [0, 4, 5, 9]].copy()
    df.columns = ["open_time", "close", "volume", "taker_buy_vol"]
    df["Date"] = pd.to_datetime(df["open_time"].astype(np.int64), unit="ms", utc=True)
    for col in ["close", "volume", "taker_buy_vol"]:
        df[col] = df[col].astype(float)
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    return df[["Date", "close", "volume", "taker_buy_vol"]]


def _fetch_funding(days: int = DAYS) -> pd.DataFrame:
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows = []
    cur = start_ms

    while cur < end_ms:
        r = SESSION.get(
            "https://fapi.binance.com/fapi/v1/fundingRate",
            params={"symbol": SYMBOL, "startTime": cur, "endTime": end_ms, "limit": 1000},
            timeout=15,
        )
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, list) or len(data) == 0:
            break
        rows.extend(data)
        last_t = int(data[-1]["fundingTime"])
        if last_t <= cur:
            break
        cur = last_t + 1000
        time.sleep(0.15)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No funding rate data returned.")
    df["Date"] = pd.to_datetime(df["fundingTime"].astype(np.int64), unit="ms", utc=True).dt.floor("h")
    df["funding_8h_pct"] = df["fundingRate"].astype(float) * 100.0
    df = df.drop_duplicates(subset=["Date"]).sort_values("Date").reset_index(drop=True)
    return df[["Date", "funding_8h_pct"]]


def run_backtest() -> None:
    print(f"Downloading {DAYS} days of {SYMBOL} 1h Spot, Perp, and Funding data...")
    spot = _fetch_klines("https://api.binance.com/api/v3/klines", DAYS)
    perp = _fetch_klines("https://fapi.binance.com/fapi/v1/klines", DAYS)
    fund = _fetch_funding(DAYS)

    spot["spot_delta"] = 2.0 * spot["taker_buy_vol"] - spot["volume"]
    perp["perp_delta"] = 2.0 * perp["taker_buy_vol"] - perp["volume"]

    df = (
        spot[["Date", "close", "spot_delta"]]
        .merge(perp[["Date", "perp_delta"]], on="Date", how="inner")
        .merge(fund, on="Date", how="left")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    df["funding_8h_pct"] = df["funding_8h_pct"].ffill().fillna(0.0)

    # 24h rolling Spot vs Perp taker delta (aligned with dashboard methodology)
    df["spot_cvd_24h"] = df["spot_delta"].rolling(24).sum()
    df["perp_cvd_24h"] = df["perp_delta"].rolling(24).sum()

    # Signal (computed ONLY from closed bar t):
    # +1 (Long): Spot-led buying (24h spot delta > 0 & >= perp delta) and funding not overheated
    # -1 (Short): Perp-led chasing / spot selling (24h spot delta < 0 & perp delta > 0) or overheated funding
    #  0 (Flat): Mixed / range
    long_cond = (df["spot_cvd_24h"] > 0) & (df["spot_cvd_24h"] >= df["perp_cvd_24h"]) & (df["funding_8h_pct"] <= 0.015)
    short_cond = ((df["spot_cvd_24h"] < 0) & (df["perp_cvd_24h"] > 0)) | (df["funding_8h_pct"] > 0.025)
    df["signal"] = np.where(long_cond, 1, np.where(short_cond, -1, 0))

    # Strict no-lookahead: position held during bar t is decided at close of bar t-1
    df["ret"] = df["close"].pct_change().fillna(0.0)
    df["pos"] = df["signal"].shift(1).fillna(0.0)
    df["turnover"] = df["pos"].diff().abs().fillna(0.0)
    df["strat_ret"] = df["pos"] * df["ret"] - df["turnover"] * COST_PER_TURN

    df = df.dropna(subset=["spot_cvd_24h", "perp_cvd_24h"]).reset_index(drop=True)

    # Metrics
    eq_strat = (1.0 + df["strat_ret"]).cumprod()
    eq_bh = (1.0 + df["ret"]).cumprod()

    strat_total = (eq_strat.iloc[-1] - 1.0) * 100.0
    bh_total = (eq_bh.iloc[-1] - 1.0) * 100.0
    max_dd = ((eq_strat / eq_strat.cummax()) - 1.0).min() * 100.0
    ann_factor = np.sqrt(24 * 365)
    sharpe = (df["strat_ret"].mean() / (df["strat_ret"].std() + 1e-12)) * ann_factor

    active = df[df["pos"] != 0]
    win_rate = (active["strat_ret"] > 0).mean() * 100.0 if len(active) > 0 else 0.0
    trades = int((df["turnover"] > 0).sum())

    print("\n================ AUDIT BACKTEST RESULTS ================")
    print(f"Period (UTC)       : {df['Date'].iloc[0]} -> {df['Date'].iloc[-1]} ({len(df)} bars)")
    print(f"Fees + Slippage    : {FEE_BPS + SLIPPAGE_BPS:.1f} bps per side")
    print(f"Total Pos Changes  : {trades}")
    print(f"Time in Market     : {(len(active) / len(df)) * 100:.1f}%")
    print(f"Bar Win Rate       : {win_rate:.2f}%")
    print(f"Strategy Net Ret   : {strat_total:+.2f}%")
    print(f"Buy & Hold Ret     : {bh_total:+.2f}%")
    print(f"Strategy Max DD    : {max_dd:.2f}%")
    print(f"Annualized Sharpe  : {sharpe:.2f}")
    print("========================================================\n")

    out_path = "data/historical_backtest_out.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved bar-by-bar audit log to {out_path}")


if __name__ == "__main__":
    run_backtest()