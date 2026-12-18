# BTC Microstructure Desk

A modular, API-driven Bitcoin derivatives and market microstructure dashboard built with FastAPI, Python, and ECharts. Prioritizes transparent, verifiable market data over black-box estimations (no speculative liquidation heatmaps).

## Dashboard Tabs
1. **Overview & Regime:** Composite Regime Score (`-100` to `+100`) synthesizing 5 weighted signals.
2. **Market Regime & Flows:** Normalized one-sided BTC OI, 8h funding rates across Binance, Bybit, OKX, and Hyperliquid, plus DefiLlama USD stablecoin supply.
3. **Options & Gamma Flip:** Deribit options chain modeled via Black-76 (`r=0`, 4h expiry floor) for Gamma Flip, GEX, Vanna, Charm, and Max Pain, with hourly logging (`gex_history.csv`).
4. **Vol, Skew & Basis:** Interpolated ATM IV term structure vs. realized vol, 25D skew & butterfly, and annualized fixed-maturity Deribit futures basis.
5. **US Flow & CVD:** Kraken 1h FX-adjusted Coinbase Premium (vs. raw), Z-score, session split, and Binance Spot vs. Perp CVD.
6. **Liquidity & Liquidations:** Fault-isolated L2 order book depth (`±0.5%`, `±1.0%`, `±2.0%`) across Binance Spot, Bybit Perp, and Coinbase Spot with truncation detection, plus live executed forced liquidation prints from Binance Futures WebSocket.

## Setup & Run
```bash
python -m pip install -r requirements.txt

# 1. Run the live dashboard (http://127.0.0.1:8000)
python -m uvicorn server:app --reload

# 2. (Optional) Log real forced liquidations to data/liquidations_live.csv
python liquidations_live.py

# 3. (Optional) Log hourly snapshots to data/regime_log.csv
python logger.py

# 4. Run red-team audited backtest on logged CSV
python backtest.py data/regime_log.csv
```

## Architecture & Data Integrity Notes
- **Modular & Fault-Isolated:** `liquidity_depth.py`, `liquidations_live.py`, `logger.py`, and `backtest.py` run independently so a single API failure does not crash the dashboard.
- **L2 Book Truncation Awareness:** Venues are flagged with `truncated: true` and `book_reach_pct` when API depth limits do not reach the band edge (e.g., Bybit Perp `limit=500` may truncate `±0.5%`–`±2.0%`).
- **Backtest Protections:** `backtest.py` enforces strict UTC sorting, drops `is_stale=True` or partial-venue rows, prevents look-ahead bias via `shift(-horizon)`, and deducts round-trip taker fees and slippage.
## Baseline 90-Day Audit Backtest (`historical_backtest.py`)
Tested on Binance 1h Spot, Perp, and Funding data (`2026-09-20` to `2026-12-18`, 2,137 bars) with strict `shift(1)` no-lookahead execution and `7.0 bps` fee + slippage per unit turnover.

| Metric | Value |
|---|---|
| Strategy Net Return | -25.73% |
| Buy & Hold Return | -44.98% |
| Strategy Max Drawdown | -38.86% |
| Annualized Sharpe | -3.06 |
| Time in Market | 45.3% |
| Bar Win Rate | 48.61% |
| Position Changes | 224 |

**Audit Finding:** The baseline Spot-vs-Perp CVD + funding filter reduced drawdown vs. Buy & Hold by ~19.25 percentage points during a steep selloff, but raw 1h signal flips generated heavy turnover (~15.7%+ minimum fee/slippage drag), leaving the standalone strategy negative. Not tuned/curve-fitted; logged as an honest baseline.