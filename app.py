import concurrent.futures
import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy.stats import norm

st.set_page_config(
    page_title="BTC Microstructure Desk v8",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------- Clean Dark Institutional Theme CSS ----------
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.4rem; padding-bottom: 1.5rem; }
        div[data-testid="stMetric"] {
            background: #141820;
            border: 1px solid #252c3a;
            border-radius: 10px;
            padding: 12px 16px;
        }
        div[data-testid="stMetricLabel"] { color: #9aa4b2; font-size: 0.85rem; }
        div[data-testid="stMetricValue"] { font-size: 1.5rem; font-weight: 600; }
        div[data-testid="stTabs"] button { font-weight: 600; padding: 8px 18px; }
    </style>
    """,
    unsafe_allow_html=True,
)

IST = timezone(timedelta(hours=5, minutes=30))
HTTP_TIMEOUT = 10
GEX_LOG_FILE = "gex_history.csv"
FOUR_HOUR_FLOOR = 4.0 / (365.0 * 24.0)
CHART_BG = "#0e1117"
GRID_COLOR = "#1f2633"


def _make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "BTC-Microstructure-Desk/8.0"})
    return s


def _style_fig(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#e6edf3")),
        template="plotly_dark",
        paper_bgcolor=CHART_BG,
        plot_bgcolor=CHART_BG,
        height=height,
        margin=dict(l=40, r=24, t=48, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(gridcolor=GRID_COLOR, zeroline=False),
        yaxis=dict(gridcolor=GRID_COLOR, zeroline=False),
    )
    return fig


# ---------- Tab 1: Cross-Exchange Futures ----------
def fetch_binance() -> dict:
    s = _make_session()
    price = float(
        s.get(
            "https://fapi.binance.com/fapi/v1/ticker/price",
            params={"symbol": "BTCUSDT"},
            timeout=HTTP_TIMEOUT,
        ).json()["price"]
    )
    oi_btc = float(
        s.get(
            "https://fapi.binance.com/fapi/v1/openInterest",
            params={"symbol": "BTCUSDT"},
            timeout=HTTP_TIMEOUT,
        ).json()["openInterest"]
    )
    funding_8h = (
        float(
            s.get(
                "https://fapi.binance.com/fapi/v1/premiumIndex",
                params={"symbol": "BTCUSDT"},
                timeout=HTTP_TIMEOUT,
            ).json()["lastFundingRate"]
        )
        * 100
    )
    return {
        "Exchange": "Binance",
        "Price ($)": price,
        "OI (BTC)": oi_btc,
        "OI ($B)": (oi_btc * price) / 1e9,
        "Funding 8h (%)": funding_8h,
        "Funding APR (%)": funding_8h * 3 * 365,
    }


def fetch_bybit() -> dict:
    s = _make_session()
    row = s.get(
        "https://api.bybit.com/v5/market/tickers",
        params={"category": "linear", "symbol": "BTCUSDT"},
        timeout=HTTP_TIMEOUT,
    ).json()["result"]["list"][0]
    price = float(row["lastPrice"])
    oi_btc = float(row["openInterest"])
    funding_8h = float(row["fundingRate"]) * 100
    return {
        "Exchange": "Bybit",
        "Price ($)": price,
        "OI (BTC)": oi_btc,
        "OI ($B)": (oi_btc * price) / 1e9,
        "Funding 8h (%)": funding_8h,
        "Funding APR (%)": funding_8h * 3 * 365,
    }


def fetch_hyperliquid() -> dict:
    s = _make_session()
    data = s.post(
        "https://api.hyperliquid.xyz/info",
        json={"type": "metaAndAssetCtxs"},
        timeout=HTTP_TIMEOUT,
    ).json()
    meta, asset_ctxs = data[0]["universe"], data[1]
    btc_idx = next(i for i, a in enumerate(meta) if a["name"] == "BTC")
    ctx = asset_ctxs[btc_idx]
    price = float(ctx["markPx"])
    oi_btc = float(ctx["openInterest"]) / 2.0
    funding_8h = float(ctx["funding"]) * 8.0 * 100
    return {
        "Exchange": "Hyperliquid",
        "Price ($)": price,
        "OI (BTC)": oi_btc,
        "OI ($B)": (oi_btc * price) / 1e9,
        "Funding 8h (%)": funding_8h,
        "Funding APR (%)": funding_8h * 3 * 365,
    }


def fetch_okx() -> dict:
    s = _make_session()
    oi_row = s.get(
        "https://www.okx.com/api/v5/public/open-interest",
        params={"instType": "SWAP", "instId": "BTC-USDT-SWAP"},
        timeout=6,
    ).json()["data"][0]
    fund_row = s.get(
        "https://www.okx.com/api/v5/public/funding-rate",
        params={"instId": "BTC-USDT-SWAP"},
        timeout=6,
    ).json()["data"][0]
    ticker_row = s.get(
        "https://www.okx.com/api/v5/market/ticker",
        params={"instId": "BTC-USDT-SWAP"},
        timeout=6,
    ).json()["data"][0]
    price = float(ticker_row["last"])
    oi_btc = float(oi_row["oiCcy"])
    funding_8h = float(fund_row["fundingRate"]) * 100
    return {
        "Exchange": "OKX",
        "Price ($)": price,
        "OI (BTC)": oi_btc,
        "OI ($B)": (oi_btc * price) / 1e9,
        "Funding 8h (%)": funding_8h,
        "Funding APR (%)": funding_8h * 3 * 365,
    }


@st.cache_data(ttl=55, show_spinner=False)
def get_cross_exchange_data(include_okx: bool) -> tuple[pd.DataFrame, list[str], str]:
    tasks = {"Binance": fetch_binance, "Bybit": fetch_bybit, "Hyperliquid": fetch_hyperliquid}
    if include_okx:
        tasks["OKX"] = fetch_okx
    rows, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = {pool.submit(fn): name for name, fn in tasks.items()}
        for fut in concurrent.futures.as_completed(futures):
            name = futures[fut]
            try:
                rows.append(fut.result())
            except Exception as e:
                errors.append(f"{name}: {e}")
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("OI (BTC)", ascending=False).reset_index(drop=True)
    return df, errors, datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")


@st.cache_data(ttl=300, show_spinner=False)
def get_stablecoin_data() -> tuple[dict, pd.DataFrame]:
    s = _make_session()
    res = s.get("https://stablecoins.llama.fi/stablecoincharts/all", timeout=15).json()
    rows = [
        {
            "Date": pd.to_datetime(int(entry["date"]), unit="s"),
            "MCap ($B)": entry.get("totalCirculatingUSD", {}).get("peggedUSD", 0) / 1e9,
        }
        for entry in res[-31:]
    ]
    hist_df = pd.DataFrame(rows)
    latest = hist_df["MCap ($B)"].iloc[-1]
    d7 = hist_df["MCap ($B)"].iloc[-8] if len(hist_df) >= 8 else latest
    d30 = hist_df["MCap ($B)"].iloc[0]
    return {
        "mcap_b": latest,
        "chg_7d_pct": ((latest - d7) / d7) * 100 if d7 else 0.0,
        "chg_30d_pct": ((latest - d30) / d30) * 100 if d30 else 0.0,
    }, hist_df


# ---------- Tab 2: Deribit Black-76 Options ----------
def bs76_greeks(F: float, K: float, T: float, sigma: float) -> tuple[float, float, float]:
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0, 0.0, 0.0
    sqrt_t = math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = float(norm.pdf(d1))
    return pdf_d1 / (F * sigma * sqrt_t), -pdf_d1 * (d2 / sigma), pdf_d1 * (d2 / (2.0 * T * 365.0))


@st.cache_data(ttl=300, show_spinner=False)
def get_deribit_options() -> tuple[pd.DataFrame, float]:
    s = _make_session()
    res = s.get(
        "https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
        params={"currency": "BTC", "kind": "option"},
        timeout=15,
    ).json()["result"]
    now = datetime.now(timezone.utc)
    rows, spot_vals = [], []
    for item in res:
        parts = item["instrument_name"].split("-")
        if len(parts) != 4:
            continue
        _, exp_str, strike_str, opt_type = parts
        oi = float(item.get("open_interest") or 0.0)
        iv = float(item.get("mark_iv") or 0.0) / 100.0
        und = float(item.get("underlying_price") or 0.0)
        if oi <= 0 or iv <= 0 or und <= 0:
            continue
        exp_dt = datetime.strptime(exp_str, "%d%b%y").replace(hour=8, minute=0, tzinfo=timezone.utc)
        t_years = max((exp_dt - now).total_seconds() / (365.0 * 24 * 3600), FOUR_HOUR_FLOOR)
        spot_vals.append(und)
        rows.append(
            {
                "Expiry": exp_str,
                "ExpiryDt": exp_dt,
                "Strike": float(strike_str),
                "Type": opt_type,
                "OI": oi,
                "IV": iv,
                "T": t_years,
                "Forward": und,
            }
        )
    df = pd.DataFrame(rows)
    return df, float(np.median(spot_vals)) if spot_vals else 0.0


def compute_gex_and_max_pain(opt_df: pd.DataFrame, spot: float) -> dict:
    work = opt_df.copy()
    greeks = [bs76_greeks(r.Forward, r.Strike, r.T, r.IV) for r in work.itertuples(index=False)]
    work["Gamma"] = [g[0] for g in greeks]
    work["Vanna"] = [g[1] for g in greeks]
    work["Charm1D"] = [g[2] for g in greeks]
    work["Sign"] = np.where(work["Type"] == "C", 1.0, -1.0)
    work["GEX ($M)"] = work["Sign"] * work["Gamma"] * work["OI"] * (work["Forward"] ** 2) * 0.01 / 1e6
    work["VEX ($M)"] = work["Sign"] * work["Vanna"] * work["OI"] * work["Forward"] * 0.01 / 1e6
    work["CEX ($M/d)"] = work["Sign"] * work["Charm1D"] * work["OI"] * work["Forward"] / 1e6

    strike_gex = work.groupby("Strike", as_index=False)["GEX ($M)"].sum().sort_values("Strike")
    p1_row = strike_gex.loc[strike_gex["GEX ($M)"].idxmax()] if not strike_gex.empty else None
    n1_row = strike_gex.loc[strike_gex["GEX ($M)"].idxmin()] if not strike_gex.empty else None

    grid = np.linspace(spot * 0.70, spot * 1.30, 80)
    forwards, strikes_arr = work["Forward"].to_numpy(), work["Strike"].to_numpy()
    t_arr, iv_arr, oi_arr, sign_arr = work["T"].to_numpy(), work["IV"].to_numpy(), work["OI"].to_numpy(), work["Sign"].to_numpy()
    net_gex_curve = [
        float(
            np.sum(
                sign_arr
                * np.array([bs76_greeks(forwards[j] * (px / spot), strikes_arr[j], t_arr[j], iv_arr[j])[0] for j in range(len(forwards))])
                * oi_arr
                * ((forwards * (px / spot)) ** 2)
                * 0.01
                / 1e6
            )
        )
        for px in grid
    ]

    gamma_flip = None
    for i in range(len(grid) - 1):
        if net_gex_curve[i] == 0:
            gamma_flip = float(grid[i])
            break
        if net_gex_curve[i] * net_gex_curve[i + 1] < 0:
            x0, x1, y0, y1 = grid[i], grid[i + 1], net_gex_curve[i], net_gex_curve[i + 1]
            gamma_flip = float(x0 - y0 * (x1 - x0) / (y1 - y0))
            break

    strikes_u = np.sort(work["Strike"].unique())
    calls, puts = work[work["Type"] == "C"], work[work["Type"] == "P"]
    min_pain, max_pain_strike = float("inf"), None
    for s_test in strikes_u:
        total_pain = np.sum(np.maximum(s_test - calls["Strike"].to_numpy(), 0) * calls["OI"].to_numpy()) + np.sum(
            np.maximum(puts["Strike"].to_numpy() - s_test, 0) * puts["OI"].to_numpy()
        )
        if total_pain < min_pain:
            min_pain, max_pain_strike = total_pain, float(s_test)

    return {
        "strike_gex": strike_gex,
        "gamma_flip": gamma_flip,
        "max_pain": max_pain_strike,
        "net_gex": float(work["GEX ($M)"].sum()),
        "net_vex": float(work["VEX ($M)"].sum()),
        "net_cex": float(work["CEX ($M/d)"].sum()),
        "p1_strike": float(p1_row["Strike"]) if p1_row is not None else None,
        "n1_strike": float(n1_row["Strike"]) if n1_row is not None else None,
    }


def log_gex_snapshot(spot: float, stats: dict) -> str:
    hour_key = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:00 UTC")
    row = {
        "timestamp_utc": hour_key,
        "spot": round(spot, 2),
        "gamma_flip": round(stats["gamma_flip"], 2) if stats["gamma_flip"] else None,
        "net_gex_m": round(stats["net_gex"], 3),
        "net_vex_m": round(stats["net_vex"], 3),
        "net_cex_m_day": round(stats["net_cex"], 3),
        "p1_strike": stats["p1_strike"],
        "n1_strike": stats["n1_strike"],
        "max_pain": stats["max_pain"],
    }
    if os.path.exists(GEX_LOG_FILE):
        hist = pd.read_csv(GEX_LOG_FILE)
        if hour_key in hist["timestamp_utc"].values:
            return f"Already logged ({hour_key})"
        hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
    else:
        hist = pd.DataFrame([row])
    hist.to_csv(GEX_LOG_FILE, index=False)
    return f"Saved ({hour_key})"


# ---------- Tab 3: US Flow (True Historical FX-Adj Coinbase Premium + Spot/Perp CVD) ----------
@st.cache_data(ttl=120, show_spinner=False)
def get_us_flow_and_cvd() -> tuple[pd.DataFrame, dict, list[str]]:
    s = _make_session()
    errors = []

    usdt_usd_now, kraken_btc = 1.0, None
    try:
        kr_res = s.get(
            "https://api.kraken.com/0/public/Ticker",
            params={"pair": "XBTUSD,USDTZUSD"},
            timeout=HTTP_TIMEOUT,
        ).json()["result"]
        kraken_btc = float(kr_res["XXBTZUSD"]["c"][0])
        usdt_usd_now = float(kr_res["USDTZUSD"]["c"][0])
    except Exception as e:
        errors.append(f"Kraken Ticker: {e}")

    # True hourly USDT/USD history from Kraken OHLC (fixes static FX distortion!)
    fx_df = pd.DataFrame()
    try:
        fx_raw = s.get(
            "https://api.kraken.com/0/public/OHLC",
            params={"pair": "USDTZUSD", "interval": 60},
            timeout=HTTP_TIMEOUT,
        ).json()["result"]["USDTZUSD"]
        fx_df = pd.DataFrame(
            [{"Date": pd.to_datetime(int(r[0]), unit="s", utc=True), "usdt_usd": float(r[4])} for r in fx_raw]
        )
    except Exception as e:
        errors.append(f"Kraken USDT/USD OHLC: {e}")

    cb_df = pd.DataFrame()
    try:
        cb_raw = s.get(
            "https://api.exchange.coinbase.com/products/BTC-USD/candles",
            params={"granularity": 3600},
            timeout=HTTP_TIMEOUT,
        ).json()
        cb_df = pd.DataFrame(cb_raw, columns=["time", "low", "high", "open", "cb_close", "cb_vol"])
        cb_df["Date"] = pd.to_datetime(cb_df["time"], unit="s", utc=True)
        cb_df = cb_df[["Date", "cb_close"]].astype({"cb_close": float})
    except Exception as e:
        errors.append(f"Coinbase candles: {e}")

    bs_df = pd.DataFrame()
    try:
        bs_raw = s.get(
            "https://api.binance.com/api/v3/klines",
            params={"symbol": "BTCUSDT", "interval": "1h", "limit": 300},
            timeout=HTTP_TIMEOUT,
        ).json()
        bs_df = pd.DataFrame(
            [
                {
                    "Date": pd.to_datetime(int(k[0]), unit="ms", utc=True),
                    "bin_spot": float(k[4]),
                    "spot_vol": float(k[5]),
                    "spot_taker_buy": float(k[9]),
                }
                for k in bs_raw
            ]
        )
        bs_df["Spot CVD (BTC)"] = (2 * bs_df["spot_taker_buy"] - bs_df["spot_vol"]).cumsum()
    except Exception as e:
        errors.append(f"Binance Spot klines: {e}")

    bp_df = pd.DataFrame()
    try:
        bp_raw = s.get(
            "https://fapi.binance.com/fapi/v1/klines",
            params={"symbol": "BTCUSDT", "interval": "1h", "limit": 300},
            timeout=HTTP_TIMEOUT,
        ).json()
        bp_df = pd.DataFrame(
            [
                {
                    "Date": pd.to_datetime(int(k[0]), unit="ms", utc=True),
                    "perp_vol": float(k[5]),
                    "perp_taker_buy": float(k[9]),
                }
                for k in bp_raw
            ]
        )
        bp_df["Perp CVD (BTC)"] = (2 * bp_df["perp_taker_buy"] - bp_df["perp_vol"]).cumsum()
    except Exception as e:
        errors.append(f"Binance Perp klines: {e}")

    if cb_df.empty or bs_df.empty:
        return pd.DataFrame(), {"usdt_usd": usdt_usd_now, "kraken_btc": kraken_btc}, errors

    merged = cb_df.merge(bs_df, on="Date", how="inner")
    if not bp_df.empty:
        merged = merged.merge(bp_df[["Date", "Perp CVD (BTC)"]], on="Date", how="left")
    if not fx_df.empty:
        merged = merged.merge(fx_df, on="Date", how="left")
        merged["usdt_usd"] = merged["usdt_usd"].ffill().bfill().fillna(usdt_usd_now)
    else:
        merged["usdt_usd"] = usdt_usd_now

    merged = merged.sort_values("Date").reset_index(drop=True)
    merged["Raw Premium (%)"] = ((merged["cb_close"] - merged["bin_spot"]) / merged["bin_spot"]) * 100
    merged["bin_spot_usd"] = merged["bin_spot"] * merged["usdt_usd"]
    merged["FX-Adj Premium (%)"] = ((merged["cb_close"] - merged["bin_spot_usd"]) / merged["bin_spot_usd"]) * 100

    merged["Hour UTC"] = merged["Date"].dt.hour
    merged["Session"] = np.where((merged["Hour UTC"] >= 13) & (merged["Hour UTC"] <= 20), "US", "Asia/EU")

    latest_raw = float(merged["Raw Premium (%)"].iloc[-1])
    latest_fx = float(merged["FX-Adj Premium (%)"].iloc[-1])
    z_score = (latest_fx - float(merged["FX-Adj Premium (%)"].mean())) / (float(merged["FX-Adj Premium (%)"].std()) or 1e-9)
    pct_rank = float((merged["FX-Adj Premium (%)"] <= latest_fx).mean() * 100)

    signs = np.sign(merged["FX-Adj Premium (%)"].to_numpy())
    last_sign = signs[-1]
    streak = 0
    for val in reversed(signs):
        if val == last_sign and last_sign != 0:
            streak += 1
        else:
            break

    kraken_prem = None
    if kraken_btc:
        latest_bin_usd = float(merged["bin_spot_usd"].iloc[-1])
        kraken_prem = ((kraken_btc - latest_bin_usd) / latest_bin_usd) * 100

    meta = {
        "usdt_usd": usdt_usd_now,
        "fx_historical": not fx_df.empty,
        "kraken_btc": kraken_btc,
        "kraken_prem": kraken_prem,
        "latest_raw": latest_raw,
        "latest_fx": latest_fx,
        "z_score": z_score,
        "pct_rank": pct_rank,
        "streak_hrs": streak,
        "streak_dir": "Negative" if last_sign < 0 else "Positive",
        "us_avg": float(merged.loc[merged["Session"] == "US", "FX-Adj Premium (%)"].mean()),
        "non_us_avg": float(merged.loc[merged["Session"] == "Asia/EU", "FX-Adj Premium (%)"].mean()),
        "hours_count": len(merged),
    }
    return merged, meta, errors


# ---------- Main UI ----------
st.title("BTC Microstructure Desk v8")
tab1, tab2, tab3 = st.tabs(["Market Regime & Flows", "Options & Gamma Flip", "US Flow & CVD"])

with tab1:
    @st.fragment(run_every="60s")
    def render_live_regime():
        ctrl1, ctrl2, ctrl3 = st.columns([3.5, 1.3, 1])
        include_okx = ctrl2.toggle("Include OKX (VPN)", value=False)
        df, api_errors, updated_at = get_cross_exchange_data(include_okx)
        ctrl1.caption(f"Live 60s refresh  •  Last updated: **{updated_at}**")
        if ctrl3.button("Refresh", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        for err in api_errors:
            st.warning(f"API skipped ({err})")
        if df.empty:
            st.error("Kisi bhi exchange se data nahi mila.")
            return

        total_oi_btc = df["OI (BTC)"].sum()
        total_oi_usd_b = df["OI ($B)"].sum()
        oi_weighted_funding = (df["OI (BTC)"] * df["Funding 8h (%)"]).sum() / total_oi_btc
        oi_weighted_apr = oi_weighted_funding * 3 * 365
        funding_spread = df["Funding 8h (%)"].max() - df["Funding 8h (%)"].min()
        avg_price = (df["Price ($)"] * df["OI (BTC)"]).sum() / total_oi_btc

        try:
            stables, stable_hist = get_stablecoin_data()
            stable_val = f"${stables['mcap_b']:,.2f}B"
            stable_delta = f"{stables['chg_7d_pct']:+.2f}% (7d) | {stables['chg_30d_pct']:+.2f}% (30d)"
        except Exception as e:
            stable_hist, stable_val, stable_delta = pd.DataFrame(), "Error", str(e)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("BTC Price (OI-Wtd)", f"${avg_price:,.2f}")
        c2.metric(f"Combined OI ({len(df)} Venues)", f"{total_oi_btc:,.0f} BTC", delta=f"${total_oi_usd_b:,.2f}B notional")
        c3.metric("OI-Wtd Funding (8h)", f"{oi_weighted_funding:.4f}%", delta=f"{oi_weighted_apr:+.1f}% APR | Spread {funding_spread:.4f}%")
        c4.metric("USD Stablecoin MCap", stable_val, delta=stable_delta)

        col_l, col_r = st.columns(2)
        with col_l:
            fig_pie = px.pie(df, names="Exchange", values="OI (BTC)", hole=0.52, color_discrete_sequence=["#3b82f6", "#f59e0b", "#10b981", "#8b5cf6"])
            fig_pie.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(_style_fig(fig_pie, "OI Share by Venue (One-Sided BTC)", 340), use_container_width=True)

        with col_r:
            fig_bar = px.bar(df, x="Exchange", y="Funding 8h (%)", color="Exchange", text_auto=".4f", color_discrete_sequence=["#3b82f6", "#f59e0b", "#10b981", "#8b5cf6"])
            fig_bar.add_hline(y=oi_weighted_funding, line_dash="dash", line_color="#eab308", annotation_text=f"OI-Wtd {oi_weighted_funding:.4f}%")
            st.plotly_chart(_style_fig(fig_bar, "8h Normalized Funding Rate (%)", 340), use_container_width=True)

        if not stable_hist.empty:
            fig_stable = px.line(stable_hist, x="Date", y="MCap ($B)", markers=True)
            fig_stable.update_traces(line_color="#10b981", line_width=2.5)
            st.plotly_chart(_style_fig(fig_stable, "USD-Pegged Stablecoin Market Cap (30 Days)", 300), use_container_width=True)

        with st.expander("Venue Breakdown Table", expanded=True):
            df_display = df.copy()
            df_display["OI Share (%)"] = (df_display["OI (BTC)"] / total_oi_btc) * 100
            st.dataframe(
                df_display,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Price ($)": st.column_config.NumberColumn(format="$%,.2f"),
                    "OI (BTC)": st.column_config.NumberColumn(format="%,.0f BTC"),
                    "OI ($B)": st.column_config.NumberColumn(format="$%.2fB"),
                    "OI Share (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
                    "Funding 8h (%)": st.column_config.NumberColumn(format="%.4f%%"),
                    "Funding APR (%)": st.column_config.NumberColumn(format="%+.1f%%"),
                },
            )

    render_live_regime()

with tab2:
    top_l, top_r = st.columns([3, 1.2])
    top_l.subheader("Deribit Options — Black-76 GEX, Vanna & Charm")
    try:
        opt_df, spot = get_deribit_options()
        if opt_df.empty or spot <= 0:
            st.error("Deribit se options chain load nahi hui.")
        else:
            expiries = opt_df[["Expiry", "ExpiryDt"]].drop_duplicates().sort_values("ExpiryDt")["Expiry"].tolist()
            selected_exp = top_r.selectbox("Expiry", options=["ALL EXPIRIES"] + expiries, index=0)
            filtered = opt_df if selected_exp == "ALL EXPIRIES" else opt_df[opt_df["Expiry"] == selected_exp]
            stats = compute_gex_and_max_pain(filtered, spot)
            strike_gex, gamma_flip, max_pain = stats["strike_gex"], stats["gamma_flip"], stats["max_pain"]

            if selected_exp == "ALL EXPIRIES":
                st.caption(f"History Logger: `{GEX_LOG_FILE}` — {log_gex_snapshot(spot, stats)}")

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Deribit Forward Ref", f"${spot:,.0f}")
            if gamma_flip:
                k2.metric("Gamma Flip (Black-76)", f"${gamma_flip:,.0f}", delta=f"{((spot - gamma_flip) / gamma_flip) * 100:+.2f}% vs flip")
            else:
                k2.metric("Gamma Flip (Black-76)", "Out of ±30%")
            k3.metric("Max Pain", f"${max_pain:,.0f}" if max_pain else "N/A")
            k4.metric("Net GEX ($M / 1%)", f"{stats['net_gex']:+,.2f}M")

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("P1 (Top +GEX)", f"${stats['p1_strike']:,.0f}" if stats["p1_strike"] else "N/A")
            m2.metric("N1 (Top -GEX)", f"${stats['n1_strike']:,.0f}" if stats["n1_strike"] else "N/A")
            m3.metric("Net Vanna ($M / +1% IV)", f"{stats['net_vex']:+,.2f}M")
            m4.metric("Net Charm ($M / day)", f"{stats['net_cex']:+,.2f}M")

            upper_bound = max(spot * 1.35, (stats["p1_strike"] * 1.03) if stats["p1_strike"] else spot * 1.35)
            zoom = strike_gex[(strike_gex["Strike"] >= spot * 0.65) & (strike_gex["Strike"] <= upper_bound)]

            fig_gex = go.Figure()
            fig_gex.add_bar(
                x=zoom["Strike"],
                y=zoom["GEX ($M)"],
                marker_color=np.where(zoom["GEX ($M)"] >= 0, "#10b981", "#ef4444"),
                name="Net GEX ($M)",
            )
            fig_gex.add_hline(y=0, line_color="#4b5563", line_width=1)
            fig_gex.add_vline(x=spot, line_dash="solid", line_color="#ffffff", line_width=1.5)
            fig_gex.add_annotation(x=spot, y=1.06, yref="paper", text=f"Spot ${spot:,.0f}", showarrow=False, font=dict(color="#ffffff", size=11), xanchor="right")
            if gamma_flip:
                fig_gex.add_vline(x=gamma_flip, line_dash="dash", line_color="#eab308", line_width=1.5)
                fig_gex.add_annotation(x=gamma_flip, y=1.06, yref="paper", text=f"Flip ${gamma_flip:,.0f}", showarrow=False, font=dict(color="#eab308", size=11), xanchor="left")
            st.plotly_chart(_style_fig(fig_gex, f"Strike-wise Net GEX — {selected_exp} ($M per 1% move)", 440), use_container_width=True)

            if os.path.exists(GEX_LOG_FILE):
                with st.expander("Saved GEX History Log (`gex_history.csv`)"):
                    st.dataframe(pd.read_csv(GEX_LOG_FILE).tail(24), use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Deribit options error: {e}")

with tab3:
    st.subheader("US Institutional Flow & Spot vs. Perp CVD")
    flow_df, flow_meta, flow_errs = get_us_flow_and_cvd()
    for err in flow_errs:
        st.warning(f"Feed warning ({err})")

    if flow_df.empty:
        st.error("Coinbase / Binance klines load nahi hue.")
    else:
        fx_mode = "Kraken 1h USDT/USD" if flow_meta.get("fx_historical") else "Live snapshot USDT/USD"
        st.caption(f"FX adjustment source: **{fx_mode}**  •  Window: **{flow_meta['hours_count']}h**  •  Session split: US (13–20 UTC) vs Asia/EU")

        u1, u2, u3, u4 = st.columns(4)
        u1.metric("FX-Adj Coinbase Prem", f"{flow_meta['latest_fx']:+.4f}%", delta=f"Raw: {flow_meta['latest_raw']:+.4f}% | USDT: {flow_meta['usdt_usd']:.5f}")
        u2.metric("Z-Score", f"{flow_meta['z_score']:+.2f}", delta=f"{flow_meta['pct_rank']:.1f}th percentile")
        u3.metric("Kraken BTC-USD Prem", f"{flow_meta['kraken_prem']:+.4f}%" if flow_meta["kraken_prem"] is not None else "N/A", delta=f"Kraken ${flow_meta['kraken_btc']:,.0f}" if flow_meta["kraken_btc"] else None)
        u4.metric(f"{flow_meta['streak_dir']} Streak", f"{flow_meta['streak_hrs']} hrs", delta=f"US {flow_meta['us_avg']:+.3f}% | Asia/EU {flow_meta['non_us_avg']:+.3f}%")

        fig_prem = go.Figure()
        fig_prem.add_bar(
            x=flow_df["Date"],
            y=flow_df["FX-Adj Premium (%)"],
            marker_color=np.where(flow_df["FX-Adj Premium (%)"] >= 0, "#10b981", "#ef4444"),
            name="FX-Adj Premium (%)",
        )
        fig_prem.add_trace(
            go.Scatter(
                x=flow_df["Date"],
                y=flow_df["Raw Premium (%)"],
                mode="lines",
                line=dict(color="rgba(226,232,240,0.5)", width=1.2),
                name="Raw (CoinGlass-style)",
            )
        )
        fig_prem.add_hline(y=0, line_color="#64748b", line_width=1)
        st.plotly_chart(_style_fig(fig_prem, "Hourly Coinbase Premium: FX-Adjusted vs. Raw (%)", 350), use_container_width=True)

        col_cvd, col_hist = st.columns([1.4, 1])
        with col_cvd:
            fig_cvd = go.Figure()
            fig_cvd.add_trace(go.Scatter(x=flow_df["Date"], y=flow_df["Spot CVD (BTC)"], mode="lines", name="Binance Spot CVD", line=dict(color="#10b981", width=2.2)))
            if "Perp CVD (BTC)" in flow_df.columns:
                fig_cvd.add_trace(go.Scatter(x=flow_df["Date"], y=flow_df["Perp CVD (BTC)"], mode="lines", name="Binance Perp CVD", line=dict(color="#f59e0b", width=2.2)))
            fig_cvd.add_hline(y=0, line_color="#475569", line_width=1)
            st.plotly_chart(_style_fig(fig_cvd, "Spot vs. Perp CVD (1h Taker Flow)", 340), use_container_width=True)

        with col_hist:
            fig_hist = px.histogram(flow_df, x="FX-Adj Premium (%)", nbins=28, color_discrete_sequence=["#3b82f6"])
            fig_hist.add_vline(x=0, line_color="#64748b", line_width=1)
            fig_hist.add_vline(x=flow_meta["latest_fx"], line_dash="dash", line_color="#eab308", annotation_text="Now")
            st.plotly_chart(_style_fig(fig_hist, "FX-Adj Premium Distribution", 340), use_container_width=True)