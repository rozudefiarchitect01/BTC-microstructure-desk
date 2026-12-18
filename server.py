import concurrent.futures
import math
import os
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI
from fastapi.responses import FileResponse
from scipy.stats import norm

try:
    from liquidity_depth import get_liquidity_snapshot
except Exception as _imp_err:
    get_liquidity_snapshot = None
    _DEPTH_IMPORT_ERR = str(_imp_err)
else:
    _DEPTH_IMPORT_ERR = None

app = FastAPI(title="BTC Microstructure Desk")

IST = timezone(timedelta(hours=5, minutes=30))
HTTP_TIMEOUT = 10
FOUR_HOUR_FLOOR = 4.0 / (365.0 * 24.0)
GEX_LOG_FILE = "gex_history.csv"
LIQ_LOG_FILE = os.path.join("data", "liquidations_live.csv")

_cache: dict = {}


def _get_cached(key: str, ttl: int, fn):
    now = time.time()
    if key in _cache and (now - _cache[key][0]) < ttl:
        return _cache[key][1]
    val = fn()
    _cache[key] = (now, val)
    return val


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "BTC-Microstructure-Desk/2.3"})
    return s


# ---------- 1. Cross-Exchange Perps & Stablecoins ----------
def _fetch_binance() -> dict:
    s = _session()
    price = float(s.get("https://fapi.binance.com/fapi/v1/ticker/price", params={"symbol": "BTCUSDT"}, timeout=HTTP_TIMEOUT).json()["price"])
    oi_btc = float(s.get("https://fapi.binance.com/fapi/v1/openInterest", params={"symbol": "BTCUSDT"}, timeout=HTTP_TIMEOUT).json()["openInterest"])
    fund = float(s.get("https://fapi.binance.com/fapi/v1/premiumIndex", params={"symbol": "BTCUSDT"}, timeout=HTTP_TIMEOUT).json()["lastFundingRate"]) * 100
    return {"exchange": "Binance", "price": price, "oi_btc": oi_btc, "oi_usd_b": (oi_btc * price) / 1e9, "funding_8h": fund, "funding_apr": fund * 3 * 365}


def _fetch_bybit() -> dict:
    s = _session()
    row = s.get("https://api.bybit.com/v5/market/tickers", params={"category": "linear", "symbol": "BTCUSDT"}, timeout=HTTP_TIMEOUT).json()["result"]["list"][0]
    price, oi_btc, fund = float(row["lastPrice"]), float(row["openInterest"]), float(row["fundingRate"]) * 100
    return {"exchange": "Bybit", "price": price, "oi_btc": oi_btc, "oi_usd_b": (oi_btc * price) / 1e9, "funding_8h": fund, "funding_apr": fund * 3 * 365}


def _fetch_hyperliquid() -> dict:
    s = _session()
    data = s.post("https://api.hyperliquid.xyz/info", json={"type": "metaAndAssetCtxs"}, timeout=HTTP_TIMEOUT).json()
    idx = next(i for i, a in enumerate(data[0]["universe"]) if a["name"] == "BTC")
    ctx = data[1][idx]
    price = float(ctx["markPx"])
    oi_btc = float(ctx["openInterest"]) / 2.0  # One-sided parity
    fund = float(ctx["funding"]) * 8.0 * 100  # 8h parity
    return {"exchange": "Hyperliquid", "price": price, "oi_btc": oi_btc, "oi_usd_b": (oi_btc * price) / 1e9, "funding_8h": fund, "funding_apr": fund * 3 * 365}


def _fetch_okx() -> dict:
    s = _session()
    oi_btc = float(s.get("https://www.okx.com/api/v5/public/open-interest", params={"instType": "SWAP", "instId": "BTC-USDT-SWAP"}, timeout=5).json()["data"][0]["oiCcy"])
    fund = float(s.get("https://www.okx.com/api/v5/public/funding-rate", params={"instId": "BTC-USDT-SWAP"}, timeout=5).json()["data"][0]["fundingRate"]) * 100
    price = float(s.get("https://www.okx.com/api/v5/market/ticker", params={"instId": "BTC-USDT-SWAP"}, timeout=5).json()["data"][0]["last"])
    return {"exchange": "OKX", "price": price, "oi_btc": oi_btc, "oi_usd_b": (oi_btc * price) / 1e9, "funding_8h": fund, "funding_apr": fund * 3 * 365}


def _build_stables(range_key: str = "30D"):
    res = _session().get("https://stablecoins.llama.fi/stablecoincharts/all", timeout=15).json()
    all_pts = [
        {
            "date": datetime.fromtimestamp(int(e["date"]), tz=timezone.utc).strftime("%d %b %Y"),
            "mcap_b": round(e.get("totalCirculatingUSD", {}).get("peggedUSD", 0) / 1e9, 2),
        }
        for e in res
    ]
    latest = all_pts[-1]["mcap_b"]
    d7 = all_pts[-8]["mcap_b"] if len(all_pts) >= 8 else latest
    d30 = all_pts[-31]["mcap_b"] if len(all_pts) >= 31 else all_pts[0]["mcap_b"]
    meta = {
        "mcap_b": latest,
        "chg_7d": round(((latest - d7) / d7) * 100, 2) if d7 else 0.0,
        "chg_30d": round(((latest - d30) / d30) * 100, 2) if d30 else 0.0,
    }
    slice_map = {"30D": -31, "90D": -91, "1Y": -366, "ALL": 0}
    idx = slice_map.get(range_key.upper(), -31)
    hist = all_pts[idx:] if idx < 0 else all_pts[::7]
    return meta, hist


def _build_regime(include_okx: bool = True, stable_range: str = "30D"):
    tasks = {"Binance": _fetch_binance, "Bybit": _fetch_bybit, "Hyperliquid": _fetch_hyperliquid}
    if include_okx:
        tasks["OKX"] = _fetch_okx

    rows, errors = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = {pool.submit(fn): name for name, fn in tasks.items()}
        for fut in concurrent.futures.as_completed(futs):
            try:
                rows.append(fut.result())
            except Exception as e:
                errors.append(f"{futs[fut]}: {e}")

    rows.sort(key=lambda x: x["oi_btc"], reverse=True)
    total_oi = sum(r["oi_btc"] for r in rows) or 1.0
    total_usd_b = sum(r["oi_usd_b"] for r in rows)
    avg_price = sum(r["price"] * r["oi_btc"] for r in rows) / total_oi
    wtd_fund = sum(r["funding_8h"] * r["oi_btc"] for r in rows) / total_oi
    for r in rows:
        r["oi_share"] = round((r["oi_btc"] / total_oi) * 100, 2)

    stable_meta, stables_hist = {"mcap_b": 0, "chg_7d": 0, "chg_30d": 0}, []
    try:
        stable_meta, stables_hist = _get_cached(f"stables_{stable_range}", 300, lambda: _build_stables(stable_range))
    except Exception as e:
        errors.append(f"DefiLlama: {e}")

    return {
        "updated_at": datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST"),
        "avg_price": round(avg_price, 2),
        "total_oi_btc": round(total_oi, 0),
        "total_oi_usd_b": round(total_usd_b, 2),
        "wtd_funding_8h": round(wtd_fund, 4),
        "wtd_funding_apr": round(wtd_fund * 3 * 365, 2),
        "spread_8h": round(max(r["funding_8h"] for r in rows) - min(r["funding_8h"] for r in rows), 4) if rows else 0,
        "venues": rows,
        "stable_meta": stable_meta,
        "stables_hist": stables_hist,
        "errors": errors,
    }


# ---------- 2. Deribit Black-76 Math Engine ----------
def _bs76(F: float, K: float, T: float, sigma: float, opt_type: str = "C"):
    """Black-76 (r=0) Gamma, Vanna, 1-day Charm, and Forward Delta."""
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0, 0.0, 0.0, 0.0
    sq = math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    pdf = float(norm.pdf(d1))
    gamma = pdf / (F * sigma * sq)
    vanna = -pdf * (d2 / sigma)
    charm_1d = pdf * (d2 / (2.0 * T * 365.0))
    delta = float(norm.cdf(d1)) if opt_type == "C" else float(norm.cdf(d1) - 1.0)
    return gamma, vanna, charm_1d, delta


def _fetch_deribit_options_df():
    res = _session().get(
        "https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
        params={"currency": "BTC", "kind": "option"},
        timeout=15,
    ).json()["result"]
    now = datetime.now(timezone.utc)
    rows, spots = [], []
    for item in res:
        parts = item["instrument_name"].split("-")
        if len(parts) != 4:
            continue
        _, exp_s, strike_s, otype = parts
        oi = float(item.get("open_interest") or 0.0)
        iv = float(item.get("mark_iv") or 0.0) / 100.0
        und = float(item.get("underlying_price") or 0.0)
        if oi <= 0 or iv <= 0 or und <= 0:
            continue
        exp_dt = datetime.strptime(exp_s, "%d%b%y").replace(hour=8, minute=0, tzinfo=timezone.utc)
        t_yr = max((exp_dt - now).total_seconds() / (365.0 * 24 * 3600), FOUR_HOUR_FLOOR)
        spots.append(und)
        rows.append(
            {
                "expiry": exp_s,
                "exp_dt": exp_dt,
                "dte": round((exp_dt - now).total_seconds() / 86400.0, 1),
                "strike": float(strike_s),
                "type": otype,
                "oi": oi,
                "iv": iv,
                "t": t_yr,
                "fwd": und,
            }
        )
    df = pd.DataFrame(rows)
    return df, float(np.median(spots))


def _log_gex_snapshot(spot: float, flip, net_gex: float, net_vex: float, net_cex: float, p1: float, n1: float, max_pain: float):
    hour_key = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:00 UTC")
    row = {
        "timestamp_utc": hour_key,
        "spot": round(spot, 2),
        "gamma_flip": round(flip, 2) if flip else None,
        "net_gex_m": round(net_gex, 3),
        "net_vex_m": round(net_vex, 3),
        "net_cex_m_day": round(net_cex, 3),
        "p1_strike": p1,
        "n1_strike": n1,
        "max_pain": max_pain,
    }
    if os.path.exists(GEX_LOG_FILE):
        hist = pd.read_csv(GEX_LOG_FILE)
        if hour_key not in hist["timestamp_utc"].values:
            hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
            hist.to_csv(GEX_LOG_FILE, index=False)
    else:
        pd.DataFrame([row]).to_csv(GEX_LOG_FILE, index=False)


def _read_gex_history() -> list[dict]:
    if not os.path.exists(GEX_LOG_FILE):
        return []
    df = pd.read_csv(GEX_LOG_FILE).tail(168)
    return df.replace({np.nan: None}).to_dict(orient="records")


def _build_gex(expiry: str = "ALL"):
    df, spot = _get_cached("deribit_opt_df", 180, _fetch_deribit_options_df)
    expiries = df[["expiry", "exp_dt"]].drop_duplicates().sort_values("exp_dt")["expiry"].tolist()
    work = df.copy() if expiry == "ALL" else df[df["expiry"] == expiry].copy()

    greeks = [_bs76(r.fwd, r.strike, r.t, r.iv, r.type) for r in work.itertuples(index=False)]
    work["sign"] = np.where(work["type"] == "C", 1.0, -1.0)
    work["gex"] = work["sign"] * [g[0] for g in greeks] * work["oi"] * (work["fwd"] ** 2) * 0.01 / 1e6
    work["vex"] = work["sign"] * [g[1] for g in greeks] * work["oi"] * work["fwd"] * 0.01 / 1e6
    work["cex"] = work["sign"] * [g[2] for g in greeks] * work["oi"] * work["fwd"] / 1e6

    sg = work.groupby("strike", as_index=False)["gex"].sum().sort_values("strike")
    p1 = float(sg.loc[sg["gex"].idxmax(), "strike"])
    n1 = float(sg.loc[sg["gex"].idxmin(), "strike"])

    grid = np.linspace(spot * 0.70, spot * 1.30, 75)
    fwds, ks, ts, ivs, ois, signs = (
        work["fwd"].to_numpy(),
        work["strike"].to_numpy(),
        work["t"].to_numpy(),
        work["iv"].to_numpy(),
        work["oi"].to_numpy(),
        work["sign"].to_numpy(),
    )
    curve = []
    for px in grid:
        sc = px / spot
        fs = fwds * sc
        gs = np.array([_bs76(fs[i], ks[i], ts[i], ivs[i], "C")[0] for i in range(len(fs))])
        curve.append(float(np.sum(signs * gs * ois * (fs ** 2) * 0.01 / 1e6)))

    flip = None
    for i in range(len(grid) - 1):
        if curve[i] * curve[i + 1] < 0:
            flip = float(grid[i] - curve[i] * (grid[i + 1] - grid[i]) / (curve[i + 1] - curve[i]))
            break

    calls, puts = work[work["type"] == "C"], work[work["type"] == "P"]
    max_pain = float(
        min(
            work["strike"].unique(),
            key=lambda st: np.sum(np.maximum(st - calls["strike"].to_numpy(), 0) * calls["oi"].to_numpy())
            + np.sum(np.maximum(puts["strike"].to_numpy() - st, 0) * puts["oi"].to_numpy()),
        )
    )

    net_gex = float(work["gex"].sum())
    net_vex = float(work["vex"].sum())
    net_cex = float(work["cex"].sum())

    if expiry == "ALL":
        _log_gex_snapshot(spot, flip, net_gex, net_vex, net_cex, p1, n1, max_pain)

    upper = max(spot * 1.35, p1 * 1.03)
    zoom = sg[(sg["strike"] >= spot * 0.65) & (sg["strike"] <= upper)]

    return {
        "expiries": expiries,
        "selected": expiry,
        "spot": round(spot, 0),
        "gamma_flip": round(flip, 0) if flip else None,
        "flip_dist_pct": round(((spot - flip) / flip) * 100, 2) if flip else None,
        "max_pain": max_pain,
        "net_gex": round(net_gex, 2),
        "net_vex": round(net_vex, 2),
        "net_cex": round(net_cex, 2),
        "p1": p1,
        "n1": n1,
        "strikes": [float(x) for x in zoom["strike"].tolist()],
        "gex_vals": [round(float(x), 3) for x in zoom["gex"].tolist()],
        "history": _read_gex_history(),
    }


# ---------- 3. Volatility, Interpolated 25D Skew/Butterfly & Futures Basis ----------
def _build_vol_basis():
    df, spot = _get_cached("deribit_opt_df", 180, _fetch_deribit_options_df)
    s = _session()

    rv_latest = None
    try:
        hv_res = s.get(
            "https://www.deribit.com/api/v2/public/get_historical_volatility",
            params={"currency": "BTC"},
            timeout=HTTP_TIMEOUT,
        ).json()["result"]
        if hv_res:
            rv_latest = round(float(hv_res[-1][1]), 2)
    except Exception:
        rv_latest = None

    work = df.copy()
    work["log_m"] = np.log(work["strike"] / work["fwd"])
    work["delta"] = [
        _bs76(r.fwd, r.strike, r.t, r.iv, r.type)[3]
        for r in work.itertuples(index=False)
    ]

    term_rows = []
    for exp_s, grp in work.groupby("expiry"):
        dte = float(grp["dte"].iloc[0])
        if dte < 0.5:
            continue

        atm_grp = grp.groupby("log_m", as_index=False)["iv"].mean().sort_values("log_m")
        if atm_grp["log_m"].min() <= 0.0 <= atm_grp["log_m"].max():
            atm_iv = float(np.interp(0.0, atm_grp["log_m"].to_numpy(), atm_grp["iv"].to_numpy())) * 100.0
        else:
            atm_iv = float(atm_grp.loc[atm_grp["log_m"].abs().idxmin(), "iv"]) * 100.0

        calls = grp[grp["type"] == "C"].sort_values("delta")
        puts = grp[grp["type"] == "P"].sort_values("delta")

        c25_iv = p25_iv = skew_25d = bf_25d = None
        if len(calls) >= 2 and calls["delta"].min() <= 0.25 <= calls["delta"].max():
            c25_iv = float(np.interp(0.25, calls["delta"].to_numpy(), calls["iv"].to_numpy())) * 100.0
        if len(puts) >= 2 and puts["delta"].min() <= -0.25 <= puts["delta"].max():
            p25_iv = float(np.interp(-0.25, puts["delta"].to_numpy(), puts["iv"].to_numpy())) * 100.0

        if c25_iv is not None and p25_iv is not None:
            skew_25d = round(c25_iv - p25_iv, 2)
            bf_25d = round(0.5 * (c25_iv + p25_iv) - atm_iv, 2)

        term_rows.append(
            {
                "expiry": exp_s,
                "dte": dte,
                "atm_iv": round(atm_iv, 2),
                "c25_iv": round(c25_iv, 2) if c25_iv is not None else None,
                "p25_iv": round(p25_iv, 2) if p25_iv is not None else None,
                "skew_25d": skew_25d,
                "bf_25d": bf_25d,
            }
        )

    term_rows.sort(key=lambda x: x["dte"])
    term_rows = term_rows[:10]

    front_iv = term_rows[0]["atm_iv"] if term_rows else None
    vrp = round(front_iv - rv_latest, 2) if (front_iv is not None and rv_latest is not None) else None

    basis_rows = []
    try:
        idx_price = float(
            s.get(
                "https://www.deribit.com/api/v2/public/get_index_price",
                params={"index_name": "btc_usd"},
                timeout=HTTP_TIMEOUT,
            ).json()["result"]["index_price"]
        )
        futs = s.get(
            "https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
            params={"currency": "BTC", "kind": "future"},
            timeout=HTTP_TIMEOUT,
        ).json()["result"]
        now = datetime.now(timezone.utc)
        for f in futs:
            name = f["instrument_name"]
            if name == "BTC-PERPETUAL" or "-" not in name:
                continue
            exp_s = name.split("-")[1]
            try:
                exp_dt = datetime.strptime(exp_s, "%d%b%y").replace(hour=8, minute=0, tzinfo=timezone.utc)
            except ValueError:
                continue
            dte = (exp_dt - now).total_seconds() / 86400.0
            if dte < 1.0:
                continue
            mp = float(f.get("mark_price") or 0)
            if mp <= 0 or idx_price <= 0:
                continue
            ann_basis = ((mp - idx_price) / idx_price) * (365.0 / dte) * 100.0
            basis_rows.append(
                {
                    "contract": name,
                    "dte": round(dte, 1),
                    "mark": round(mp, 1),
                    "ann_basis_pct": round(ann_basis, 2),
                    "oi_m": round(float(f.get("open_interest") or 0) / 1e6, 2),
                }
            )
        basis_rows.sort(key=lambda x: x["dte"])
    except Exception:
        basis_rows = []

    return {
        "front_iv": front_iv,
        "rv_latest": rv_latest,
        "vrp": vrp,
        "front_skew": term_rows[0]["skew_25d"] if term_rows else None,
        "front_bf": term_rows[0]["bf_25d"] if term_rows else None,
        "term": term_rows,
        "basis": basis_rows,
    }


# ---------- 4. US Flow (Kraken 1h FX-Adj Coinbase Premium + Session Split + Spot/Perp CVD) ----------
def _build_us_flow():
    s = _session()
    kr = s.get("https://api.kraken.com/0/public/Ticker", params={"pair": "XBTUSD,USDTZUSD"}, timeout=HTTP_TIMEOUT).json()["result"]
    kraken_btc, usdt_now = float(kr["XXBTZUSD"]["c"][0]), float(kr["USDTZUSD"]["c"][0])

    fx_raw = s.get("https://api.kraken.com/0/public/OHLC", params={"pair": "USDTZUSD", "interval": 60}, timeout=HTTP_TIMEOUT).json()["result"]["USDTZUSD"]
    fx_df = pd.DataFrame([{"Date": pd.to_datetime(int(r[0]), unit="s", utc=True), "usdt_usd": float(r[4])} for r in fx_raw])

    cb_raw = s.get("https://api.exchange.coinbase.com/products/BTC-USD/candles", params={"granularity": 3600}, timeout=HTTP_TIMEOUT).json()
    cb_df = pd.DataFrame(cb_raw, columns=["t", "l", "h", "o", "cb", "v"])
    cb_df["Date"] = pd.to_datetime(cb_df["t"], unit="s", utc=True)
    cb_df = cb_df[["Date", "cb"]].astype({"cb": float})

    bs_raw = s.get("https://api.binance.com/api/v3/klines", params={"symbol": "BTCUSDT", "interval": "1h", "limit": 240}, timeout=HTTP_TIMEOUT).json()
    if not isinstance(bs_raw, list) or len(bs_raw) == 0:
        raise RuntimeError(f"Binance spot klines error: {str(bs_raw)[:120]}")
    bs_df = pd.DataFrame([{"Date": pd.to_datetime(int(k[0]), unit="ms", utc=True), "bs": float(k[4]), "sv": float(k[5]), "stb": float(k[9])} for k in bs_raw])
    bs_df["spot_cvd"] = (2 * bs_df["stb"] - bs_df["sv"]).cumsum()

    bp_raw = s.get("https://fapi.binance.com/fapi/v1/klines", params={"symbol": "BTCUSDT", "interval": "1h", "limit": 240}, timeout=HTTP_TIMEOUT).json()
    if not isinstance(bp_raw, list) or len(bp_raw) == 0:
        raise RuntimeError(f"Binance perp klines error: {str(bp_raw)[:120]}")

    bp_df = pd.DataFrame([{"Date": pd.to_datetime(int(k[0]), unit="ms", utc=True), "pv": float(k[5]), "ptb": float(k[9])} for k in bp_raw])
    bp_df["perp_cvd"] = (2 * bp_df["ptb"] - bp_df["pv"]).cumsum()

    m = cb_df.merge(bs_df, on="Date").merge(bp_df[["Date", "perp_cvd"]], on="Date", how="left").merge(fx_df, on="Date", how="left")
    m["usdt_usd"] = m["usdt_usd"].ffill().bfill().fillna(usdt_now)
    m = m.sort_values("Date").reset_index(drop=True)
    m["raw_prem"] = ((m["cb"] - m["bs"]) / m["bs"]) * 100
    m["bs_usd"] = m["bs"] * m["usdt_usd"]
    m["fx_prem"] = ((m["cb"] - m["bs_usd"]) / m["bs_usd"]) * 100
    m["hour"] = m["Date"].dt.hour
    m["session"] = np.where((m["hour"] >= 13) & (m["hour"] <= 20), "US", "Asia/EU")

    latest_fx = float(m["fx_prem"].iloc[-1])
    z = (latest_fx - float(m["fx_prem"].mean())) / (float(m["fx_prem"].std()) or 1e-9)
    pct_rank = float((m["fx_prem"] <= latest_fx).mean() * 100)
    kraken_prem = ((kraken_btc - float(m["bs_usd"].iloc[-1])) / float(m["bs_usd"].iloc[-1])) * 100

    signs = np.sign(m["fx_prem"].to_numpy())
    last_s = signs[-1]
    streak = 0
    for v in reversed(signs):
        if v == last_s and last_s != 0:
            streak += 1
        else:
            break

    counts, edges = np.histogram(m["fx_prem"].to_numpy(), bins=24)
    hist_bins = [f"{edges[i]:+.3f}%" for i in range(len(counts))]

    return {
        "latest_fx": round(latest_fx, 4),
        "latest_raw": round(float(m["raw_prem"].iloc[-1]), 4),
        "usdt_usd": round(usdt_now, 5),
        "z_score": round(z, 2),
        "pct_rank": round(pct_rank, 1),
        "streak_hrs": streak,
        "streak_dir": "Negative" if last_s < 0 else "Positive",
        "us_avg": round(float(m.loc[m["session"] == "US", "fx_prem"].mean()), 4),
        "non_us_avg": round(float(m.loc[m["session"] == "Asia/EU", "fx_prem"].mean()), 4),
        "kraken_btc": round(kraken_btc, 0),
        "kraken_prem": round(kraken_prem, 4),
        "dates": m["Date"].dt.strftime("%d %b %H:%M").tolist(),
        "fx_prem": [round(float(x), 4) for x in m["fx_prem"].tolist()],
        "raw_prem": [round(float(x), 4) for x in m["raw_prem"].tolist()],
        "spot_cvd": [round(float(x), 1) for x in m["spot_cvd"].tolist()],
        "perp_cvd": [round(float(x), 1) for x in m["perp_cvd"].fillna(0).tolist()],
        "hist_bins": hist_bins,
        "hist_counts": [int(c) for c in counts],
    }


# ---------- 5. Composite Institutional Regime Score (-100 to +100) ----------
def _build_overview(include_okx: bool = True):
    errors = []
    reg = gex = usf = None

    try:
        reg = _get_cached(f"regime_{include_okx}_30D", 45, lambda: _build_regime(include_okx, "30D"))
    except Exception as e:
        errors.append(f"Regime: {e}")

    try:
        gex = _get_cached("gex_ALL", 180, lambda: _build_gex("ALL"))
    except Exception as e:
        errors.append(f"GEX: {e}")

    try:
        usf = _get_cached("usflow", 120, _build_us_flow)
    except Exception as e:
        errors.append(f"USFlow: {e}")

    cb_score = float(np.clip(usf["z_score"] * 12.5, -25, 25)) if usf else 0.0

    if usf and len(usf["spot_cvd"]) > 1:
        spot_chg = usf["spot_cvd"][-1] - usf["spot_cvd"][max(0, len(usf["spot_cvd"]) - 25)]
        perp_chg = usf["perp_cvd"][-1] - usf["perp_cvd"][max(0, len(usf["perp_cvd"]) - 25)]
        if spot_chg > 0 and spot_chg >= perp_chg:
            cvd_score = 25.0
        elif spot_chg > 0:
            cvd_score = 12.0
        elif spot_chg < 0 and perp_chg > 0:
            cvd_score = -22.0
        else:
            cvd_score = -15.0
    else:
        cvd_score = 0.0

    if not gex or gex["flip_dist_pct"] is None:
        gex_score = 0.0
    elif gex["flip_dist_pct"] >= 0:
        gex_score = float(np.clip(10 + gex["flip_dist_pct"] * 2, 0, 20))
    else:
        gex_score = float(np.clip(-10 + gex["flip_dist_pct"] * 2, -20, 0))

    if reg:
        f8 = reg["wtd_funding_8h"]
        if 0 <= f8 <= 0.01:
            fund_score = 12.0
        elif f8 > 0.015:
            fund_score = -15.0
        elif f8 > 0.01:
            fund_score = -5.0
        else:
            fund_score = 6.0
        st_score = float(np.clip(reg["stable_meta"]["chg_30d"] * 5.0, -15, 15))
    else:
        fund_score = 0.0
        st_score = 0.0

    total_score = round(cb_score + cvd_score + gex_score + fund_score + st_score, 1)
    if total_score >= 35:
        verdict = "Spot-Led Bullish"
    elif total_score <= -35:
        verdict = "Risk-Off / High Volatility"
    else:
        verdict = "Mixed / Range Regime"

    return {
        "total_score": total_score,
        "verdict": verdict,
        "is_partial": len(errors) > 0,
        "errors": errors,
        "updated_at": reg["updated_at"] if reg else datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST"),
        "spot": reg["avg_price"] if reg else (gex["spot"] if gex else None),
        "components": [
            {"name": "FX-Adj Coinbase Prem (25)", "score": round(cb_score, 1)},
            {"name": "Spot vs Perp CVD (25)", "score": round(cvd_score, 1)},
            {"name": "Spot vs Gamma Flip (20)", "score": round(gex_score, 1)},
            {"name": "OI-Wtd Funding (15)", "score": round(fund_score, 1)},
            {"name": "Stablecoin 30D Flow (15)", "score": round(st_score, 1)},
        ],
    }


# ---------- 6. Verified L2 Order Book Depth & Real Forced Liquidations ----------
def _build_depth() -> dict:
    if get_liquidity_snapshot is None:
        return {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "healthy_venues": 0,
            "total_venues": 3,
            "is_partial": True,
            "aggregate_0_5pct": {"bid_usd": 0, "ask_usd": 0, "imbalance_pct": 0, "any_truncated": True},
            "aggregate_1pct": {"bid_usd": 0, "ask_usd": 0, "imbalance_pct": 0, "any_truncated": True},
            "aggregate_2pct": {"bid_usd": 0, "ask_usd": 0, "imbalance_pct": 0, "any_truncated": True},
            "venues": {},
            "errors": {"import": _DEPTH_IMPORT_ERR or "liquidity_depth.py not found"},
        }
    return get_liquidity_snapshot()


def _build_liquidations(limit: int = 50) -> dict:
    if not os.path.exists(LIQ_LOG_FILE):
        return {
            "log_exists": False,
            "total_events": 0,
            "long_usd_total": 0.0,
            "short_usd_total": 0.0,
            "long_usd_24h": 0.0,
            "short_usd_24h": 0.0,
            "recent": [],
        }

    df = pd.read_csv(LIQ_LOG_FILE)
    if df.empty:
        return {
            "log_exists": True,
            "total_events": 0,
            "long_usd_total": 0.0,
            "short_usd_total": 0.0,
            "long_usd_24h": 0.0,
            "short_usd_24h": 0.0,
            "recent": [],
        }

    df["notional_usd"] = pd.to_numeric(df["notional_usd"], errors="coerce").fillna(0.0)
    df["dt"] = pd.to_datetime(df["timestamp_utc"], utc=True, errors="coerce")
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=24)
    df24 = df[df["dt"] >= cutoff]

    long_tot = float(df.loc[df["liquidated_position"] == "LONG", "notional_usd"].sum())
    short_tot = float(df.loc[df["liquidated_position"] == "SHORT", "notional_usd"].sum())
    long_24 = float(df24.loc[df24["liquidated_position"] == "LONG", "notional_usd"].sum())
    short_24 = float(df24.loc[df24["liquidated_position"] == "SHORT", "notional_usd"].sum())

    recent_df = df.sort_values("dt", ascending=False).head(limit).drop(columns=["dt"])
    return {
        "log_exists": True,
        "total_events": int(len(df)),
        "long_usd_total": round(long_tot, 2),
        "short_usd_total": round(short_tot, 2),
        "long_usd_24h": round(long_24, 2),
        "short_usd_24h": round(short_24, 2),
        "recent": recent_df.replace({np.nan: None}).to_dict(orient="records"),
    }


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/api/overview")
def api_overview(include_okx: bool = True):
    return _get_cached(f"overview_{include_okx}", 60, lambda: _build_overview(include_okx))


@app.get("/api/regime")
def api_regime(include_okx: bool = True, stable_range: str = "30D"):
    return _get_cached(f"regime_{include_okx}_{stable_range}", 45, lambda: _build_regime(include_okx, stable_range))


@app.get("/api/gex")
def api_gex(expiry: str = "ALL"):
    return _get_cached(f"gex_{expiry}", 180, lambda: _build_gex(expiry))


@app.get("/api/volbasis")
def api_volbasis():
    return _get_cached("volbasis", 180, _build_vol_basis)


@app.get("/api/usflow")
def api_usflow():
    return _get_cached("usflow", 120, _build_us_flow)


@app.get("/api/depth")
def api_depth():
    return _get_cached("depth", 20, _build_depth)


@app.get("/api/liquidations")
def api_liquidations(limit: int = 50):
    return _build_liquidations(limit=max(1, min(limit, 200)))
