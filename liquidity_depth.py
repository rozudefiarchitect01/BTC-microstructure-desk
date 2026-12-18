"""
liquidity_depth.py
Verified L2 Order Book Depth & Bid-Ask Imbalance (±0.5%, ±1.0%, ±2.0%).
Zero heatmap guesswork: pulls resting liquidity directly from public REST APIs.

Run standalone:
    python liquidity_depth.py
"""

from datetime import datetime, timezone
from typing import Dict, List, Tuple
import json
import requests

BANDS = (0.005, 0.01, 0.02)  # 0.5%, 1.0%, 2.0%
TIMEOUT = 10
SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "BTC-Microstructure-Desk/2.3"})


def _compute_bands(
    bids: List[Tuple[float, float]],
    asks: List[Tuple[float, float]],
    bands: Tuple[float, ...] = BANDS,
) -> Dict:
    if not bids or not asks:
        raise ValueError("Empty order book side(s)")

    best_bid = max(p for p, _ in bids)
    best_ask = min(p for p, _ in asks)
    min_bid = min(p for p, _ in bids)
    max_ask = max(p for p, _ in asks)
    if best_bid <= 0 or best_ask <= 0 or best_ask < best_bid:
        raise ValueError(f"Invalid top of book: bid={best_bid}, ask={best_ask}")

    mid = (best_bid + best_ask) / 2.0
    spread_bps = ((best_ask - best_bid) / mid) * 10000.0
    bid_reach_pct = ((mid - min_bid) / mid) * 100.0
    ask_reach_pct = ((max_ask - mid) / mid) * 100.0

    levels = {}
    for b in bands:
        low_p = mid * (1.0 - b)
        high_p = mid * (1.0 + b)
        bid_usd = sum(p * q for p, q in bids if low_p <= p <= best_bid)
        ask_usd = sum(p * q for p, q in asks if best_ask <= p <= high_p)
        total = bid_usd + ask_usd
        imbalance = ((bid_usd - ask_usd) / total) * 100.0 if total > 0 else 0.0
        truncated = (min_bid > low_p) or (max_ask < high_p)
        levels[f"{b*100:.1f}%"] = {
            "bid_usd": round(bid_usd, 2),
            "ask_usd": round(ask_usd, 2),
            "imbalance_pct": round(imbalance, 2),
            "truncated": bool(truncated),
        }

    return {
        "best_bid": round(best_bid, 2),
        "best_ask": round(best_ask, 2),
        "mid_price": round(mid, 2),
        "spread_bps": round(spread_bps, 3),
        "book_reach_pct": {
            "bid": round(bid_reach_pct, 2),
            "ask": round(ask_reach_pct, 2),
        },
        "bands": levels,
    }


def fetch_binance_spot_depth(symbol: str = "BTCUSDT", limit: int = 5000) -> Dict:
    url = "https://api.binance.com/api/v3/depth"
    r = SESSION.get(url, params={"symbol": symbol, "limit": limit}, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict) or "bids" not in data or "asks" not in data:
        raise RuntimeError(f"Unexpected Binance depth payload: {str(data)[:120]}")
    bids = [(float(p), float(q)) for p, q in data["bids"]]
    asks = [(float(p), float(q)) for p, q in data["asks"]]
    out = _compute_bands(bids, asks)
    out["venue"] = "Binance Spot"
    return out


def fetch_bybit_perp_depth(symbol: str = "BTCUSDT", limit: int = 500) -> Dict:
    url = "https://api.bybit.com/v5/market/orderbook"
    r = SESSION.get(
        url,
        params={"category": "linear", "symbol": symbol, "limit": limit},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict) or data.get("retCode") != 0:
        raise RuntimeError(f"Bybit error: {str(data)[:120]}")
    res = data.get("result", {})
    bids = [(float(p), float(q)) for p, q in res.get("b", [])]
    asks = [(float(p), float(q)) for p, q in res.get("a", [])]
    out = _compute_bands(bids, asks)
    out["venue"] = "Bybit Perp"
    return out


def fetch_coinbase_spot_depth(product_id: str = "BTC-USD") -> Dict:
    url = f"https://api.exchange.coinbase.com/products/{product_id}/book"
    r = SESSION.get(url, params={"level": 2}, timeout=TIMEOUT)
    r.raise_for_status()
    data = r.json()
    if not isinstance(data, dict) or "bids" not in data or "asks" not in data:
        raise RuntimeError(f"Unexpected Coinbase depth payload: {str(data)[:120]}")
    bids = [(float(p), float(q)) for p, q, *_ in data["bids"]]
    asks = [(float(p), float(q)) for p, q, *_ in data["asks"]]
    out = _compute_bands(bids, asks)
    out["venue"] = "Coinbase Spot"
    return out


def get_liquidity_snapshot() -> Dict:
    """
    Fault-isolated snapshot: if one venue fails (e.g. Binance -1003),
    others still succeed and the error is explicitly reported.
    """
    fetchers = [
        ("binance_spot", fetch_binance_spot_depth),
        ("bybit_perp", fetch_bybit_perp_depth),
        ("coinbase_spot", fetch_coinbase_spot_depth),
    ]
    venues = {}
    errors = {}
    for key, fn in fetchers:
        try:
            venues[key] = fn()
        except Exception as exc:
            errors[key] = str(exc)[:200]

    def _agg(band_key: str) -> Dict:
        bid = sum(v["bands"][band_key]["bid_usd"] for v in venues.values() if band_key in v.get("bands", {}))
        ask = sum(v["bands"][band_key]["ask_usd"] for v in venues.values() if band_key in v.get("bands", {}))
        tot = bid + ask
        imb = ((bid - ask) / tot) * 100.0 if tot > 0 else 0.0
        any_trunc = any(v["bands"][band_key].get("truncated", False) for v in venues.values() if band_key in v.get("bands", {}))
        return {
            "bid_usd": round(bid, 2),
            "ask_usd": round(ask, 2),
            "imbalance_pct": round(imb, 2),
            "any_truncated": any_trunc,
        }

    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "healthy_venues": len(venues),
        "total_venues": len(fetchers),
        "is_partial": len(errors) > 0,
        "aggregate_0_5pct": _agg("0.5%"),
        "aggregate_1pct": _agg("1.0%"),
        "aggregate_2pct": _agg("2.0%"),
        "venues": venues,
        "errors": errors,
    }


if __name__ == "__main__":
    print(json.dumps(get_liquidity_snapshot(), indent=2))
