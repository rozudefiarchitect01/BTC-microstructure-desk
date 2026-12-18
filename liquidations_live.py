"""
liquidations_live.py
Captures REAL executed forced liquidation prints from Binance Futures public WebSocket.
No black-box heatmap estimation. Logs confirmed events to data/liquidations_live.csv.

Requirement:
    python -m pip install websocket-client

Run standalone:
    python liquidations_live.py
"""

import csv
import json
import os
import time
from datetime import datetime, timezone

try:
    import websocket
except ImportError as exc:
    raise SystemExit("Install websocket-client first: python -m pip install websocket-client") from exc

CSV_PATH = os.path.join("data", "liquidations_live.csv")
WS_URL = "wss://fstream.binance.com/ws/btcusdt@forceOrder"
FIELDNAMES = [
    "timestamp_utc",
    "exchange",
    "symbol",
    "liquidated_position",  # LONG or SHORT
    "order_side",           # SELL closes LONG, BUY closes SHORT
    "price",
    "qty_btc",
    "notional_usd",
]


def _ensure_csv() -> None:
    os.makedirs("data", exist_ok=True)
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()


def _log_event(row: dict) -> None:
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writerow(row)


def on_message(_ws, message: str) -> None:
    try:
        payload = json.loads(message)
        o = payload.get("o", {})
        if not isinstance(o, dict) or not o.get("s"):
            return

        side = o.get("S", "")  # SELL = long got liquidated, BUY = short got liquidated
        liq_pos = "LONG" if side == "SELL" else ("SHORT" if side == "BUY" else "UNKNOWN")
        price = float(o.get("ap") or o.get("p") or 0.0)
        qty = float(o.get("z") or o.get("q") or 0.0)
        event_ms = int(o.get("T") or payload.get("E") or time.time() * 1000)
        ts = datetime.fromtimestamp(event_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

        row = {
            "timestamp_utc": ts,
            "exchange": "Binance",
            "symbol": o.get("s"),
            "liquidated_position": liq_pos,
            "order_side": side,
            "price": round(price, 2),
            "qty_btc": round(qty, 6),
            "notional_usd": round(price * qty, 2),
        }
        _log_event(row)
        print(f"[{ts} UTC] {liq_pos:5s} LIQ | {row['symbol']} | ${row['notional_usd']:,.0f} @ ${row['price']:,.2f}")
    except Exception as exc:
        print(f"[PARSE ERROR] {exc}")


def on_error(_ws, error) -> None:
    print(f"[WS ERROR] {error}")


def on_close(_ws, code, msg) -> None:
    print(f"[WS CLOSED] code={code} msg={msg}. Reconnecting in 5s...")


def run_forever() -> None:
    _ensure_csv()
    print(f"Listening for live BTC forced liquidations -> {CSV_PATH}")
    print("Press Ctrl+C to stop.")
    while True:
        try:
            ws = websocket.WebSocketApp(
                WS_URL,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
            )
            ws.run_forever(ping_interval=20, ping_timeout=10)
        except KeyboardInterrupt:
            print("Stopped by user.")
            break
        except Exception as exc:
            print(f"[RECONNECTING] {exc}")
        time.sleep(5)


if __name__ == "__main__":
    run_forever()
