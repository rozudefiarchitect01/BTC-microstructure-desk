"""
logger.py
Logs hourly UTC snapshots of BTC Microstructure Desk into data/regime_log.csv
for red-team audited backtesting (backtest.py).

Run once:
    python logger.py --once

Run continuously (logs once every hour on the hour):
    python logger.py
"""

import csv
import os
import sys
import time
from datetime import datetime, timezone

import server

CSV_PATH = os.path.join("data", "regime_log.csv")
FIELDNAMES = [
    "timestamp_utc",
    "price",
    "score",
    "verdict",
    "venue_count",
    "is_stale",
    "oi_btc",
    "funding_8h",
    "stable_chg_30d",
    "cb_fx_prem",
    "cb_z_score",
    "spot_cvd_24h",
    "perp_cvd_24h",
    "gamma_flip",
    "flip_dist_pct",
    "net_gex_m",
    "l2_imb_0_5pct",
    "depth_venues",
]


def _already_logged(hour_key: str) -> bool:
    if not os.path.exists(CSV_PATH):
        return False
    with open(CSV_PATH, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("timestamp_utc") == hour_key:
                return True
    return False


def log_snapshot() -> None:
    os.makedirs("data", exist_ok=True)
    hour_key = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:00 UTC")
    if _already_logged(hour_key):
        print(f"[SKIP] {hour_key} already logged.")
        return

    errors = []
    ov = reg = gex = usf = depth = None

    try:
        reg = server._build_regime(include_okx=True, stable_range="30D")
    except Exception as e:
        errors.append(f"regime:{e}")
    try:
        gex = server._build_gex("ALL")
    except Exception as e:
        errors.append(f"gex:{e}")
    try:
        usf = server._build_us_flow()
    except Exception as e:
        errors.append(f"usflow:{e}")
    try:
        depth = server._build_depth()
    except Exception as e:
        errors.append(f"depth:{e}")
    try:
        ov = server._build_overview(include_okx=True)
    except Exception as e:
        errors.append(f"overview:{e}")

    spot_cvd_24h = perp_cvd_24h = None
    if usf and len(usf.get("spot_cvd", [])) > 1:
        idx = max(0, len(usf["spot_cvd"]) - 25)
        spot_cvd_24h = round(usf["spot_cvd"][-1] - usf["spot_cvd"][idx], 2)
        perp_cvd_24h = round(usf["perp_cvd"][-1] - usf["perp_cvd"][idx], 2)

    venue_count = len(reg.get("venues", [])) if reg else 0
    is_stale = bool(errors) or (reg and bool(reg.get("errors"))) or (ov and bool(ov.get("is_partial")))

    row = {
        "timestamp_utc": hour_key,
        "price": reg["avg_price"] if reg else (gex["spot"] if gex else ""),
        "score": ov["total_score"] if ov else "",
        "verdict": ov["verdict"] if ov else "",
        "venue_count": venue_count,
        "is_stale": is_stale,
        "oi_btc": reg["total_oi_btc"] if reg else "",
        "funding_8h": reg["wtd_funding_8h"] if reg else "",
        "stable_chg_30d": reg["stable_meta"]["chg_30d"] if reg else "",
        "cb_fx_prem": usf["latest_fx"] if usf else "",
        "cb_z_score": usf["z_score"] if usf else "",
        "spot_cvd_24h": spot_cvd_24h if spot_cvd_24h is not None else "",
        "perp_cvd_24h": perp_cvd_24h if perp_cvd_24h is not None else "",
        "gamma_flip": gex["gamma_flip"] if gex else "",
        "flip_dist_pct": gex["flip_dist_pct"] if gex else "",
        "net_gex_m": gex["net_gex"] if gex else "",
        "l2_imb_0_5pct": depth["aggregate_0_5pct"]["imbalance_pct"] if depth else "",
        "depth_venues": depth["healthy_venues"] if depth else 0,
    }

    write_header = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"[LOGGED] {hour_key} | price={row['price']} | score={row['score']} | venues={venue_count} | is_stale={is_stale}")
    if errors:
        print(f"  [WARN] {errors}")


if __name__ == "__main__":
    if "--once" in sys.argv:
        log_snapshot()
    else:
        print(f"Hourly logger started -> {CSV_PATH} (Ctrl+C to stop)")
        while True:
            try:
                log_snapshot()
            except KeyboardInterrupt:
                print("Stopped.")
                break
            except Exception as exc:
                print(f"[ERROR] {exc}")
            time.sleep(300)  # checks every 5 min; logs once per new UTC hour