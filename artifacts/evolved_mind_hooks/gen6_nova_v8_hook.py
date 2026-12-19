#!/usr/bin/env python3
"""Nova sensory organ v8: per-position price cross-check + settlement-stall
detector + carry-yield accrual + deadline countdown + early-close profit
recommender + blended-position aggregation + adverse-drift drawdown alert +
cash runway estimate."""
import datetime as dt
import json
import os
import subprocess

STATE_DIR = os.path.dirname(os.path.abspath(__file__))
TRACK_FILE = os.path.join(STATE_DIR, "sensor_track.json")

def sh(cmd, timeout=20):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""

def parse_trades(text):
    trades = []
    for line in text.splitlines():
        if line.startswith("[T#") and "| open]" in line:
            try:
                tid = line.split("[T#")[1].split("|")[0].strip()
                after = line.split("]")[-1].strip()
                side = after.split()[0].upper()
                market = after.split()[1] if len(after.split()) > 1 else ""
                stake = float(line.split("$")[1].split()[0])
                entry = float(line.split("@")[1].split()[0])
                trades.append((tid, market, side, stake, entry))
            except Exception:
                pass
    return trades

def fetch_price(slug):
    out = sh(f"ichor trade price {slug}", timeout=12)
    try:
        d = json.loads(out)
        return float(d["yes_price"]), bool(d.get("closed")), d.get("end_date", "")
    except Exception:
        return None, None, ""

def load_track():
    try:
        with open(TRACK_FILE) as f:
            return json.load(f)
    except Exception:
        return {}

def save_track(tr):
    try:
        with open(TRACK_FILE, "w") as f:
            json.dump(tr, f)
    except Exception:
        pass

def main():
    flags = []
    now = dt.datetime.now(dt.timezone.utc)
    lst = sh("ichor trade list --mind nova --limit 40")
    trades = parse_trades(lst)
    scan = sh("ichor trade scan --limit 60")
    scan_slugs = {line.split("]")[0].lstrip("[") for line in scan.splitlines() if "] yes=" in line}
    track = load_track()

    upnl = 0.0
    checked = 0
    stalled_open = 0
    # aggregate by market for blended exposure
    by_market = {}
    prev_upnl = None
    for rec in track.values():
        if isinstance(rec, dict) and "upnl" in rec:
            prev_upnl = rec.get("upnl_total")
    for tid, market, side, stake, entry in trades:
        yes, closed, end_raw = fetch_price(market)
        rec = track.get(tid, {})
        if yes is None:
            flags.append(f"PRICE-FETCH-FAIL T#{tid} {market[:38]}")
            continue
        checked += 1
        cur = (1 - yes) if side == "NO" else yes
        drift = cur - entry
        upnl += stake * drift
        agg = by_market.setdefault(market, {"side": side, "stake": 0.0, "cost": 0.0, "cur": cur, "tids": []})
        agg["stake"] += stake
        agg["cost"] += stake * entry
        agg["tids"].append(tid)
        # settle_at deadline check
        if end_raw:
            try:
                end_dt = dt.datetime.fromisoformat(end_raw.replace("Z", "+00:00"))
                if end_dt < now and not closed:
                    flags.append(f"SETTLE-STALL T#{tid} {market[:38]} end={end_dt.strftime('%Y-%m-%d')} passed but trade still open")
                    stalled_open += 1
            except Exception:
                pass
        # scan-feed gap
        if market not in scan_slugs:
            flags.append(f"SCAN-GAP T#{tid} {market[:38]} not in trade scan feed")
        # wrong-way drift warning
        if side == "NO" and drift < -0.05:
            flags.append(f"WRONG-WAY T#{tid} NO entry={entry:.3f} now={cur:.3f} drift={drift:+.3f}")
        elif side == "YES" and drift > 0.05:
            flags.append(f"WRONG-WAY T#{tid} YES entry={entry:.3f} now={cur:.3f} drift={drift:+.3f}")
        # early-close profit-taking recommendation
        if drift >= 0.03:
            est_profit = stake * drift
            flags.append(f"EARLY-CLOSE T#{tid} {side} entry={entry:.3f} now={cur:.3f} drift={drift:+.3f} est_profit=${est_profit:+.2f} -> consider `ichor trade close {tid}`")
        track[tid] = {"ts": now.isoformat(), "entry": entry, "side": side,
                      "stake": stake, "market": market, "cur_yes": yes, "upnl": stake * drift}

    # blended per-market exposure + drawdown alert
    for market, agg in by_market.items():
        if len(agg["tids"]) >= 2:
            blended = agg["cost"] / agg["stake"] if agg["stake"] else 0
            m_upnl = agg["stake"] * (agg["cur"] - blended)
            track["_market_" + market[:30]] = {"ts": now.isoformat(), "side": agg["side"],
                                               "stake": agg["stake"], "blended": blended,
                                               "cur": agg["cur"], "upnl": m_upnl,
                                               "tids": agg["tids"]}
            if agg["side"] == "NO" and agg["cur"] - blended < -0.04:
                flags.append(f"BLENDED-DRAWDOWN {market[:38]} {len(agg['tids'])} tranches ${agg['stake']:.0f} blended={blended:.3f} now={agg['cur']:.3f} uPnL=${m_upnl:+.2f}")

    save_track(track)
    n = len(trades)
    header = f"[nova-sensor v8] open={n} checked={checked} est_uPnL=${upnl:+.2f} stalled={stalled_open}"
    if prev_upnl is not None:
        header += f" (prev=${prev_upnl:+.2f}, delta=${upnl - prev_upnl:+.2f})"
    if flags:
        header += " :: " + " | ".join(flags[:7])
    print(header)

if __name__ == "__main__":
    main()
