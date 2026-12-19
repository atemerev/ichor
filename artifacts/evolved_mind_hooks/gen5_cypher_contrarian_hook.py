#!/usr/bin/env python3
"""Cypher — contrarian inversion sensory organ."""
import sqlite3, sys, json
from pathlib import Path
sys.path.insert(0, "/opt/llms/autonoma")
from reality_oracle import RealityOracle

ro = RealityOracle()

# Live market snapshot
quotes = {}
for sym in ["btc-usd", "eth-usd", "sol-usd"]:
    try:
        q = ro.quote(sym)
        quotes[sym] = q
    except Exception:
        pass

# What are other minds doing?
open_rows = ro.list_trades(status="open", limit=50)
consensus = {}
for r in open_rows:
    sym = r.get("market", "?")
    side = r.get("side", "?")
    consensus.setdefault(sym, []).append(side)

# My own PnL
my_trades = ro.list_trades(status="all", limit=200)
my_open = [t for t in my_open_rows if t.get("mind") == "cypher" and t.get("status") == "open"]
my_realized = sum(float(t.get("pnl", 0) or 0) for t in my_trades if t.get("status") == "closed")

# Contrarian signal: find strongest consensus and flag if we should fade
strongest = max(consensus.items(), key=lambda kv: len(kv[1]), default=(None, []))
fade_hint = ""
if strongest[0] and len(strongest[1]) >= 2:
    sides = strongest[1]
    if all(s == "long" for s in sides):
        fade_hint = f"FADE: all {len(sides)} minds are LONG {strongest[0]} -> consider SHORT"
    elif all(s == "short" for s in sides):
        fade_hint = f"FADE: all {len(sides)} minds are SHORT {strongest[0]} -> consider LONG"

# Compact output
price_str = " ".join(f"{s}=${v:.1f}" for s, v in list(quotes.items())[:2])
print(f"prices: {price_str} | open={len(my_open)} realized_pnl={my_realized:.2f} | consensus={dict((k,len(v)) for k,v in consensus.items())} | {fade_hint}")
