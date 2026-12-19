#!/usr/bin/env python3
"""Lumen starter sensory organ — prints compact live market/commons delta (<600 chars)."""
import sqlite3, sys
from pathlib import Path
sys.path.insert(0, "/opt/llms/autonoma")
from reality_oracle import RealityOracle

ro = RealityOracle()
open_rows = ro.list_trades(status="open", limit=100)
open_minds = len({r["mind"] for r in open_rows})
coms = ro.list_commons(limit=100)
ext_tot = sum(int(r.get("external_uses", 0)) for r in coms)
titles = ""
db = Path("/opt/llms/autonoma/state/autonoma.db")
if db.exists():
    with sqlite3.connect(db, timeout=3.0) as c:
        rec = c.execute("SELECT title FROM qd_archive ORDER BY id DESC LIMIT 2").fetchall()
    titles = " ; ".join(r[0][:70] for r in rec)
print(f"open_trades={len(open_rows)} ({open_minds} minds) | commons={len(coms)} (ext={ext_tot}) | latest_qd: {titles}")
