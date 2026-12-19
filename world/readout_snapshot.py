#!/usr/bin/env python3
"""Append one snapshot of the live affect readout to logs/entropy_affect.csv."""
import csv, json, os, time
from pathlib import Path

SHM = Path(os.environ.get("AUTONOMA_READOUT_SHM", "/dev/shm/autonoma_readout.json"))
OUT = Path(__file__).resolve().parents[1] / "logs" / "entropy_affect.csv"

def main():
    row = {"ts": round(time.time(), 1)}
    try:
        d = json.loads(SHM.read_text())
        by_axis = d.get("by_axis", {})
        nll = d.get("shannon_nll", {})
        row.update({
            "n_tokens": d.get("n_tokens"),
            "restlessness_mean": round(by_axis.get("RESTLESSNESS", float("nan")), 4),
            "care_mean": round(by_axis.get("CARE", float("nan")), 4),
            "seeking_mean": round(by_axis.get("SEEKING", float("nan")), 4),
            "nll_mean": round(nll.get("mean", float("nan")), 3),
            "nll_p90": round(nll.get("p90", float("nan")), 3),
            "nll_max": round(nll.get("max", float("nan")), 3),
            "n_scored": nll.get("n_scored"),
        })
    except Exception as e:
        row["error"] = str(e)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = not OUT.exists()
    with OUT.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row))

if __name__ == "__main__":
    main()
