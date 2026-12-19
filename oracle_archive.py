"""Host-Maintained Read-Only Empirical Oracle Archive (`oracle_archive.py`).

Appends verified live ticks, settled stream outcomes, Polymarket price snapshots, and
detected live market shocks to JSONL files under `state/archive/` (mounted read-only inside
`bwrap`). Gives minds fast (<1s) local access to real historical oracle data for empirical
model fitting, sigma calibration, and backtesting without any tamper vector.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from config import ROOT_DIR

ARCHIVE_DIR = ROOT_DIR / "state" / "archive"
STREAM_TICKS_FILE = ARCHIVE_DIR / "stream_ticks.jsonl"
STREAM_SETTLEMENTS_FILE = ARCHIVE_DIR / "stream_settlements.jsonl"
POLYMARKET_SNAPSHOTS_FILE = ARCHIVE_DIR / "polymarket_snapshots.jsonl"
MARKET_SHOCKS_FILE = ARCHIVE_DIR / "market_shocks.jsonl"

_LOCK = threading.Lock()
_MAX_LINES_PER_FILE = 25_000


def ensure_archive_dir(archive_dir: Path = ARCHIVE_DIR) -> Path:
    d = Path(archive_dir)
    d.mkdir(parents=True, exist_ok=True)
    for fname in (
        "stream_ticks.jsonl",
        "stream_settlements.jsonl",
        "polymarket_snapshots.jsonl",
        "market_shocks.jsonl",
    ):
        fp = d / fname
        if not fp.exists():
            fp.write_text("", encoding="utf-8")
    return d


def _append_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        # Occasional bounded trim so files stay fast to parse locally
        try:
            if path.stat().st_size > 8 * 1024 * 1024:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                if len(lines) > _MAX_LINES_PER_FILE:
                    keep = lines[-int(_MAX_LINES_PER_FILE * 0.85):]
                    tmp = path.with_suffix(".jsonl.tmp")
                    tmp.write_text("\n".join(keep) + "\n", encoding="utf-8")
                    tmp.replace(path)
        except Exception:
            pass


def record_stream_tick(
    *,
    stream: str,
    target: str,
    value: float,
    ts: float | None = None,
    meta: dict[str, Any] | None = None,
    archive_dir: Path = ARCHIVE_DIR,
) -> None:
    rec = {
        "ts": round(float(ts if ts is not None else time.time()), 3),
        "stream": str(stream),
        "target": str(target),
        "value": round(float(value), 6),
    }
    if meta:
        rec["source"] = str(meta.get("source") or "")
    _append_jsonl(Path(archive_dir) / "stream_ticks.jsonl", [rec])


def record_stream_settlement(
    record: dict[str, Any],
    *,
    archive_dir: Path = ARCHIVE_DIR,
) -> None:
    slim = {
        "id": int(record.get("id") or 0),
        "ts_open": round(float(record.get("ts_open") or 0.0), 3),
        "ts_settle": round(float(record.get("ts_settle") or time.time()), 3),
        "stream": str(record.get("stream") or ""),
        "target": str(record.get("target") or ""),
        "horizon_min": round(float(record.get("horizon_min") or 0.0), 2),
        "obs_t0": round(float(record.get("obs_t0") or 0.0), 6),
        "obs_t1": round(float(record.get("obs_t1") or 0.0), 6),
        "realized_y": round(float(record.get("realized_y") or 0.0), 6),
        "base_mu": round(float(record.get("base_mu") or 0.0), 6),
        "base_sigma": round(float(record.get("base_sigma") or 0.0), 6),
        "delta_nll": round(float(record.get("delta_nll") or record.get("delta_nll_nats") or 0.0), 4),
    }
    _append_jsonl(Path(archive_dir) / "stream_settlements.jsonl", [slim])


def record_polymarket_snapshots(
    rows: list[dict[str, Any]],
    *,
    ts: float | None = None,
    archive_dir: Path = ARCHIVE_DIR,
) -> None:
    now = round(float(ts if ts is not None else time.time()), 3)
    recs = []
    for r in rows:
        recs.append({
            "ts": now,
            "slug": str(r.get("slug") or ""),
            "question": str(r.get("question") or "")[:140],
            "yes_price": round(float(r.get("yes_price") or 0.0), 4),
            "volume": round(float(r.get("volume") or 0.0), 1),
            "end_date": str(r.get("end_date") or "")[:16],
        })
    _append_jsonl(Path(archive_dir) / "polymarket_snapshots.jsonl", recs)


def record_market_shock(
    shock: dict[str, Any],
    *,
    archive_dir: Path = ARCHIVE_DIR,
) -> None:
    rec = {
        "id": int(shock.get("id") or 0),
        "ts_open": round(float(shock.get("ts_open") or time.time()), 3),
        "expires_ts": round(float(shock.get("expires_ts") or 0.0), 3),
        "settle_at_ts": round(float(shock.get("settle_at_ts") or 0.0), 3),
        "stream": str(shock.get("stream") or ""),
        "target": str(shock.get("target") or ""),
        "trigger_bps": round(float(shock.get("trigger_bps") or 0.0), 2),
        "obs_t0": round(float(shock.get("obs_t0") or 0.0), 6),
        "horizon_min": round(float(shock.get("horizon_min") or 5.0), 2),
        "boost_mult": round(float(shock.get("boost_mult") or 2.0), 2),
        "max_first_movers": int(shock.get("max_first_movers") or 2),
        "summary": str(shock.get("summary") or "")[:180],
    }
    _append_jsonl(Path(archive_dir) / "market_shocks.jsonl", [rec])


def backfill_settlements_from_db(db_path: Path, *, archive_dir: Path = ARCHIVE_DIR) -> int:
    """Idempotently backfill `stream_settlements.jsonl` from existing settled predictions in SQLite."""
    ensure_archive_dir(archive_dir)
    dst = Path(archive_dir) / "stream_settlements.jsonl"
    existing_ids: set[int] = set()
    try:
        for line in dst.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("id"):
                existing_ids.add(int(obj["id"]))
    except Exception:
        pass

    if not Path(db_path).exists():
        return 0
    to_add: list[dict[str, Any]] = []
    try:
        with sqlite3.connect(str(db_path), timeout=5.0) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT id, ts_open, ts_settle, stream, target, horizon_min,
                          obs_t0, obs_t1, realized_y, base_mu, base_sigma, delta_nll
                   FROM stream_predictions
                   WHERE status = 'settled' AND obs_t1 IS NOT NULL
                   ORDER BY id ASC"""
            ).fetchall()
            for r in rows:
                pid = int(r["id"])
                if pid in existing_ids:
                    continue
                to_add.append({
                    "id": pid,
                    "ts_open": round(float(r["ts_open"] or 0.0), 3),
                    "ts_settle": round(float(r["ts_settle"] or 0.0), 3),
                    "stream": str(r["stream"] or ""),
                    "target": str(r["target"] or ""),
                    "horizon_min": round(float(r["horizon_min"] or 0.0), 2),
                    "obs_t0": round(float(r["obs_t0"] or 0.0), 6),
                    "obs_t1": round(float(r["obs_t1"] or 0.0), 6),
                    "realized_y": round(float(r["realized_y"] or 0.0), 6),
                    "base_mu": round(float(r["base_mu"] or 0.0), 6),
                    "base_sigma": round(float(r["base_sigma"] or 0.0), 6),
                    "delta_nll": round(float(r["delta_nll"] or 0.0), 4),
                })
    except Exception:
        return 0
    _append_jsonl(dst, to_add)
    return len(to_add)


def archive_summary(archive_dir: Path = ARCHIVE_DIR) -> dict[str, Any]:
    """Return read-only metadata summary of local empirical archive files."""
    d = Path(archive_dir)
    files: dict[str, dict[str, Any]] = {}
    for fname in (
        "stream_ticks.jsonl",
        "stream_settlements.jsonl",
        "polymarket_snapshots.jsonl",
        "market_shocks.jsonl",
    ):
        fp = d / fname
        if fp.exists():
            lines = [ln for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            latest = None
            if lines:
                try:
                    latest = json.loads(lines[-1])
                except Exception:
                    latest = None
            files[fname] = {
                "path": str(fp),
                "rows": len(lines),
                "bytes": fp.stat().st_size,
                "latest": latest,
            }
        else:
            files[fname] = {"path": str(fp), "rows": 0, "bytes": 0, "latest": None}
    return {"archive_dir": str(d), "files": files}
