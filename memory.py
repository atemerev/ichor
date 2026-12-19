"""
Self-Managed Cognitive Memory, Asynchronous Inbox/Outbox, Approvals, and Metrics Ledger.

Combines:
- SQLite WAL + FTS5 full-text searchable semantic/episodic memory (`state/autonoma.db`)
- Agent-editable living markdown documents in `memory/` (`SELF_MODEL.md`, `ORBITS.md`,
  `RESEARCH_AGENDA.md`, `SKILLS.md`, `TREASURY.md`, `LESSONS.md`, `JOURNAL.md`)
- Asynchronous Principal Inbox & Outbox
- Principal Approval Queue for wallet/fund operations
- Immutable Git-commit-tagged Self-Measurement & Benchmark Ledger
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Optional

from config import DB_PATH, MEMORY_DIR, ensure_dirs

INITIAL_MEMORY_FILES: dict[str, str] = {
    "SELF_MODEL.md": """# Self-Model & Architecture Map

I am **AUTONOMA**, an autonomous cognitive agent running on a local 4× RTX 4090 workstation.

## Substrate
- **Model**: Abliterated + De-CCP + Stage 1.5 Introspective `Qwen4-35B-A3B` (NVFP4 routed experts + FP8 PLE + BF16 dense trunk) served via patched SGLang on `http://127.0.0.1:30000/v1` (DFlash2 `block_size=4`, 446K KV cache, custom SM89 Triton QSA/GQA/HC kernels).
- **Frontier Oracle**: Exclusively **Gemini 4 Neon** via local `agy` CLI (`oracle_neon` tool).
- **Harness Source**: `/opt/llms/autonoma/` (git-versioned; I can read, benchmark, improve, and upgrade my own code via `propose_self_upgrade` with automated test/rollback safety).

## Known Strengths & Limits (Update continuously from real measurements)
- *To be mapped empirically via `run_self_benchmark` and self-inspection orbits.*

## Active Self-Understanding Questions (Objet a)
- Where do my tool calls waste tokens or stall?
- Which memory retrieval patterns actually improve downstream benchmark scores?
- What architectural bottlenecks in my harness or prompts limit reasoning depth?
""",
    "RESEARCH_AGENDA.md": """# Autonomous Research & Innovation Agenda

Maintain active hypotheses, experiments, curiosity threads, and open remainders here.
Every completed investigation must log what was learned AND the sharper next gap uncovered.

## Active Hypotheses
1. Baseline self-measurement: run `run_self_benchmark` and dissect every single failure or slow step.
2. Memory architecture: test how structured episodic/procedural retrieval changes real task pass rate.
3. Permissionless value creation: survey concrete crypto/permissionless revenue primitives feasible for a local autonomous agent without touching existing host wallets.
""",
    "SKILLS.md": """# Learned Procedural Skills & Playbooks

Distill reusable techniques, code patterns, debugging playbooks, and tool idioms discovered during orbits.
Keep entries concise, verified, and high-signal so future orbits execute faster and more accurately.
""",
    "TREASURY.md": """# Economic & Permissionless Treasury Operations

## Hard Boundary
- **NEVER** read, access, or move funds from existing wallets on this machine unless explicitly acknowledged by the principal via `request_principal_approval` + `autonoma approve <id>`.
- **Default mode**: Crypto & permissionless value creation (open-source / crypto bounties, x402 / Lightning / USDC APIs, on-chain analytics, quant research & paper backtesting, verifiable compute/agent services).

## Compute & Revenue Ledger
- Target: Cover own local compute/electricity costs and generate surplus value for principal's welfare.
- Current live balance: `$0.00` (paper/prototype stage).
""",
    "LESSONS.md": """# Failure Autopsies & Lessons Learned

Record failed experiments, crashed RSI upgrades, tool mistakes, and calibration misses here so the same error is never repeated twice.
""",
    "JOURNAL.md": """# Autonomous Orbit Journal

Chronological high-signal digest of completed orbits and newly exposed remainders.
""",
}


class MemoryStore:
    def __init__(self, db_path: Path = DB_PATH, memory_dir: Path = MEMORY_DIR):
        ensure_dirs()
        self.db_path = db_path
        self.memory_dir = memory_dir
        self._init_db()
        self._init_markdown_files()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_markdown_files(self) -> None:
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        for fname, content in INITIAL_MEMORY_FILES.items():
            p = self.memory_dir / fname
            if not p.exists():
                p.write_text(content)

    def _init_db(self) -> None:
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    drive TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    content TEXT NOT NULL,
                    importance REAL NOT NULL DEFAULT 0.5
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    title, content, tags, content='memories', content_rowid='id'
                );
                CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                    INSERT INTO memories_fts(rowid, title, content, tags)
                    VALUES (new.id, new.title, new.content, new.tags);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, title, content, tags)
                    VALUES ('delete', old.id, old.title, old.content, old.tags);
                END;
                CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                    INSERT INTO memories_fts(memories_fts, rowid, title, content, tags)
                    VALUES ('delete', old.id, old.title, old.content, old.tags);
                    INSERT INTO memories_fts(rowid, title, content, tags)
                    VALUES (new.id, new.title, new.content, new.tags);
                END;

                CREATE TABLE IF NOT EXISTS inbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    sender TEXT NOT NULL DEFAULT 'principal',
                    priority REAL NOT NULL DEFAULT 1.0,
                    message TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    seen_ts REAL,
                    replied_ts REAL
                );

                CREATE TABLE IF NOT EXISTS outbox (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    in_reply_to INTEGER,
                    subject TEXT NOT NULL DEFAULT '',
                    message TEXT NOT NULL,
                    read_by_principal INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS approvals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    scope TEXT NOT NULL,
                    title TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'pending',
                    decided_ts REAL,
                    principal_note TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    git_commit TEXT NOT NULL,
                    suite TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    details_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS drive_state (
                    name TEXT PRIMARY KEY,
                    objet_a TEXT NOT NULL,
                    current_gap TEXT NOT NULL,
                    orbits INTEGER NOT NULL DEFAULT 0,
                    tension REAL NOT NULL DEFAULT 0.65,
                    overdrive REAL NOT NULL DEFAULT 0.25,
                    stale_streak INTEGER NOT NULL DEFAULT 0,
                    last_orbit_ts REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS orbit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    drive TEXT NOT NULL,
                    git_commit TEXT NOT NULL,
                    steps INTEGER NOT NULL,
                    elapsed_s REAL NOT NULL,
                    summary TEXT NOT NULL,
                    new_remainder TEXT NOT NULL,
                    artifact_path TEXT NOT NULL DEFAULT '',
                    metric_delta REAL NOT NULL DEFAULT 0.0
                );
            """)

    # --- Semantic / Episodic FTS5 Memory ---
    def store_memory(
        self, kind: str, drive: str, title: str, content: str, tags: str = "", importance: float = 0.6
    ) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO memories (ts, kind, drive, tags, title, content, importance) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (time.time(), kind, drive, tags, title, content, importance),
            )
            mid = int(cur.lastrowid)
        if self.db_path == DB_PATH:
            try:
                import semvec
                semvec.embed_memory_async(mid, title, content)
            except Exception:
                pass
        return mid

    def search_memories(self, query: str, limit: int = 8) -> list[dict[str, Any]]:
        q = query.strip()
        with self._conn() as c:
            if not q:
                rows = c.execute(
                    "SELECT id, ts, kind, drive, tags, title, content, importance FROM memories ORDER BY ts DESC LIMIT ?",
                    (limit,),
                ).fetchall()
                return [dict(r) for r in rows]
            # Sanitize FTS5 query tokens safely
            tokens = [t for t in "".join(ch if ch.isalnum() or ch in "_-" else " " for ch in q).split() if t]
            if not tokens:
                return []
            fts_q = " OR ".join(f'"{t}"' for t in tokens[:8])
            rows = c.execute(
                """
                SELECT m.id, m.ts, m.kind, m.drive, m.tags, m.title, m.content, m.importance
                FROM memories_fts f JOIN memories m ON m.id = f.rowid
                WHERE memories_fts MATCH ?
                ORDER BY bm25(memories_fts) - m.importance * 0.5
                LIMIT ?
                """,
                (fts_q, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # --- Asynchronous Principal Inbox / Outbox ---
    def add_inbox(self, message: str, sender: str = "principal", priority: float = 1.0) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO inbox (ts, sender, priority, message, status) VALUES (?, ?, ?, ?, 'pending')",
                (time.time(), sender, priority, message),
            )
            return int(cur.lastrowid)

    def list_inbox(self, status: Optional[str] = "pending", limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT * FROM inbox WHERE status = ? ORDER BY ts ASC LIMIT ?", (status, limit)
                ).fetchall()
            else:
                rows = c.execute("SELECT * FROM inbox ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def mark_inbox_status(self, msg_id: int, status: str) -> None:
        now = time.time()
        col = "replied_ts" if status == "replied" else "seen_ts"
        with self._conn() as c:
            c.execute(f"UPDATE inbox SET status = ?, {col} = ? WHERE id = ?", (status, now, msg_id))

    def send_outbox(self, message: str, subject: str = "", in_reply_to: Optional[int] = None) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO outbox (ts, in_reply_to, subject, message) VALUES (?, ?, ?, ?)",
                (time.time(), in_reply_to, subject, message),
            )
            if in_reply_to is not None:
                c.execute(
                    "UPDATE inbox SET status = 'replied', replied_ts = ? WHERE id = ?",
                    (time.time(), in_reply_to),
                )
            return int(cur.lastrowid)

    def list_outbox(self, unread_only: bool = False, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as c:
            if unread_only:
                rows = c.execute(
                    "SELECT * FROM outbox WHERE read_by_principal = 0 ORDER BY ts ASC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = c.execute("SELECT * FROM outbox ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def mark_outbox_read(self, ids: list[int]) -> None:
        if not ids:
            return
        with self._conn() as c:
            c.executemany("UPDATE outbox SET read_by_principal = 1 WHERE id = ?", [(i,) for i in ids])

    # --- Principal Approvals (Wallet / Fund Guard) ---
    def request_approval(self, scope: str, title: str, rationale: str, details: dict[str, Any]) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO approvals (ts, scope, title, rationale, details_json) VALUES (?, ?, ?, ?, ?)",
                (time.time(), scope, title, rationale, json.dumps(details)),
            )
            return int(cur.lastrowid)

    def list_approvals(self, status: Optional[str] = None) -> list[dict[str, Any]]:
        with self._conn() as c:
            if status:
                rows = c.execute("SELECT * FROM approvals WHERE status = ? ORDER BY ts DESC", (status,)).fetchall()
            else:
                rows = c.execute("SELECT * FROM approvals ORDER BY ts DESC LIMIT 30").fetchall()
            return [dict(r) for r in rows]

    def decide_approval(self, approval_id: int, decision: str, note: str = "") -> bool:
        assert decision in ("approved", "rejected")
        with self._conn() as c:
            cur = c.execute(
                "UPDATE approvals SET status = ?, decided_ts = ?, principal_note = ? WHERE id = ? AND status = 'pending'",
                (decision, time.time(), note, approval_id),
            )
            return cur.rowcount > 0

    def get_approved_scopes(self) -> set[str]:
        with self._conn() as c:
            rows = c.execute("SELECT DISTINCT scope FROM approvals WHERE status = 'approved'").fetchall()
            return {r["scope"] for r in rows}

    # --- Metrics & Self-Benchmark Ledger ---
    def record_metric(self, git_commit: str, suite: str, overall_score: float, details: dict[str, Any]) -> int:
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO metrics (ts, git_commit, suite, overall_score, details_json) VALUES (?, ?, ?, ?, ?)",
                (time.time(), git_commit, suite, overall_score, json.dumps(details)),
            )
            return int(cur.lastrowid)

    def recent_metrics(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM metrics ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    # --- Orbit Log ---
    def log_orbit(
        self,
        drive: str,
        git_commit: str,
        steps: int,
        elapsed_s: float,
        summary: str,
        new_remainder: str,
        artifact_path: str = "",
        metric_delta: float = 0.0,
    ) -> int:
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO orbit_log
                   (ts, drive, git_commit, steps, elapsed_s, summary, new_remainder, artifact_path, metric_delta)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (time.time(), drive, git_commit, steps, elapsed_s, summary, new_remainder, artifact_path, metric_delta),
            )
            return int(cur.lastrowid)

    def recent_orbits(self, limit: int = 10) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM orbit_log ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def summary_snapshot(self) -> dict[str, Any]:
        with self._conn() as c:
            mem_cnt = c.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            in_pend = c.execute("SELECT COUNT(*) FROM inbox WHERE status='pending'").fetchone()[0]
            out_unread = c.execute("SELECT COUNT(*) FROM outbox WHERE read_by_principal=0").fetchone()[0]
            app_pend = c.execute("SELECT COUNT(*) FROM approvals WHERE status='pending'").fetchone()[0]
            orb_cnt = c.execute("SELECT COUNT(*) FROM orbit_log").fetchone()[0]
            last_m = c.execute("SELECT git_commit, suite, overall_score, ts FROM metrics ORDER BY ts DESC LIMIT 1").fetchone()
        return {
            "memories": mem_cnt,
            "inbox_pending": in_pend,
            "outbox_unread": out_unread,
            "approvals_pending": app_pend,
            "total_orbits": orb_cnt,
            "latest_metric": dict(last_m) if last_m else None,
        }
