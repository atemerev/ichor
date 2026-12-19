"""
AUTONOMA Hippocampus — Simple Continuous Inter-Orbit Context, Memory Decay & Autoassociative Recall.

Distilled from Lethe's context-assembly & hippocampus architecture, kept intentionally lightweight
for local SGLang RadixAttention prefix caching:
  1. Continuous Working Stream (`working_episodes` in SQLite):
     - Age 3..10 prior orbits -> text-only condensed turns (immutable prefix -> high KV cache hit).
     - Age 1..2 newest prior orbits -> text + decayed tool trace (tool names, key args, 300-char
       result heads), eliminating cold-start `ls`/`git log`/`cat` amnesia across orbits.
     - Age > 10 -> naturally evicted from live context, still searchable via autoassociative recall.
  2. Autoassociative Recall (`<hippocampus_recall>` in volatile orbit tail):
     - Queries experiential `memories` (hybrid FTS5 + semantic embeddings if available, weighted by
       importance and gentle Ebbinghaus recency decay), older `orbit_log` episodes outside the
       working window, and distinct flashbulb limbic imprints.
     - Strictly budgeted per section so it never crowds out live reasoning.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

from config import DB_PATH, ROOT_DIR

STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "have", "will",
    "what", "when", "where", "which", "about", "after", "before", "between", "through",
    "orbit", "drive", "step", "steps", "concrete", "next", "current", "state", "file",
    "files", "code", "run", "test", "tests", "make", "using", "used", "more", "most",
    "than", "then", "also", "just", "only", "been", "being", "were", "their", "there",
})


def _extract_terms(text: str, max_terms: int = 12) -> list[str]:
    toks = re.findall(r"[a-zA-Z0-9_]{3,}", text.lower())
    seen: list[str] = []
    for t in toks:
        if t in STOP_WORDS or t.isdigit() or t in seen:
            continue
        seen.append(t)
        if len(seen) >= max_terms:
            break
    return seen


def _age_label(ts: float, now: float) -> str:
    dt = max(0.0, now - ts)
    if dt < 90:
        return f"{int(dt)}s ago"
    if dt < 3600:
        return f"{int(dt // 60)}m ago"
    if dt < 86400:
        return f"{dt / 3600:.1f}h ago"
    return f"{dt / 86400:.1f}d ago"


def workspace_pulse(root: Path = ROOT_DIR) -> str:
    """Tiny live workspace snapshot (~350 chars) so orbits never waste steps 1-4 re-orienting."""
    parts: list[str] = []
    try:
        log = subprocess.check_output(
            ["git", "log", "--oneline", "-n", "4"], cwd=str(root), text=True, timeout=3
        ).strip()
        if log:
            parts.append("Recent commits:\n" + log)
    except Exception:
        pass
    try:
        st = subprocess.check_output(
            ["git", "status", "-s"], cwd=str(root), text=True, timeout=3
        ).strip()
        if st:
            lines = st.splitlines()[:10]
            parts.append("Dirty/untracked: " + ", ".join(l.strip() for l in lines))
    except Exception:
        pass
    for sub in ("lab", "treasury", "benchmarks", "training/datasets"):
        d = root / sub
        if d.is_dir():
            names = sorted(p.name for p in d.iterdir() if not p.name.startswith((".", "__")))[:10]
            if names:
                parts.append(f"{sub}/: {', '.join(names)}")
    return "\n".join(parts)[:700]


class Hippocampus:
    """Inter-orbit working stream with tiered memory decay + autoassociative episodic recall."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS working_episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    drive TEXT NOT NULL,
                    git_commit TEXT NOT NULL DEFAULT '',
                    gap_cue TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    new_remainder TEXT NOT NULL DEFAULT '',
                    artifact_path TEXT NOT NULL DEFAULT '',
                    mood TEXT NOT NULL DEFAULT '',
                    steps INTEGER NOT NULL DEFAULT 0,
                    used_oracle INTEGER NOT NULL DEFAULT 0,
                    used_outside INTEGER NOT NULL DEFAULT 0,
                    tool_trace_json TEXT NOT NULL DEFAULT '[]'
                );
            """)
            cols = {r[1] for r in c.execute("PRAGMA table_info(working_episodes)").fetchall()}
            if "used_outside" not in cols:
                c.execute("ALTER TABLE working_episodes ADD COLUMN used_outside INTEGER NOT NULL DEFAULT 0")

    def record_episode(
        self,
        drive: str,
        git_commit: str,
        gap_cue: str,
        summary: str,
        new_remainder: str,
        artifact_path: str,
        mood: str,
        steps: int,
        tool_trace: list[dict[str, str]],
        used_outside: bool = False,
    ) -> int:
        used_oracle = 1 if any(t.get("tool") == "oracle_neon" for t in tool_trace) else 0
        # Store compact decayed-ready trace (keep at most 14 key tool steps, 320 chars per result head)
        compact_trace = [
            {
                "tool": str(t.get("tool", ""))[:40],
                "arg": str(t.get("arg", ""))[:180],
                "res": str(t.get("res", ""))[:320],
            }
            for t in tool_trace[-14:]
        ]
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO working_episodes
                   (ts, drive, git_commit, gap_cue, summary, new_remainder, artifact_path, mood, steps, used_oracle, used_outside, tool_trace_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    time.time(),
                    drive,
                    git_commit,
                    gap_cue[:320],
                    summary[:600],
                    new_remainder[:360],
                    artifact_path[:200],
                    mood[:80],
                    int(steps),
                    used_oracle,
                    1 if used_outside else 0,
                    json.dumps(compact_trace, ensure_ascii=False),
                ),
            )
            return int(cur.lastrowid)

    def orbits_since_outside_world(self, max_lookback: int = 12) -> int:
        with self._conn() as c:
            rows = c.execute(
                "SELECT used_outside FROM working_episodes ORDER BY id DESC LIMIT ?",
                (max_lookback,),
            ).fetchall()
        if not rows:
            return 2  # initial gentle curiosity pull on fresh stream
        cnt = 0
        for r in rows:
            if int(r["used_outside"]) == 1:
                break
            cnt += 1
        return cnt

    def orbits_since_oracle(self, max_lookback: int = 12) -> int:
        with self._conn() as c:
            rows = c.execute(
                "SELECT used_oracle FROM working_episodes ORDER BY id DESC LIMIT ?",
                (max_lookback,),
            ).fetchall()
        if not rows:
            # Check orbit_log count if working_episodes just started
            with self._conn() as c:
                try:
                    n = int(c.execute("SELECT COUNT(*) FROM orbit_log").fetchone()[0])
                except Exception:
                    n = 0
            return min(max_lookback, n)
        cnt = 0
        for r in rows:
            if int(r["used_oracle"]) == 1:
                break
            cnt += 1
        return cnt

    def build_working_history_messages(
        self,
        window_orbits: int = 8,
        tool_decay_orbits: int = 2,
    ) -> tuple[list[dict[str, Any]], set[int]]:
        """
        Render the rolling inter-orbit conversation history with tiered decay:
          - Older episodes in window (age > tool_decay_orbits): immutable text-only turns
            (maximizes SGLang RadixAttention KV prefix cache reuse across orbits!).
          - Newest `tool_decay_orbits` episodes (age 1..2): text + decayed tool trace heads
            so the agent remembers exact files, commands, and test outputs seamlessly.
        """
        with self._conn() as c:
            rows = list(reversed(
                c.execute(
                    "SELECT * FROM working_episodes ORDER BY id DESC LIMIT ?",
                    (window_orbits,),
                ).fetchall()
            ))
        if not rows:
            return [], set()

        msgs: list[dict[str, Any]] = []
        included_ids: set[int] = set()
        total = len(rows)

        for idx, r in enumerate(rows):
            age_orbits = total - idx  # 1 = most recent completed orbit
            included_ids.add(int(r["id"]))
            # Keep older turns text-only and timestamp-free so KV prefix stays byte-identical!
            u_text = f"[Prior Orbit #{r['id']} · drive={r['drive']} · commit={r['git_commit']}] Focus: {r['gap_cue']}"
            a_parts = [f"Outcome ({r['steps']} steps, mood={r['mood']}): {r['summary']}"]
            if r["artifact_path"]:
                a_parts.append(f"Artifact: {r['artifact_path']}")
            a_parts.append(f"Exposed remainder: {r['new_remainder']}")

            # Decayed tool trace retained ONLY for the newest 1..2 prior orbits!
            if age_orbits <= tool_decay_orbits:
                try:
                    trace = json.loads(r["tool_trace_json"] or "[]")
                except Exception:
                    trace = []
                if trace:
                    # Age 1 keeps 260 chars/result; Age 2 decays to 120 chars/result
                    res_cap = 260 if age_orbits == 1 else 120
                    t_lines = ["[Decayed tool trace from this orbit — fades in 1-2 orbits]:"]
                    for item in trace[-8:]:
                        res_clean = re.sub(r"\s+", " ", item.get("res", "")).strip()[:res_cap]
                        arg_clean = re.sub(r"\s+", " ", item.get("arg", "")).strip()[:120]
                        t_lines.append(f"  - {item.get('tool')}({arg_clean}) -> {res_clean}")
                    a_parts.append("\n".join(t_lines))

            msgs.append({"role": "user", "content": u_text})
            msgs.append({"role": "assistant", "content": "\n".join(a_parts)})

        return msgs, included_ids

    def autoassociative_recall(
        self,
        store: Any,
        query_text: str,
        active_drive: str,
        char_budget: int = 3200,
    ) -> str:
        """
        Push relevant experiential memories, archived orbits, and flashbulb imprints into the
        volatile orbit tail via hybrid lexical + semantic search with Ebbinghaus recency decay.
        """
        now = time.time()
        terms = _extract_terms(query_text, max_terms=10)
        fts_query = " OR ".join(terms[:6]) if terms else active_drive

        # 1. Hybrid memory recall (FTS5 + fast IDF lexical + BGE-small vector cosine)
        # Skip `metacognition` rows since the live Gemini strategist brief already has its own section!
        mem_candidates: dict[int, tuple[float, dict[str, Any]]] = {}
        try:
            for rank, row in enumerate(store.search_memories(fts_query, limit=12)):
                if row.get("kind") == "metacognition":
                    continue
                age_h = max(0.0, (now - float(row["ts"])) / 3600.0)
                decay = 0.55 + 0.45 * math.exp(-age_h / 72.0)
                imp = float(row.get("importance", 0.6))
                score = (1.0 / (1.0 + 0.25 * rank)) * (0.55 + 0.45 * imp) * decay
                mem_candidates[int(row["id"])] = (score, row)
        except Exception:
            pass

        # Fast zero-block associative sweep across recent memories (catches paraphrases/partial stems FTS5 misses)
        if terms:
            with self._conn() as c:
                try:
                    all_mems = c.execute(
                        "SELECT id, ts, kind, drive, title, content, tags, importance FROM memories WHERE kind != 'metacognition' ORDER BY id DESC LIMIT 120"
                    ).fetchall()
                except Exception:
                    all_mems = []
            q_set = set(terms)
            for row in all_mems:
                mid = int(row["id"])
                blob = f"{row['title']} {row['tags']} {row['content']}".lower()
                hits = sum(1 for t in q_set if t in blob)
                if hits == 0:
                    continue
                age_h = max(0.0, (now - float(row["ts"])) / 3600.0)
                decay = 0.55 + 0.45 * math.exp(-age_h / 72.0)
                imp = float(row["importance"] or 0.6)
                assoc_score = (hits / math.sqrt(len(q_set) + 1.0)) * (0.55 + 0.45 * imp) * decay
                prev = mem_candidates[mid][0] if mid in mem_candidates else 0.0
                if assoc_score > prev:
                    mem_candidates[mid] = (assoc_score, dict(row))

        # Non-blocking semantic boost ONLY if semvec model is already warm on the same DB
        if self.db_path == DB_PATH:
            try:
                import semvec  # type: ignore

                if getattr(semvec, "_model", None) is not None:
                    for row in semvec.semantic_search(query_text[:500], limit=8):
                        if row.get("kind") == "metacognition":
                            continue
                        mid = int(row["id"])
                        sim = max(0.0, float(row.get("score", 0.0)))
                        if sim < 0.28:
                            continue
                        prev_score = mem_candidates[mid][0] if mid in mem_candidates else 0.0
                        mem_candidates[mid] = (max(prev_score, sim) + 0.30 * min(prev_score, sim), row)
            except Exception:
                pass

        ranked_mems = sorted(mem_candidates.values(), key=lambda x: x[0], reverse=True)[:6]
        mem_lines: list[str] = []
        mem_chars = 0
        for score, r in ranked_mems:
            snippet = re.sub(r"\s+", " ", str(r.get("content", ""))).strip()[:320]
            line = f"- [mem#{r['id']} | {r.get('kind','note')} | {r.get('drive','?')} | rel={score:.2f}] **{r.get('title','')}**: {snippet}"
            if mem_chars + len(line) > int(char_budget * 0.58):
                break
            mem_lines.append(line)
            mem_chars += len(line)

        # 2. Archived older orbits outside recent working window matching distinctive terms
        arch_lines: list[str] = []
        arch_chars = 0
        if terms:
            with self._conn() as c:
                try:
                    # Skip the newest 6 orbits (already in working stream / recent history)
                    old_orbits = c.execute(
                        "SELECT id, ts, drive, summary, new_remainder, artifact_path FROM orbit_log ORDER BY id DESC LIMIT 40 OFFSET 6"
                    ).fetchall()
                except Exception:
                    old_orbits = []
            scored_arch: list[tuple[float, Any]] = []
            for o in old_orbits:
                blob = f"{o['drive']} {o['summary']} {o['new_remainder']} {o['artifact_path']}".lower()
                hits = sum(1 for t in terms if t in blob)
                if hits >= 2 or (hits == 1 and o["drive"] == active_drive):
                    age_h = max(0.0, (now - float(o["ts"])) / 3600.0)
                    scored_arch.append((hits * (0.6 + 0.4 * math.exp(-age_h / 96.0)), o))
            scored_arch.sort(key=lambda x: x[0], reverse=True)
            for _, o in scored_arch[:3]:
                line = (
                    f"- [archived orbit#{o['id']} | {o['drive']} | {_age_label(float(o['ts']), now)}] "
                    f"{str(o['summary'])[:200]} -> remainder: {str(o['new_remainder'])[:130]}"
                )
                if arch_chars + len(line) > int(char_budget * 0.28):
                    break
                arch_lines.append(line)
                arch_chars += len(line)

        # 3. Distinct flashbulb emotional lessons (max 2, deduplicated by trigger)
        fb_lines: list[str] = []
        with self._conn() as c:
            try:
                fbs = c.execute(
                    "SELECT ts, trigger, blend, reaction FROM psyche_history WHERE flashbulb = 1 ORDER BY id DESC LIMIT 12"
                ).fetchall()
            except Exception:
                fbs = []
        seen_trigs: set[str] = set()
        for f in fbs:
            tr = str(f["trigger"])
            if tr in seen_trigs or tr.startswith("friction:bash"):
                continue
            seen_trigs.add(tr)
            fb_lines.append(f"- [{_age_label(float(f['ts']), now)}] {tr} -> {f['blend']} ({f['reaction']})")
            if len(fb_lines) >= 2:
                break

        if not (mem_lines or arch_lines or fb_lines):
            return ""

        sections = ["<hippocampus_recall>"]
        if mem_lines:
            sections.append("### Associated Experiential Memories\n" + "\n".join(mem_lines))
        if arch_lines:
            sections.append("### Relevant Archived Orbits\n" + "\n".join(arch_lines))
        if fb_lines:
            sections.append("### Salient Limbic Imprints\n" + "\n".join(fb_lines))
        sections.append("</hippocampus_recall>")
        return "\n\n".join(sections)
