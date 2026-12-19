"""Epistemic Scientific Ledger & Quality-Diversity Discovery Archive (`epistemic_lab.py`).

Replaces single-scalar benchmark chasing with genuine open-ended scientific inquiry:
  1. Conjecture -> Pre-Committed Falsifiable Prediction -> Experiment -> Surprise Ledger:
     ICHOR commits to a concrete prediction *before* running an experiment, then resolves it
     against actual observation and measures real semantic prediction error (compression progress).
  2. Quality-Diversity (QD) Discovery Archive:
     Stores mechanistic laws, simulations, tools, theorems, and emergent artifacts indexed by
     domain niche and true BGE novelty distance to all prior entries — so repeating a narrow
     corridor yields ~0 novelty while genuine conceptual leaps score high.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import DB_PATH


_STOP = frozenset({"the", "and", "for", "with", "that", "this", "from", "into", "than", "after", "under", "at", "in", "on", "of", "to", "an"})


def _lex_vec(text: str, dim: int = 512) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for tok in re.findall(r"[a-z0-9_]{2,}", (text or "").lower())[:400]:
        if tok in _STOP:
            continue
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        v[h % dim] += 1.0 if (h & 1) == 0 else -1.0
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _embed(text: str, use_bge: bool = True) -> tuple[np.ndarray, bool]:
    cleaned = (text or "").strip()[:1400] or "empty"
    if use_bge:
        try:
            import semvec

            arr = semvec.encode([cleaned])
            v = arr[0].astype(np.float32)
            n = float(np.linalg.norm(v))
            return ((v / n) if n > 1e-8 else v), True
        except Exception:
            pass
    return _lex_vec(cleaned), False


def _cal_sim(raw_cos: float, used_bge: bool) -> float:
    if used_bge:
        return float(np.clip((raw_cos - 0.55) / 0.45, 0.0, 1.0))
    return float(np.clip(raw_cos, 0.0, 1.0))


class EpistemicLab:
    """SQLite WAL-backed conjecture ledger and Quality-Diversity discovery archive."""

    def __init__(self, db_path: Path = DB_PATH, use_bge: bool = True):
        self.db_path = Path(db_path)
        self.use_bge = use_bge
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS epistemic_conjectures (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_created REAL NOT NULL,
                    ts_resolved REAL,
                    domain TEXT NOT NULL DEFAULT 'general',
                    proposer TEXT NOT NULL DEFAULT '',
                    question TEXT NOT NULL,
                    hypothesis TEXT NOT NULL,
                    prediction TEXT NOT NULL,
                    test_plan TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    observed TEXT NOT NULL DEFAULT '',
                    verdict TEXT NOT NULL DEFAULT '',
                    insight TEXT NOT NULL DEFAULT '',
                    surprise_score REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_conj_status ON epistemic_conjectures(status);

                CREATE TABLE IF NOT EXISTS qd_archive (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'general',
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    mechanism TEXT NOT NULL DEFAULT '',
                    artifact_path TEXT NOT NULL DEFAULT '',
                    conjecture_id INTEGER,
                    novelty_score REAL NOT NULL DEFAULT 1.0,
                    surprise_score REAL NOT NULL DEFAULT 0.5,
                    qd_score REAL NOT NULL DEFAULT 0.75,
                    emb_dim INTEGER NOT NULL DEFAULT 0,
                    emb_bge INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_qd_domain ON qd_archive(domain);
                """
            )
            cols = {r[1] for r in c.execute("PRAGMA table_info(epistemic_conjectures)").fetchall()}
            if "proposer" not in cols:
                c.execute("ALTER TABLE epistemic_conjectures ADD COLUMN proposer TEXT NOT NULL DEFAULT ''")

    def _find_similar_resolved(self, text: str, *, min_cal_sim: float = 0.65, limit: int = 2) -> list[dict[str, Any]]:
        """Check already-resolved conjectures so duplicate re-experiments are flagged immediately."""
        vec, used_bge = _embed(text, use_bge=self.use_bge)
        with self._conn() as c:
            rows = c.execute(
                """SELECT id, domain, question, verdict, insight, observed
                   FROM epistemic_conjectures
                   WHERE status = 'resolved'
                   ORDER BY id DESC LIMIT 100"""
            ).fetchall()
        if not rows:
            return []
        hits: list[tuple[float, dict[str, Any]]] = []
        for r in rows:
            cand_txt = f"{r['question']}\n{r['insight'] or r['observed']}"
            cvec, _ = _embed(cand_txt, use_bge=used_bge)
            if cvec.shape != vec.shape:
                continue
            sim = _cal_sim(float(np.dot(vec, cvec)), used_bge)
            if sim >= min_cal_sim:
                hits.append((
                    sim,
                    {
                        "id": int(r["id"]),
                        "domain": str(r["domain"]),
                        "verdict": str(r["verdict"]),
                        "similarity": round(sim, 3),
                        "question": str(r["question"]),
                        "insight": str(r["insight"] or r["observed"])[:240],
                    },
                ))
        hits.sort(key=lambda x: x[0], reverse=True)
        return [h[1] for h in hits[:limit]]

    def _consolidate_semantic(
        self,
        *,
        intent: str,
        action: str,
        observation: str,
        salience: float,
        valence: float,
        ts: float,
        supersede_query: str = "",
    ) -> None:
        """Mirror resolved epistemic conclusions directly into unified associative memory (semantic tier)."""
        try:
            from associative_memory import UniversalAssociativeMemory

            am = UniversalAssociativeMemory(db_path=self.db_path, use_bge=self.use_bge, session_id="epistemic_lab")
            if supersede_query:
                am.supersede_topic(
                    supersede_query,
                    factor=0.20,
                    min_cal_sim=0.60,
                    before_ts=ts,
                    include_semantic=False,
                )
            am.inscribe(
                intent=intent,
                action=action,
                observation=observation,
                salience=salience,
                valence=valence,
                ts=ts,
                session_id="epistemic_lab",
                tier="semantic",
            )
        except Exception:
            pass

    def propose_conjecture(
        self,
        *,
        question: str,
        hypothesis: str,
        prediction: str,
        domain: str = "general",
        test_plan: str = "",
        proposer: str | None = None,
    ) -> dict[str, Any]:
        import os

        now = time.time()
        prop = (proposer if proposer is not None else (os.environ.get("AUTONOMA_MIND_NAME") or "ichor")).strip().lower()
        similar = self._find_similar_resolved(f"{question}\n{hypothesis}")
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO epistemic_conjectures
                   (ts_created, domain, proposer, question, hypothesis, prediction, test_plan, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 'open')""",
                (
                    now,
                    domain.strip() or "general",
                    prop,
                    question.strip(),
                    hypothesis.strip(),
                    prediction.strip(),
                    test_plan.strip(),
                ),
            )
            cid = int(cur.lastrowid)
        out: dict[str, Any] = {
            "id": cid,
            "domain": domain.strip() or "general",
            "proposer": prop,
            "question": question.strip(),
            "hypothesis": hypothesis.strip(),
            "prediction": prediction.strip(),
            "status": "open",
        }
        if similar:
            out["similar_resolved"] = similar
        return out

    def resolve_conjecture(
        self,
        conjecture_id: int,
        *,
        observed: str,
        verdict: str = "transformed",
        insight: str = "",
    ) -> dict[str, Any]:
        verdict_norm = verdict.strip().lower()
        if verdict_norm not in ("confirmed", "refuted", "transformed", "inconclusive"):
            verdict_norm = "transformed"

        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM epistemic_conjectures WHERE id = ?",
                (int(conjecture_id),),
            ).fetchone()
            if row is None:
                raise ValueError(f"Conjecture #{conjecture_id} not found")

            pred_vec, used_bge = _embed(str(row["prediction"]), use_bge=self.use_bge)
            obs_vec, _ = _embed(observed, use_bge=used_bge)
            sim = _cal_sim(float(np.dot(pred_vec, obs_vec)), used_bge)
            # Refuted/transformed observations carry genuine epistemic surprise even when phrasing overlaps
            sem_surprise = float(np.clip(1.0 - sim, 0.0, 1.0))
            verdict_bonus = 0.25 if verdict_norm in ("refuted", "transformed") else 0.0
            surprise = round(float(np.clip(sem_surprise + verdict_bonus, 0.0, 1.0)), 4)

            now = time.time()
            c.execute(
                """UPDATE epistemic_conjectures
                   SET ts_resolved = ?, status = 'resolved', observed = ?, verdict = ?,
                       insight = ?, surprise_score = ?
                   WHERE id = ?""",
                (now, observed.strip(), verdict_norm, insight.strip(), surprise, int(conjecture_id)),
            )

        self._consolidate_semantic(
            intent=f"Conjecture C#{int(conjecture_id)} ({row['domain']}, {verdict_norm}): {row['question']}",
            action=f"conjecture_resolve:{int(conjecture_id)}",
            observation=f"Insight: {insight.strip() or observed.strip()} | Observed: {observed.strip()}",
            salience=float(np.clip(0.75 + 0.23 * surprise, 0.75, 0.98)),
            valence=0.35 if verdict_norm == "confirmed" else -0.25,
            ts=now,
            supersede_query=str(row["hypothesis"]) if verdict_norm in ("refuted", "transformed") else "",
        )
        # Award verified falsification bounty in the scarcity economy when a genuine surprise refutes/transforms a claim
        if verdict_norm in ("refuted", "transformed") and surprise >= 0.40:
            try:
                import os
                from reality_oracle import RealityOracle

                mind = os.environ.get("AUTONOMA_MIND_NAME") or "ichor"
                ro = RealityOracle() if self.db_path.resolve() == DB_PATH.resolve() else RealityOracle(db_path=self.db_path)
                ro.claim_falsification_bounty(
                    mind=mind,
                    conjecture_id=int(conjecture_id),
                    epistemic_db_path=self.db_path,
                )
            except Exception:
                pass
        return {
            "id": int(conjecture_id),
            "verdict": verdict_norm,
            "surprise_score": surprise,
            "prediction": str(row["prediction"]),
            "observed": observed.strip(),
            "insight": insight.strip(),
        }

    def list_conjectures(self, *, status: str | None = None, limit: int = 12) -> list[dict[str, Any]]:
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT * FROM epistemic_conjectures WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM epistemic_conjectures ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def record_discovery(
        self,
        *,
        domain: str,
        title: str,
        summary: str,
        mechanism: str = "",
        artifact_path: str = "",
        surprise_score: float = 0.5,
        conjecture_id: int | None = None,
    ) -> dict[str, Any]:
        now = time.time()
        dom = (domain or "general").strip()
        embed_text = f"{dom}\n{title}\n{summary}\n{mechanism}"
        vec, used_bge = _embed(embed_text, use_bge=self.use_bge)
        blob = vec.astype(np.float32).tobytes()

        with self._conn() as c:
            existing = c.execute(
                """SELECT id, domain, title, embedding FROM qd_archive
                   WHERE emb_dim = ? AND emb_bge = ? AND embedding IS NOT NULL""",
                (int(vec.shape[0]), 1 if used_bge else 0),
            ).fetchall()

            nearest_title = ""
            max_sim = 0.0
            if existing:
                mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in existing])
                raw_sims = mat @ vec
                best_i = int(np.argmax(raw_sims))
                max_sim = _cal_sim(float(raw_sims[best_i]), used_bge)
                nearest_title = str(existing[best_i]["title"])

            novelty = round(float(np.clip(1.0 - max_sim, 0.0, 1.0)), 4)
            surprise = round(float(np.clip(surprise_score, 0.0, 1.0)), 4)
            # Reward distinct domain niches gently when opening a brand new niche
            dom_cnt = int(
                c.execute("SELECT COUNT(*) FROM qd_archive WHERE LOWER(domain) = LOWER(?)", (dom,)).fetchone()[0]
            )
            niche_bonus = 0.12 if dom_cnt == 0 else 0.0
            qd_score = round(float(np.clip(0.55 * novelty + 0.45 * surprise + niche_bonus, 0.0, 1.0)), 4)

            cur = c.execute(
                """INSERT INTO qd_archive
                   (ts, domain, title, summary, mechanism, artifact_path, conjecture_id,
                    novelty_score, surprise_score, qd_score, emb_dim, emb_bge, embedding)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    now,
                    dom,
                    title.strip(),
                    summary.strip(),
                    mechanism.strip(),
                    artifact_path.strip(),
                    conjecture_id,
                    novelty,
                    surprise,
                    qd_score,
                    int(vec.shape[0]),
                    1 if used_bge else 0,
                    blob,
                ),
            )
            did = int(cur.lastrowid)

        if novelty >= 0.30:
            mech_s = f" | Mechanism: {mechanism.strip()}" if mechanism.strip() else ""
            self._consolidate_semantic(
                intent=f"Discovery D#{did} ({dom}): {title.strip()}",
                action=f"discovery:{did}",
                observation=f"{summary.strip()}{mech_s}",
                salience=float(np.clip(0.70 + 0.25 * qd_score, 0.70, 0.95)),
                valence=0.30,
                ts=now,
            )

        return {
            "id": did,
            "domain": dom,
            "title": title.strip(),
            "novelty_score": novelty,
            "surprise_score": surprise,
            "qd_score": qd_score,
            "nearest_prior": nearest_title,
        }

    def list_archive(self, *, limit: int = 15, sort_by: str = "qd_score") -> list[dict[str, Any]]:
        order = "qd_score DESC, id DESC" if sort_by == "qd_score" else "id DESC"
        with self._conn() as c:
            rows = c.execute(
                f"""SELECT id, ts, domain, title, summary, mechanism, artifact_path,
                           conjecture_id, novelty_score, surprise_score, qd_score
                    FROM qd_archive ORDER BY {order} LIMIT ?""",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._conn() as c:
            open_c = int(c.execute("SELECT COUNT(*) FROM epistemic_conjectures WHERE status='open'").fetchone()[0])
            res_c = int(c.execute("SELECT COUNT(*) FROM epistemic_conjectures WHERE status='resolved'").fetchone()[0])
            arch_n = int(c.execute("SELECT COUNT(*) FROM qd_archive").fetchone()[0])
            niches = int(c.execute("SELECT COUNT(DISTINCT LOWER(domain)) FROM qd_archive").fetchone()[0])
            avg_nov_row = c.execute("SELECT AVG(novelty_score) FROM qd_archive").fetchone()[0]
        return {
            "open_conjectures": open_c,
            "resolved_conjectures": res_c,
            "discoveries": arch_n,
            "distinct_domains": niches,
            "mean_novelty": round(float(avg_nov_row), 3) if avg_nov_row is not None else 0.0,
        }

    def summary_line(self) -> str:
        st = self.stats()
        return (
            f"conjectures={st['open_conjectures']}open/{st['resolved_conjectures']}res | "
            f"discoveries={st['discoveries']} ({st['distinct_domains']} domains)"
        )
