"""
Universal Autoassociative Episodic Memory (`associative_memory.py`).

Domain-general, Lethe-inspired memory engine with zero hardcoded task/domain schemas:
  1. Universal Episodic Inscription:
     - Every lived turn `(intent, action, observation)` is stored in SQLite WAL with FTS5
       full-text indexing and dense embeddings (`semvec` CPU BGE-small, with lexical fallback).
     - Affective salience in `[0.05, 1.0]` is computed purely from universal predictive-processing
       signals (`|d_eps|`, `|valence|`, `info_gain`, `friction`).
  2. Salience-Modulated Forgetting & Automatic Superseding (Lethe):
     - Retention follows Ebbinghaus + spacing decay: `stability_h = 4 * exp(3.4 * salience) * (1 + 0.65 * ln(1 + recalls))`.
       High-surprise/high-impact episodes consolidate and persist; routine plumbing fades naturally.
     - Newer episodes with high semantic overlap (`cal_sim >= 0.80`) automatically decay the
       `superseded_factor` of older matching episodes so stale state sinks without domain rules.
  3. Autoassociative Hybrid Recall (BM25 + Calibrated Dense + 1-Hop Spreading Activation):
     - Combines SQLite FTS5 BM25 (exact identifiers, numbers, symbols) with cone-calibrated
       BGE cosine similarity via Reciprocal Rank Fusion (RRF), weighted by retention & superseding.
     - 1-hop spreading activation across temporal (`t-1 <-> t`) and semantic links performs
       CA3-style pattern completion from partial cues, surfacing linked causes/outcomes.
     - Strictly gated (silence over noise) and reconsolidates recalled episodes (`recall_count += 1`).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from config import DB_PATH, LOGS_DIR

STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "have", "will",
    "what", "when", "where", "which", "about", "after", "before", "between", "through",
    "just", "only", "been", "being", "were", "their", "there", "then", "than", "also",
    "more", "most", "some", "such", "each", "very", "here", "make", "using", "used",
    "bash", "echo", "exit", "true", "false", "none", "null", "stdout", "stderr",
    # Shell & workspace boilerplate that otherwise causes spurious cross-turn BM25 collisions
    "opt", "llms", "autonoma", "ichor", "python", "python3", "grep", "head", "tail",
    "cat", "sed", "awk", "dev", "json", "import", "print", "open", "line", "lines",
    "file", "files", "state", "logs", "world", "tmp", "usr", "bin",
})

_BOILERPLATE_CMD_RE = re.compile(
    r"^\s*(?:cd\s+[^\s;&|]+\s*&&\s*)+",
    flags=re.IGNORECASE,
)
_EXIT_HEADER_RE = re.compile(r"^\[exit=\d+\s+in\s+[\d.]+s\]\s*", flags=re.IGNORECASE)
_PROGRESS_LINE_RE = re.compile(
    r"(?:^|\n)[^\n]*(?:Loading weights:|Fetching \d+ files:|\|\s*[█▉▊▋▌▍▎▏#=>-]{3,}\s*\||\d+%\|[^|\n]*\|)[^\n]*",
    flags=re.IGNORECASE,
)
_METER_LINE_RE = re.compile(r"\[METER:[^\]]*\]", flags=re.IGNORECASE)


def _clean_for_index(text: str, *, is_action: bool = False) -> str:
    """Strip shell boilerplate, progress bars, and meter headers before embedding/FTS indexing."""
    s = (text or "").replace("\r", "\n")
    s = _PROGRESS_LINE_RE.sub(" ", s)
    s = _METER_LINE_RE.sub(" ", s)
    s = _EXIT_HEADER_RE.sub("", s.strip())
    if is_action:
        s = _BOILERPLATE_CMD_RE.sub("", s)
    return re.sub(r"\s+", " ", s).strip()


def compute_universal_salience(
    *,
    d_eps: float = 0.0,
    valence: float = 0.0,
    info_gain: float = 0.3,
    friction: float = 0.0,
) -> float:
    """Domain-general memory salience in [0.05, 1.0] from predictive-processing signals."""
    raw = (
        0.45 * abs(float(d_eps))
        + 0.35 * abs(float(valence))
        + 0.25 * max(0.0, float(info_gain))
        + 0.20 * max(0.0, float(friction))
    )
    return float(np.clip(raw, 0.05, 1.0))


def _tokenize_with_subtokens(text: str, min_len: int = 3) -> list[str]:
    """Extract identifiers while filtering shell boilerplate; split long alphabetic compound subtokens."""
    out: list[str] = []
    for raw in re.findall(r"[a-z0-9_]{2,}", (text or "").lower()):
        if len(raw) >= min_len and raw not in STOP_WORDS:
            out.append(raw)
        if "_" in raw and not any(ch.isdigit() for ch in raw):
            for part in raw.split("_"):
                if len(part) >= 6 and part.isalpha() and part not in STOP_WORDS:
                    out.append(part)
    return out


def _lexical_embed(text: str, dim: int = 128) -> np.ndarray:
    """Fast deterministic unit vector fallback when BGE is disabled/unavailable."""
    v = np.zeros(dim, dtype=np.float32)
    toks = _tokenize_with_subtokens(text, min_len=3)
    for tok in toks[:400]:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        idx = h % dim
        v[idx] += 1.0 if (h & 1) == 0 else -1.0
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _embed_text(text: str, use_bge: bool = True) -> tuple[np.ndarray, bool]:
    """Return (unit_vector, used_bge)."""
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
    return _lexical_embed(cleaned), False


def _calibrate_sim(raw_cos: float, used_bge: bool) -> float:
    """Rescale BGE's anisotropic cone [0.55, 1.0] -> [0.0, 1.0]; leave lexical cosine as-is."""
    if used_bge:
        return float(np.clip((raw_cos - 0.55) / 0.45, 0.0, 1.0))
    return float(np.clip(raw_cos, 0.0, 1.0))


def _extract_fts_terms(text: str, max_terms: int = 10) -> list[str]:
    # Capture hex/identifiers/numbers/words + snake_case subtokens >= 3 chars cleanly for FTS5
    toks = _tokenize_with_subtokens(text, min_len=3)
    seen: list[str] = []
    for t in toks:
        if t in seen:
            continue
        seen.append(t)
        if len(seen) >= max_terms:
            break
    return seen


def _retention(age_hours: float, salience: float, recall_count: int, tier: str = "episode") -> float:
    """Ebbinghaus + spacing-effect retention in (0, 1]; semantic insights consolidate ~4x slower."""
    # Cap spacing bonus so routine turns cannot become immortal solely via repetitive cueing
    eff_recalls = min(max(0, recall_count), 12 if tier == "semantic" else 4)
    tier_mult = 4.0 if tier == "semantic" else 1.0
    stability_h = (
        4.0
        * tier_mult
        * math.exp(3.4 * float(np.clip(salience, 0.05, 1.0)))
        * (1.0 + 0.65 * math.log1p(eff_recalls))
    )
    return float(math.exp(-max(0.0, age_hours) / max(0.5, stability_h)))


def _age_label(age_sec: float) -> str:
    s = max(0.0, age_sec)
    if s < 90:
        return f"{int(s)}s ago"
    if s < 3600:
        return f"{int(s // 60)}m ago"
    if s < 86400:
        return f"{s / 3600:.1f}h ago"
    return f"{s / 86400:.1f}d ago"


class UniversalAssociativeMemory:
    """Domain-general hybrid (FTS5 + BGE) + autoassociative spreading-activation episodic memory."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        use_bge: bool = True,
        session_id: str | None = None,
    ):
        self.db_path = Path(db_path)
        self.use_bge = use_bge
        self.session_id = session_id or f"s_{int(time.time())}"
        self._last_episode_id: int | None = None
        self._recent_recalled: dict[int, int] = {}  # ep_id -> turn_index for anti-echo cooldown
        self._turn_counter: int = 0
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
                CREATE TABLE IF NOT EXISTS assoc_episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL UNIQUE,
                    tier TEXT NOT NULL DEFAULT 'episode',
                    intent TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL DEFAULT '',
                    observation TEXT NOT NULL DEFAULT '',
                    salience REAL NOT NULL DEFAULT 0.30,
                    valence REAL NOT NULL DEFAULT 0.0,
                    recall_count INTEGER NOT NULL DEFAULT 0,
                    last_recalled_ts REAL NOT NULL DEFAULT 0.0,
                    superseded_factor REAL NOT NULL DEFAULT 1.0,
                    emb_dim INTEGER NOT NULL DEFAULT 0,
                    emb_bge INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_assoc_ts ON assoc_episodes(ts);

                CREATE VIRTUAL TABLE IF NOT EXISTS assoc_episodes_fts USING fts5(
                    intent,
                    action,
                    observation,
                    content='assoc_episodes',
                    content_rowid='id'
                );

                CREATE TRIGGER IF NOT EXISTS assoc_episodes_ai AFTER INSERT ON assoc_episodes BEGIN
                    INSERT INTO assoc_episodes_fts(rowid, intent, action, observation)
                    VALUES (new.id, new.intent, new.action, new.observation);
                END;

                CREATE TRIGGER IF NOT EXISTS assoc_episodes_ad AFTER DELETE ON assoc_episodes BEGIN
                    INSERT INTO assoc_episodes_fts(assoc_episodes_fts, rowid, intent, action, observation)
                    VALUES ('delete', old.id, old.intent, old.action, old.observation);
                END;

                CREATE TABLE IF NOT EXISTS assoc_links (
                    src_id INTEGER NOT NULL,
                    dst_id INTEGER NOT NULL,
                    weight REAL NOT NULL,
                    kind TEXT NOT NULL,
                    PRIMARY KEY (src_id, dst_id, kind)
                );
                CREATE INDEX IF NOT EXISTS idx_assoc_links_src ON assoc_links(src_id);
                CREATE INDEX IF NOT EXISTS idx_assoc_links_dst ON assoc_links(dst_id);
            """)
            cols = {str(r["name"]) for r in c.execute("PRAGMA table_info(assoc_episodes)").fetchall()}
            if "tier" not in cols:
                c.execute("ALTER TABLE assoc_episodes ADD COLUMN tier TEXT NOT NULL DEFAULT 'episode'")
            c.execute("CREATE INDEX IF NOT EXISTS idx_assoc_tier ON assoc_episodes(tier)")

    @staticmethod
    def _fingerprint(ts: float, intent: str, action: str, observation: str) -> str:
        # Bucket timestamp to 1s so re-running backfill is strictly idempotent
        raw = f"{int(ts)}|{intent[:200]}|{action[:200]}|{observation[:200]}"
        return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:24]

    def count(self) -> int:
        with self._conn() as c:
            return int(c.execute("SELECT COUNT(*) FROM assoc_episodes").fetchone()[0])

    def inscribe(
        self,
        *,
        intent: str = "",
        action: str = "",
        observation: str = "",
        salience: float = 0.30,
        valence: float = 0.0,
        ts: float | None = None,
        session_id: str | None = None,
        prev_episode_id: int | None = None,
        tier: str = "episode",
    ) -> int | None:
        """Store a universal episode or consolidated semantic insight with asymmetric Lethe superseding."""
        tier_norm = "semantic" if str(tier or "").strip().lower() == "semantic" else "episode"
        intent_s = _clean_for_index(intent, is_action=False)[:600]
        action_s = _clean_for_index(action, is_action=True)[:500]
        obs_s = _clean_for_index(observation, is_action=False)[:900]
        if not (intent_s or action_s or obs_s):
            return None

        now = float(ts if ts is not None else time.time())
        sid = session_id or self.session_id
        sal = float(np.clip(salience, 0.05, 1.0))
        val = float(np.clip(valence, -1.0, 1.0))
        fp = self._fingerprint(now, f"{tier_norm}|{intent_s}", action_s, obs_s)

        embed_src = f"{intent_s}\n{action_s}\n{obs_s}"
        vec, used_bge = _embed_text(embed_src, use_bge=self.use_bge)
        blob = vec.astype(np.float32).tobytes()

        with self._conn() as c:
            existing = c.execute("SELECT id FROM assoc_episodes WHERE fingerprint = ?", (fp,)).fetchone()
            if existing is not None:
                ep_id = int(existing["id"])
                if tier_norm == "episode":
                    self._last_episode_id = ep_id
                return ep_id

            # Load recent same-dim embeddings (plus all recent semantic rows) for linking & asymmetric superseding
            recent_rows = c.execute(
                """SELECT id, ts, tier, salience, emb_dim, emb_bge, embedding, superseded_factor
                   FROM assoc_episodes
                   WHERE emb_dim = ? AND emb_bge = ? AND embedding IS NOT NULL
                     AND (tier = 'semantic' OR id IN (
                         SELECT id FROM assoc_episodes
                         WHERE emb_dim = ? AND emb_bge = ? AND embedding IS NOT NULL
                         ORDER BY id DESC LIMIT 250
                     ))
                   ORDER BY id DESC LIMIT 600""",
                (int(vec.shape[0]), 1 if used_bge else 0, int(vec.shape[0]), 1 if used_bge else 0),
            ).fetchall()

            cur = c.execute(
                """INSERT INTO assoc_episodes
                   (ts, session_id, fingerprint, tier, intent, action, observation, salience, valence, emb_dim, emb_bge, embedding)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (now, sid, fp, tier_norm, intent_s, action_s, obs_s, sal, val, int(vec.shape[0]), 1 if used_bge else 0, blob),
            )
            ep_id = int(cur.lastrowid)

            # 1. Temporal link from previous episode in the stream (causal action -> consequence chain)
            prev_id = prev_episode_id if prev_episode_id is not None else (self._last_episode_id if tier_norm == "episode" else None)
            if prev_id is not None and prev_id != ep_id:
                c.execute(
                    "INSERT OR REPLACE INTO assoc_links (src_id, dst_id, weight, kind) VALUES (?, ?, ?, ?)",
                    (int(prev_id), ep_id, 0.70, "temporal"),
                )
                c.execute(
                    "INSERT OR REPLACE INTO assoc_links (src_id, dst_id, weight, kind) VALUES (?, ?, ?, ?)",
                    (ep_id, int(prev_id), 0.45, "temporal_rev"),
                )

            # 2. Semantic links + Asymmetric Lethe superseding:
            #    - Routine 'episode' turns NEVER supersede consolidated 'semantic' insights.
            #    - Low-salience 'episode' chatter NEVER crushes high-salience 'episode' memories.
            #    - Newer 'semantic' insights supersede stale 'episode' turns and near-duplicate older 'semantic' rows.
            if recent_rows:
                mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in recent_rows])
                sims = mat @ vec
                ranked_idx = np.argsort(-sims)
                linked = 0
                for idx in ranked_idx[:16]:
                    raw_sim = float(sims[idx])
                    cal_sim = _calibrate_sim(raw_sim, used_bge)
                    other = recent_rows[idx]
                    other_id = int(other["id"])
                    if other_id == ep_id:
                        continue
                    other_tier = str(other["tier"] or "episode")
                    other_sal = float(other["salience"])
                    if float(other["ts"]) <= now:
                        should_sup = False
                        decay_mult = 0.35
                        if tier_norm == "episode":
                            # Only supersede same-tier episodes when similarity is high and salience is comparable
                            if other_tier == "episode" and cal_sim >= 0.78 and sal >= (other_sal - 0.15):
                                should_sup = True
                                decay_mult = 0.35
                        else:
                            # Semantic consolidation supersedes matching raw episodes and near-identical older semantic notes
                            if other_tier == "episode" and cal_sim >= 0.68:
                                should_sup = True
                                decay_mult = 0.25
                            elif other_tier == "semantic" and cal_sim >= 0.84:
                                should_sup = True
                                decay_mult = 0.35
                        if should_sup:
                            new_sup = max(0.05, float(other["superseded_factor"]) * decay_mult)
                            c.execute(
                                "UPDATE assoc_episodes SET superseded_factor = ? WHERE id = ?",
                                (new_sup, other_id),
                            )
                    if cal_sim >= 0.55 and linked < 3:
                        c.execute(
                            "INSERT OR REPLACE INTO assoc_links (src_id, dst_id, weight, kind) VALUES (?, ?, ?, ?)",
                            (ep_id, other_id, round(cal_sim, 4), "semantic"),
                        )
                        c.execute(
                            "INSERT OR REPLACE INTO assoc_links (src_id, dst_id, weight, kind) VALUES (?, ?, ?, ?)",
                            (other_id, ep_id, round(cal_sim, 4), "semantic"),
                        )
                        linked += 1

        if tier_norm == "episode":
            self._last_episode_id = ep_id
        return ep_id

    def recall(
        self,
        cue_text: str,
        *,
        top_k: int = 3,
        min_score: float = 0.22,
        exclude_recent_n: int = 4,
        cooldown_turns: int = 4,
        now_ts: float | None = None,
        reconsolidate: bool = True,
    ) -> list[dict[str, Any]]:
        """Autoassociative hybrid recall: FTS5 BM25 + calibrated BGE + RRF + 1-hop spreading activation."""
        cue = _clean_for_index(cue_text or "", is_action=False)
        if not cue:
            return []

        now = float(now_ts if now_ts is not None else time.time())
        self._turn_counter += 1
        vec, used_bge = _embed_text(cue, use_bge=self.use_bge)
        terms = _extract_fts_terms(cue, max_terms=10)

        with self._conn() as c:
            # Exclude the newest `exclude_recent_n` raw episodes (already visible in active working context).
            # Consolidated semantic insights are only excluded if created in the last 1-2 turns.
            recent_ids = {
                int(r["id"])
                for r in c.execute(
                    "SELECT id FROM assoc_episodes WHERE tier = 'episode' ORDER BY id DESC LIMIT ?",
                    (max(0, int(exclude_recent_n)),),
                ).fetchall()
            }

            # Channel A: FTS5 BM25 lexical recall (nails exact symbols, numbers, hex, filenames)
            bm25_ranks: dict[int, int] = {}
            if terms:
                fts_q = " OR ".join(f'"{t}"' for t in terms[:8])
                try:
                    rows = c.execute(
                        """SELECT rowid AS id FROM assoc_episodes_fts
                           WHERE assoc_episodes_fts MATCH ?
                           ORDER BY bm25(assoc_episodes_fts)
                           LIMIT 30""",
                        (fts_q,),
                    ).fetchall()
                    for rank, r in enumerate(rows):
                        bm25_ranks[int(r["id"])] = rank
                except Exception:
                    pass

            # Channel B: Calibrated dense vector search (always includes consolidated 'semantic' insights
            # plus the newest 1500 episodic rows so durable insights never fall off a sliding window).
            vec_rows = c.execute(
                """SELECT id, ts, tier, intent, action, observation, salience, valence,
                          recall_count, superseded_factor, embedding
                   FROM assoc_episodes
                   WHERE emb_dim = ? AND emb_bge = ? AND embedding IS NOT NULL
                     AND (tier = 'semantic' OR id IN (
                         SELECT id FROM assoc_episodes
                         WHERE emb_dim = ? AND emb_bge = ? AND embedding IS NOT NULL AND tier = 'episode'
                         ORDER BY id DESC LIMIT 1500
                     ))
                   ORDER BY id DESC LIMIT 2500""",
                (int(vec.shape[0]), 1 if used_bge else 0, int(vec.shape[0]), 1 if used_bge else 0),
            ).fetchall()
            if not vec_rows and not bm25_ranks:
                return []

            meta_by_id: dict[int, dict[str, Any]] = {}
            vec_scores: dict[int, float] = {}
            vec_ranks: dict[int, int] = {}
            if vec_rows:
                mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in vec_rows])
                raw_sims = mat @ vec
                order = np.argsort(-raw_sims)
                for rank, idx in enumerate(order):
                    r = vec_rows[int(idx)]
                    eid = int(r["id"])
                    cal = _calibrate_sim(float(raw_sims[int(idx)]), used_bge)
                    meta_by_id[eid] = dict(r)
                    vec_scores[eid] = cal
                    if rank < 40 and cal >= 0.25:
                        vec_ranks[eid] = rank

            # Ensure any BM25-only hits also have metadata loaded
            missing_ids = [eid for eid in bm25_ranks if eid not in meta_by_id]
            if missing_ids:
                ph = ",".join("?" for _ in missing_ids)
                for r in c.execute(
                    f"""SELECT id, ts, tier, intent, action, observation, salience, valence,
                               recall_count, superseded_factor
                        FROM assoc_episodes WHERE id IN ({ph})""",
                    missing_ids,
                ).fetchall():
                    meta_by_id[int(r["id"])] = dict(r)

            # Combine via RRF + calibrated vector strength × Lethe retention × superseded_factor
            rrf_k = 12.0
            direct_scores: dict[int, float] = {}
            candidate_ids = set(bm25_ranks.keys()) | set(vec_ranks.keys())
            for eid in candidate_ids:
                m = meta_by_id.get(eid)
                if not m:
                    continue
                rrf = 0.0
                if eid in bm25_ranks:
                    rrf += 1.0 / (rrf_k + bm25_ranks[eid])
                if eid in vec_ranks:
                    rrf += 1.0 / (rrf_k + vec_ranks[eid])
                # Normalize RRF (~0..0.167) onto [0, 1] and blend with calibrated vector cosine
                rrf_norm = min(1.0, rrf * 6.0)
                v_cal = vec_scores.get(eid, 0.0)
                match_strength = 0.55 * rrf_norm + 0.45 * v_cal

                tier_m = str(m.get("tier") or "episode")
                age_h = max(0.0, (now - float(m["ts"])) / 3600.0)
                ret = _retention(age_h, float(m["salience"]), int(m["recall_count"]), tier=tier_m)
                sup = float(m["superseded_factor"])
                sal_boost = 0.65 + 0.35 * float(m["salience"])
                tier_boost = 1.25 if tier_m == "semantic" else 1.0
                direct_scores[eid] = match_strength * ret * sup * sal_boost * tier_boost

            # 1-hop autoassociative spreading activation from top seeds (CA3 pattern completion)
            final_scores = dict(direct_scores)
            seeds = sorted(direct_scores.items(), key=lambda x: x[1], reverse=True)[:5]
            if seeds:
                seed_ids = [s[0] for s in seeds]
                ph = ",".join("?" for _ in seed_ids)
                links = c.execute(
                    f"SELECT src_id, dst_id, weight, kind FROM assoc_links WHERE src_id IN ({ph})",
                    seed_ids,
                ).fetchall()
                neighbor_ids = [int(lk["dst_id"]) for lk in links if int(lk["dst_id"]) not in meta_by_id]
                if neighbor_ids:
                    nph = ",".join("?" for _ in neighbor_ids)
                    for r in c.execute(
                        f"""SELECT id, ts, tier, intent, action, observation, salience, valence,
                                   recall_count, superseded_factor
                            FROM assoc_episodes WHERE id IN ({nph})""",
                        neighbor_ids,
                    ).fetchall():
                        meta_by_id[int(r["id"])] = dict(r)
                for lk in links:
                    src, dst = int(lk["src_id"]), int(lk["dst_id"])
                    if dst not in meta_by_id:
                        continue
                    m_dst = meta_by_id[dst]
                    tier_dst = str(m_dst.get("tier") or "episode")
                    age_h = max(0.0, (now - float(m_dst["ts"])) / 3600.0)
                    ret_dst = _retention(age_h, float(m_dst["salience"]), int(m_dst["recall_count"]), tier=tier_dst)
                    spread = direct_scores.get(src, 0.0) * float(lk["weight"]) * 0.52 * ret_dst * float(m_dst["superseded_factor"])
                    if spread > 0.0:
                        final_scores[dst] = final_scores.get(dst, 0.0) + spread

            # Rank, apply recency-exclusion + anti-echo cooldown + strict silence-over-noise threshold
            ranked = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
            picked: list[dict[str, Any]] = []
            for eid, sc in ranked:
                if sc < min_score:
                    break
                if eid in recent_ids:
                    continue
                last_t = self._recent_recalled.get(eid, -9999)
                if cooldown_turns > 0 and (self._turn_counter - last_t) < cooldown_turns:
                    continue
                m = meta_by_id[eid]
                picked.append({
                    "id": eid,
                    "tier": str(m.get("tier") or "episode"),
                    "score": round(float(sc), 4),
                    "age": _age_label(now - float(m["ts"])),
                    "salience": round(float(m["salience"]), 2),
                    "valence": round(float(m["valence"]), 2),
                    "superseded_factor": round(float(m["superseded_factor"]), 2),
                    "intent": m["intent"],
                    "action": m["action"],
                    "observation": m["observation"],
                    "via_spreading": eid not in direct_scores,
                })
                if len(picked) >= top_k:
                    break

            # Reconsolidation + Hebbian co-recall link strengthening (gated so low-salience plumbing
            # does not self-reinforce into immortality)
            if reconsolidate and picked:
                for p in picked:
                    eid = int(p["id"])
                    self._recent_recalled[eid] = self._turn_counter
                    if p["tier"] == "semantic" or float(p["salience"]) >= 0.35:
                        c.execute(
                            "UPDATE assoc_episodes SET recall_count = recall_count + 1, last_recalled_ts = ? WHERE id = ?",
                            (now, eid),
                        )
                if len(picked) >= 2:
                    for i in range(len(picked)):
                        for j in range(i + 1, len(picked)):
                            a, b = int(picked[i]["id"]), int(picked[j]["id"])
                            c.execute(
                                """INSERT INTO assoc_links (src_id, dst_id, weight, kind)
                                   VALUES (?, ?, 0.35, 'co_recall')
                                   ON CONFLICT(src_id, dst_id, kind)
                                   DO UPDATE SET weight = MIN(0.95, weight + 0.10)""",
                                (a, b),
                            )

        return picked

    def supersede_topic(
        self,
        query: str,
        *,
        factor: float = 0.12,
        min_cal_sim: float = 0.55,
        before_ts: float | None = None,
        include_semantic: bool = False,
    ) -> int:
        """Explicitly decay older episodes (and optionally semantic insights) semantically matching `query`."""
        q = _clean_for_index(query or "", is_action=False)
        if not q:
            return 0
        vec, used_bge = _embed_text(q, use_bge=self.use_bge)
        cutoff = float(before_ts if before_ts is not None else time.time())
        updated = 0
        tier_clause = "" if include_semantic else "AND tier = 'episode'"
        with self._conn() as c:
            rows = c.execute(
                f"""SELECT id, ts, tier, superseded_factor, embedding
                    FROM assoc_episodes
                    WHERE emb_dim = ? AND emb_bge = ? AND embedding IS NOT NULL AND ts <= ? {tier_clause}
                    ORDER BY id DESC LIMIT 2000""",
                (int(vec.shape[0]), 1 if used_bge else 0, cutoff),
            ).fetchall()
            if not rows:
                return 0
            mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
            raw_sims = mat @ vec
            for i, r in enumerate(rows):
                cal = _calibrate_sim(float(raw_sims[i]), used_bge)
                if cal >= min_cal_sim:
                    new_sup = max(0.03, float(r["superseded_factor"]) * float(factor))
                    c.execute(
                        "UPDATE assoc_episodes SET superseded_factor = ? WHERE id = ?",
                        (new_sup, int(r["id"])),
                    )
                    updated += 1
        return updated

    def sample_distant(
        self,
        *,
        k: int = 3,
        min_salience: float = 0.25,
        exclude_recent_n: int = 8,
    ) -> list[dict[str, Any]]:
        """Greedy farthest-point (MaxMin) sampling of `k` semantically distant episodes for lateral synthesis."""
        if k <= 0:
            return []
        now = time.time()
        with self._conn() as c:
            recent_ids = {
                int(r["id"])
                for r in c.execute(
                    "SELECT id FROM assoc_episodes ORDER BY id DESC LIMIT ?",
                    (max(0, int(exclude_recent_n)),),
                ).fetchall()
            }
            rows = c.execute(
                """SELECT id, ts, intent, action, observation, salience, valence,
                          superseded_factor, emb_dim, emb_bge, embedding
                   FROM assoc_episodes
                   WHERE embedding IS NOT NULL AND salience >= ? AND superseded_factor >= 0.35
                   ORDER BY id DESC LIMIT 400""",
                (float(min_salience),),
            ).fetchall()

        pool = [dict(r) for r in rows if int(r["id"]) not in recent_ids]
        if not pool:
            return []

        # Keep consistent embedding geometry (prefer most common emb_dim/emb_bge)
        target_geom = (int(pool[0]["emb_dim"]), int(pool[0]["emb_bge"]))
        pool = [r for r in pool if (int(r["emb_dim"]), int(r["emb_bge"])) == target_geom]
        if not pool:
            return []

        mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in pool])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = np.divide(mat, np.maximum(norms, 1e-8))

        # Seed with a stochastic salience-weighted pick so consecutive dreams explore fresh pairs
        rng = np.random.default_rng()
        weights = np.array([max(0.05, float(r["salience"])) for r in pool], dtype=np.float64)
        weights /= weights.sum()
        chosen_idx = [int(rng.choice(len(pool), p=weights))]

        while len(chosen_idx) < min(k, len(pool)):
            sims_to_chosen = mat @ mat[chosen_idx].T  # (N, M)
            max_sim = sims_to_chosen.max(axis=1)
            for ci in chosen_idx:
                max_sim[ci] = 2.0  # exclude already picked
            nxt = int(np.argmin(max_sim))
            if max_sim[nxt] >= 1.9:
                break
            chosen_idx.append(nxt)

        out: list[dict[str, Any]] = []
        for idx in chosen_idx:
            m = pool[idx]
            out.append({
                "id": int(m["id"]),
                "age": _age_label(now - float(m["ts"])),
                "salience": round(float(m["salience"]), 2),
                "valence": round(float(m["valence"]), 2),
                "intent": m["intent"],
                "action": m["action"],
                "observation": m["observation"],
            })
        return out

    def format_recall_block(self, episodes: list[dict[str, Any]], char_budget: int = 1100) -> str:
        """Render recalled episodes and semantic insights compactly for ephemeral tail recall."""
        if not episodes:
            return ""
        lines = ["<associative_recall>"]
        used = len(lines[0]) + len("</associative_recall>") + 4
        for ep in episodes:
            tag = "linked" if ep.get("via_spreading") else f"rel={ep['score']:.2f}"
            is_sem = str(ep.get("tier") or "episode") == "semantic"
            prefix = f"insight #{ep['id']}" if is_sem else f"#{ep['id']}"
            act = ep["action"][:140]
            obs = ep["observation"][:260 if is_sem else 220]
            intent = ep["intent"][:180 if is_sem else 140]
            parts = []
            if is_sem:
                if intent:
                    parts.append(intent)
                if obs:
                    parts.append(obs)
            else:
                if intent:
                    parts.append(f"thought: {intent}")
                if act:
                    parts.append(f"act: {act}")
                if obs:
                    parts.append(f"obs: {obs}")
            body = " | ".join(parts)
            line = f"- [{prefix} · {ep['age']} · {tag} · sal={ep['salience']:.2f}] {body}"
            if used + len(line) + 1 > char_budget and len(lines) > 1:
                break
            lines.append(line)
            used += len(line) + 1
        lines.append("</associative_recall>")
        return "\n".join(lines) if len(lines) > 2 else ""

    def sync_epistemic_insights(self) -> int:
        """Idempotently mirror resolved conjectures and novel discoveries into semantic tier."""
        added = 0
        with self._conn() as c:
            tables = {
                str(r[0])
                for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            }
            conj_rows = (
                c.execute(
                    """SELECT id, ts_resolved, ts_created, domain, question, verdict, observed, insight, surprise_score
                       FROM epistemic_conjectures
                       WHERE status = 'resolved'
                       ORDER BY id ASC"""
                ).fetchall()
                if "epistemic_conjectures" in tables
                else []
            )
            qd_rows = (
                c.execute(
                    """SELECT id, ts, domain, title, summary, mechanism, novelty_score, qd_score
                       FROM qd_archive
                       WHERE novelty_score >= 0.30
                       ORDER BY id ASC"""
                ).fetchall()
                if "qd_archive" in tables
                else []
            )

        for r in conj_rows:
            ts = float(r["ts_resolved"] or r["ts_created"] or time.time())
            surp = float(r["surprise_score"] or 0.5)
            verdict = str(r["verdict"] or "resolved")
            sal = float(np.clip(0.75 + 0.23 * surp, 0.75, 0.98))
            before_n = self.count()
            self.inscribe(
                intent=f"Conjecture C#{r['id']} ({r['domain']}, {verdict}): {r['question']}",
                action=f"conjecture_resolve:{r['id']}",
                observation=f"Insight: {r['insight'] or r['observed']} | Observed: {r['observed']}",
                salience=sal,
                valence=0.35 if verdict == "confirmed" else -0.25,
                ts=ts,
                session_id="epistemic_sync",
                tier="semantic",
            )
            if self.count() > before_n:
                added += 1

        for r in qd_rows:
            ts = float(r["ts"] or time.time())
            qd = float(r["qd_score"] or 0.5)
            sal = float(np.clip(0.70 + 0.25 * qd, 0.70, 0.95))
            mech = f" | Mechanism: {r['mechanism']}" if r["mechanism"] else ""
            before_n = self.count()
            self.inscribe(
                intent=f"Discovery D#{r['id']} ({r['domain']}): {r['title']}",
                action=f"discovery:{r['id']}",
                observation=f"{r['summary']}{mech}",
                salience=sal,
                valence=0.30,
                ts=ts,
                session_id="epistemic_sync",
                tier="semantic",
            )
            if self.count() > before_n:
                added += 1
        return added

    def repair_crushed_memories(self) -> int:
        """Restore high-salience episodes (e.g. principal updates) crushed by legacy symmetric superseding."""
        with self._conn() as c:
            cur = c.execute(
                """UPDATE assoc_episodes
                   SET superseded_factor = 1.0, tier = 'semantic'
                   WHERE salience >= 0.85 AND superseded_factor < 0.50 AND intent LIKE 'Principal Inbox%'"""
            )
            return int(cur.rowcount or 0)


def _norm_token_set(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9_]{3,}", (text or "").lower())
        if t not in STOP_WORDS
    }


def _jaccard(a: str, b: str) -> float:
    sa, sb = _norm_token_set(a), _norm_token_set(b)
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0


_CORE_ID_PREFIX_RE = re.compile(r"^(?:\[[a-zA-Z][a-zA-Z0-9_]{0,16}\]\s*)+")
_CORE_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "had", "not", "but", "into", "over", "under", "via", "per", "all", "any", "its", "can",
    "may", "will", "been", "being", "than", "then", "also", "only", "more", "most", "after",
    "before", "during", "between", "about", "using", "used", "tasks", "task", "oracle", "policy",
    "operator", "system", "model", "still", "never", "always", "returns", "returned", "based",
})
_POLICY_RULED_OUT_RE = re.compile(r"\b(?:excluded|disabled|banned|prohibited|operator\s+policy)\b", re.IGNORECASE)


def _strip_core_id_prefix(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    cleaned = _CORE_ID_PREFIX_RE.sub("", cleaned).strip()
    return cleaned[:320]


def _core_content_tokens(text: str) -> set[str]:
    return {
        t for t in re.findall(r"[a-z0-9_]{2,}", (text or "").lower())
        if t not in _CORE_STOPWORDS
    }


def _overlap_coeff(a: str, b: str) -> float:
    ta, tb = _core_content_tokens(a), _core_content_tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(min(len(ta), len(tb)))


class CoreMemory:
    """Bounded, domain-agnostic Letta-style core working memory with Lethe archival spillover.

    Stores durable distilled insights across compactions so they are never lost to recursive
    lossy summarization (JPEG-of-a-JPEG). When a slot exceeds its hard cap, the oldest /
    least-referenced entry spills cleanly into `UniversalAssociativeMemory` (`tier='semantic'`).
    """

    SLOTS: dict[str, tuple[str, int]] = {
        "facts": ("f", 12),
        "ruled_out": ("r", 10),
        "open_threads": ("t", 6),
    }

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, Any] = self._load()

    def _empty(self) -> dict[str, Any]:
        return {
            "version": 1,
            "updated_ts": 0.0,
            "next_seq": 1,
            "facts": [],
            "ruled_out": [],
            "open_threads": [],
        }

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    out = self._empty()
                    out["updated_ts"] = float(raw.get("updated_ts", 0.0) or 0.0)
                    out["next_seq"] = int(raw.get("next_seq", 1) or 1)
                    for slot in self.SLOTS:
                        items = raw.get(slot)
                        if isinstance(items, list):
                            cleaned = []
                            for it in items:
                                if isinstance(it, dict) and str(it.get("text", "")).strip():
                                    txt = _strip_core_id_prefix(str(it["text"]))
                                    if len(txt) < 6:
                                        continue
                                    # Deduplicate existing near-identical entries on load
                                    merged = False
                                    for prev in cleaned:
                                        if (
                                            txt.lower() == prev["text"].lower()
                                            or _jaccard(txt, prev["text"]) >= 0.68
                                            or (
                                                min(len(_core_content_tokens(txt)), len(_core_content_tokens(prev["text"]))) >= 5
                                                and _overlap_coeff(txt, prev["text"]) >= 0.85
                                            )
                                        ):
                                            prev["ts"] = max(prev["ts"], float(it.get("ts", 0.0) or 0.0))
                                            prev["refs"] = max(prev["refs"], int(it.get("refs", 1) or 1))
                                            if len(txt) > len(prev["text"]):
                                                prev["text"] = txt
                                            merged = True
                                            break
                                    if not merged:
                                        cleaned.append({
                                            "id": str(it.get("id") or ""),
                                            "text": txt,
                                            "ts": float(it.get("ts", 0.0) or 0.0),
                                            "refs": int(it.get("refs", 1) or 1),
                                            "status": str(it.get("status") or "working"),
                                            "challenge_note": str(it.get("challenge_note") or ""),
                                            "revisions": int(it.get("revisions", 0) or 0),
                                            "refuted": bool(it.get("refuted", False)),
                                        })
                            out[slot] = cleaned
                    return out
            except Exception:
                pass
        return self._empty()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data["updated_ts"] = time.time()
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def is_empty(self) -> bool:
        return not any(self.data.get(slot) for slot in self.SLOTS)

    def _alloc_id(self, slot: str) -> str:
        prefix = self.SLOTS[slot][0]
        seq = int(self.data.get("next_seq", 1))
        self.data["next_seq"] = seq + 1
        return f"{prefix}{seq}"

    def _find_match(self, target: str, slots: tuple[str, ...] | None = None) -> tuple[str, int] | None:
        q = (target or "").strip()
        if not q:
            return None
        q_low = q.lower()
        search_slots = slots or tuple(self.SLOTS.keys())
        # 1. Exact ID match
        for slot in search_slots:
            for idx, it in enumerate(self.data[slot]):
                if str(it.get("id", "")).lower() == q_low:
                    return slot, idx
        # 2. Substring or highest Jaccard match (>= 0.35)
        best: tuple[float, str, int] | None = None
        for slot in search_slots:
            for idx, it in enumerate(self.data[slot]):
                txt = str(it.get("text", ""))
                if q_low in txt.lower():
                    score = 0.90
                else:
                    score = _jaccard(q, txt)
                if score >= 0.35 and (best is None or score > best[0]):
                    best = (score, slot, idx)
        return (best[1], best[2]) if best is not None else None

    def _blocked_by_policy_ruled_out(self, cleaned: str) -> bool:
        """Prevent compactor from resurrecting old facts/threads that conflict with an explicit policy ruled-out rule."""
        toks = _core_content_tokens(cleaned)
        if not toks:
            return False
        stems = {t[:6] for t in toks if len(t) >= 6}
        for it in self.data.get("ruled_out") or []:
            rtxt = str(it.get("text") or "")
            if not it.get("refuted") and not _POLICY_RULED_OUT_RE.search(rtxt):
                continue
            rtoks = _core_content_tokens(rtxt)
            rstems = {t[:6] for t in rtoks if len(t) >= 6}
            shared = (toks & rtoks) | (stems & rstems)
            if len(shared) >= 2 or _overlap_coeff(cleaned, rtxt) >= 0.35:
                return True
        return False

    def _add_to_slot(
        self,
        slot: str,
        text: str,
        *,
        now: float,
        assoc_mem: UniversalAssociativeMemory | None = None,
    ) -> tuple[bool, int]:
        cleaned = _strip_core_id_prefix(text)
        if len(cleaned) < 6:
            return False, 0

        if slot in ("facts", "open_threads") and self._blocked_by_policy_ruled_out(cleaned):
            return False, 0

        items: list[dict[str, Any]] = self.data[slot]
        # Deduplicate near-identical / subsumed entries already in the slot
        c_toks = _core_content_tokens(cleaned)
        for it in items:
            it_toks = _core_content_tokens(it["text"])
            if (
                cleaned.lower() == it["text"].lower()
                or _jaccard(cleaned, it["text"]) >= 0.68
                or (min(len(c_toks), len(it_toks)) >= 5 and _overlap_coeff(cleaned, it["text"]) >= 0.85)
            ):
                it["ts"] = now
                it["refs"] = int(it.get("refs", 1)) + 1
                if len(cleaned) > len(it["text"]):
                    it["text"] = cleaned
                return False, 0

        entry = {
            "id": self._alloc_id(slot),
            "text": cleaned,
            "ts": now,
            "refs": 1,
            "status": "working",
            "challenge_note": "",
            "revisions": 0,
            "refuted": False,
        }
        items.append(entry)

        # Mirror durable insights immediately into semantic tier of unified associative memory
        if assoc_mem is not None and slot in ("facts", "ruled_out"):
            label = "Working belief" if slot == "facts" else "Ruled-out hypothesis"
            try:
                assoc_mem.inscribe(
                    intent=f"{label} ({entry['id']})",
                    action=f"core_memory:{slot}",
                    observation=cleaned,
                    salience=0.84,
                    valence=0.20 if slot == "facts" else -0.15,
                    ts=now,
                    session_id="core_memory",
                    tier="semantic",
                )
            except Exception:
                pass

        # Enforce hard slot cap with Lethe archival spillover
        spilled = 0
        cap = self.SLOTS[slot][1]
        while len(items) > cap:
            # Evict oldest least-referenced item (never evict the freshly added entry)
            evict_idx = min(
                range(len(items) - 1),
                key=lambda i: (int(items[i].get("refs", 1)), float(items[i].get("ts", 0.0))),
            )
            evicted = items.pop(evict_idx)
            spilled += 1
            if assoc_mem is not None and slot in ("facts", "ruled_out"):
                label = "Consolidated fact" if slot == "facts" else "Consolidated ruled-out"
                try:
                    assoc_mem.inscribe(
                        intent=f"{label} ({evicted['id']})",
                        action=f"core_spillover:{slot}",
                        observation=evicted["text"],
                        salience=0.82,
                        valence=0.15 if slot == "facts" else -0.15,
                        ts=float(evicted.get("ts") or now),
                        session_id="core_spillover",
                        tier="semantic",
                    )
                except Exception:
                    pass
        return True, spilled

    def apply_ops(
        self,
        ops: dict[str, Any],
        *,
        assoc_mem: UniversalAssociativeMemory | None = None,
        now_ts: float | None = None,
    ) -> dict[str, int]:
        """Apply structured delta ops (`supersede`, `prune_threads`, `add_facts`, `add_ruled_out`, `add_threads`)."""
        now = float(now_ts if now_ts is not None else time.time())
        stats = {"added": 0, "superseded": 0, "pruned": 0, "spilled": 0}
        if not isinstance(ops, dict):
            return stats

        # 1. Explicit superseding of outdated/falsified entries
        for item in (ops.get("supersede") or []):
            if not isinstance(item, dict):
                continue
            old_q = str(item.get("old") or "").strip()
            new_t = _strip_core_id_prefix(str(item.get("new") or ""))
            if not old_q or len(new_t) < 6:
                continue
            hit = self._find_match(old_q)
            old_text = old_q
            if hit is not None:
                slot, idx = hit
                old_text = str(self.data[slot][idx]["text"])
                self.data[slot][idx]["text"] = new_t
                self.data[slot][idx]["ts"] = now
                self.data[slot][idx]["refs"] = int(self.data[slot][idx].get("refs", 1)) + 1
                stats["superseded"] += 1
            else:
                added, sp = self._add_to_slot("facts", new_t, now=now, assoc_mem=assoc_mem)
                stats["added"] += int(added)
                stats["spilled"] += sp
            if assoc_mem is not None:
                try:
                    assoc_mem.supersede_topic(
                        old_text,
                        factor=0.12,
                        min_cal_sim=0.55,
                        before_ts=now,
                        include_semantic=True,
                    )
                    assoc_mem.inscribe(
                        intent="Superseded belief update",
                        action="core_memory:supersede",
                        observation=new_t,
                        salience=0.90,
                        valence=0.25,
                        ts=now + 0.01,
                        session_id="core_memory",
                        tier="semantic",
                    )
                except Exception:
                    pass

        # 2. Prune closed / resolved threads (or explicitly retired items)
        for q in (ops.get("prune_threads") or []) + (ops.get("prune") or []):
            if not isinstance(q, str) or not q.strip():
                continue
            hit = self._find_match(q, slots=("open_threads", "facts", "ruled_out"))
            if hit is not None:
                slot, idx = hit
                self.data[slot].pop(idx)
                stats["pruned"] += 1

        # 3. Add new atomic facts, ruled-out hypotheses, and open threads
        slot_map = (
            ("add_facts", "facts"),
            ("add_ruled_out", "ruled_out"),
            ("add_threads", "open_threads"),
        )
        for key, slot in slot_map:
            vals = ops.get(key) or []
            if isinstance(vals, list):
                for val in vals:
                    if isinstance(val, str):
                        added, sp = self._add_to_slot(slot, val, now=now, assoc_mem=assoc_mem)
                        stats["added"] += int(added)
                        stats["spilled"] += sp

        self.save()
        return stats

    # ------------------------------------------------------------------
    # Direct epistemic belief-revision operations (`ichor memory ...`)
    # ------------------------------------------------------------------
    @staticmethod
    def _format_age(ts: float, now: float) -> str:
        if ts <= 0.0:
            return "?"
        age_s = max(0.0, now - ts)
        if age_s < 3600.0:
            return f"{int(age_s // 60)}m"
        if age_s < 86400.0:
            return f"{age_s / 3600.0:.1f}h"
        return f"{age_s / 86400.0:.1f}d"

    def list_entries(self, *, now_ts: float | None = None, stale_hours: float = 2.0) -> list[dict[str, Any]]:
        now = float(now_ts if now_ts is not None else time.time())
        out: list[dict[str, Any]] = []
        for slot in ("facts", "ruled_out", "open_threads"):
            for it in self.data.get(slot) or []:
                ts = float(it.get("ts") or 0.0)
                age_h = ((now - ts) / 3600.0) if ts > 0.0 else 999.0
                status = str(it.get("status") or "working")
                is_stale = (slot == "facts" and status == "working" and age_h >= stale_hours)
                out.append({
                    "id": str(it.get("id") or ""),
                    "slot": slot,
                    "status": "stale" if is_stale else status,
                    "age": self._format_age(ts, now),
                    "age_hours": round(age_h, 2),
                    "revisions": int(it.get("revisions", 0) or 0),
                    "challenge_note": str(it.get("challenge_note") or ""),
                    "text": str(it.get("text") or ""),
                })
        return out

    def confirm(self, target: str, *, note: str = "", now_ts: float | None = None) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        hit = self._find_match(target, slots=("facts", "open_threads", "ruled_out"))
        if hit is None:
            return {"ok": False, "error": f"Belief not found: {target}"}
        slot, idx = hit
        it = self.data[slot][idx]
        it["ts"] = now
        it["status"] = "verified"
        it["challenge_note"] = ""
        it["refs"] = int(it.get("refs", 1) or 1) + 1
        if note.strip():
            it["text"] = f"{it['text']} (confirmed: {note.strip()[:120]})"
        self.save()
        return {"ok": True, "id": it["id"], "slot": slot, "status": "verified", "text": it["text"]}

    def challenge(self, target: str, *, note: str = "", now_ts: float | None = None) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        hit = self._find_match(target, slots=("facts", "ruled_out", "open_threads"))
        if hit is None:
            return {"ok": False, "error": f"Belief not found: {target}"}
        slot, idx = hit
        it = self.data[slot][idx]
        clean_note = (note or "needs empirical re-verification").strip()[:160]
        it["status"] = "contested"
        it["challenge_note"] = clean_note
        it["ts"] = now
        # Queue a verification thread so the mind actually tests the contested belief
        self._add_to_slot(
            "open_threads",
            f"Re-test [{it['id']}]: {clean_note} (claim: {str(it['text'])[:100]})",
            now=now,
        )
        self.save()
        return {"ok": True, "id": it["id"], "slot": slot, "status": "contested", "challenge_note": clean_note, "text": it["text"]}

    def revise(
        self,
        target: str,
        *,
        new_text: str,
        assoc_mem: UniversalAssociativeMemory | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        cleaned = _strip_core_id_prefix(new_text)
        if len(cleaned) < 6:
            return {"ok": False, "error": "new_text must be at least 6 characters"}
        hit = self._find_match(target, slots=("facts", "open_threads", "ruled_out"))
        if hit is None:
            return {"ok": False, "error": f"Belief not found: {target}"}
        slot, idx = hit
        it = self.data[slot][idx]
        old_text = str(it.get("text") or "")
        it["text"] = cleaned
        it["ts"] = now
        it["status"] = "verified"
        it["challenge_note"] = ""
        it["revisions"] = int(it.get("revisions", 0) or 0) + 1
        it["refs"] = int(it.get("refs", 1) or 1) + 1
        if assoc_mem is not None and old_text:
            try:
                assoc_mem.supersede_topic(old_text, factor=0.12, min_cal_sim=0.55, before_ts=now, include_semantic=True)
                assoc_mem.inscribe(
                    intent=f"Revised belief ({it['id']})",
                    action="core_memory:revise",
                    observation=cleaned,
                    salience=0.90,
                    valence=0.25,
                    ts=now + 0.01,
                    session_id="core_memory",
                    tier="semantic",
                )
            except Exception:
                pass
        self.save()
        return {"ok": True, "id": it["id"], "slot": slot, "old_text": old_text, "text": cleaned, "revisions": it["revisions"]}

    def retract(
        self,
        target: str,
        *,
        reason: str = "",
        assoc_mem: UniversalAssociativeMemory | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        now = float(now_ts if now_ts is not None else time.time())
        hit = self._find_match(target, slots=("facts", "open_threads"))
        if hit is None:
            return {"ok": False, "error": f"Belief not found in facts/open_threads: {target}"}
        slot, idx = hit
        removed = self.data[slot].pop(idx)
        old_text = str(removed.get("text") or "")
        why = (reason or "empirically refuted").strip()[:160]
        refuted_txt = f"Refuted [{removed.get('id', '')}]: {old_text[:140]} — {why}"
        self._add_to_slot("ruled_out", refuted_txt, now=now, assoc_mem=assoc_mem)
        # Mark the newly added ruled_out entry as explicitly refuted so compactor cannot resurrect it
        for r_it in reversed(self.data.get("ruled_out") or []):
            if refuted_txt[:30].lower() in str(r_it.get("text", "")).lower():
                r_it["refuted"] = True
                r_it["status"] = "refuted"
                break
        if assoc_mem is not None and old_text:
            try:
                assoc_mem.supersede_topic(old_text, factor=0.10, min_cal_sim=0.50, before_ts=now, include_semantic=True)
            except Exception:
                pass
        self.save()
        return {"ok": True, "retracted_id": removed.get("id", ""), "old_text": old_text, "reason": why}

    def format_for_compactor(self) -> str:
        """Render current core memory with IDs so the compactor can emit exact delta ops."""
        if self.is_empty():
            return "(empty)"
        lines: list[str] = []
        for slot, title in (("facts", "Working Beliefs"), ("ruled_out", "Ruled Out"), ("open_threads", "Open Threads")):
            items = self.data.get(slot) or []
            if not items:
                continue
            lines.append(f"{title}:")
            for it in items:
                st = str(it.get("status") or "working")
                tag = f" [{st}]" if st != "working" else ""
                lines.append(f"  [{it['id']}]{tag} {it['text']}")
        return "\n".join(lines)

    def render(self, char_budget: int = 3200, *, now_ts: float | None = None, stale_hours: float = 2.0) -> str:
        """Render bounded `<core_memory>` block with fallible framing, age, and epistemic status."""
        if self.is_empty():
            return ""
        now = float(now_ts if now_ts is not None else time.time())
        lines = ["<core_memory>"]
        used = len(lines[0]) + len("</core_memory>") + 4
        sections = (
            ("facts", "Working Beliefs (fallible — verify, challenge, revise, or retract via `ichor memory`):"),
            ("ruled_out", "Ruled Out / Refuted:"),
            ("open_threads", "Open Questions:"),
        )
        for slot, heading in sections:
            items = self.data.get(slot) or []
            if not items:
                continue
            sec_lines = [heading]
            for it in items:
                ts = float(it.get("ts") or 0.0)
                age_s = self._format_age(ts, now)
                age_h = ((now - ts) / 3600.0) if ts > 0.0 else 999.0
                st = str(it.get("status") or "working")
                if slot == "facts":
                    if st == "contested":
                        cn = str(it.get("challenge_note") or "").strip()
                        meta = f"{it['id']} | {age_s} | CONTESTED" + (f": {cn[:60]}" if cn else "")
                    elif st == "verified":
                        meta = f"{it['id']} | {age_s} | confirmed"
                    elif age_h >= stale_hours:
                        meta = f"{it['id']} | {age_s} | stale"
                    else:
                        meta = f"{it['id']} | {age_s}"
                else:
                    meta = f"{it['id']} | {age_s}" if ts > 0 else str(it["id"])
                sec_lines.append(f"- [{meta}] {it['text']}")
            for ln in sec_lines:
                if used + len(ln) + 1 > char_budget and len(lines) > 1:
                    break
                lines.append(ln)
                used += len(ln) + 1
        lines.append("</core_memory>")
        return "\n".join(lines) if len(lines) > 2 else ""


def refresh_pinned_core_memory(
    messages: list[dict[str, Any]],
    core_mem: CoreMemory,
    *,
    char_budget: int = 2800,
) -> bool:
    """Refresh `<core_memory>...</core_memory>` in-place inside messages[1] when core_memory.json updated on disk.

    Preserves KV prefix on normal turns (only rewrites when mtime/updated_ts actually changed).
    """
    if len(messages) < 2 or not isinstance(messages[1], dict):
        return False
    fresh = CoreMemory(path=core_mem.path)
    core_mem.data = fresh.data
    rendered = fresh.render(char_budget=char_budget)
    content = str(messages[1].get("content") or "")
    if "<core_memory>" in content and "</core_memory>" in content:
        new_content = re.sub(
            r"<core_memory>.*?</core_memory>",
            lambda _m: rendered,
            content,
            count=1,
            flags=re.DOTALL,
        )
    elif rendered:
        new_content = f"{rendered}\n\n{content}" if content else rendered
    else:
        return False
    if new_content != content:
        messages[1]["content"] = new_content
        return True
    return False

    def backfill_from_archives(self, logs_dir: Path = LOGS_DIR, max_files: int = 20) -> int:
        """Idempotently index historical `history_archive_*.json` transcripts into associative memory."""
        files = sorted(Path(logs_dir).glob("history_archive_*.json"))[-max_files:]
        added = 0
        for f in files:
            try:
                msgs = json.loads(f.read_text(encoding="utf-8"))
                mtime = float(f.stat().st_mtime)
            except Exception:
                continue
            if not isinstance(msgs, list):
                continue
            # Estimate timestamps spaced backwards from archive mtime
            n_msgs = len(msgs)
            prev_id: int | None = None
            sid = f"arch_{f.stem}"
            i = 0
            while i < n_msgs:
                m = msgs[i]
                if not isinstance(m, dict) or m.get("role") != "assistant":
                    i += 1
                    continue
                intent = (m.get("reasoning_content") or m.get("content") or "").strip()
                tcs = m.get("tool_calls") or []
                act_parts = []
                for tc in tcs:
                    arg = (tc.get("function") or {}).get("arguments", "")
                    act_parts.append(str(arg))
                action = " ; ".join(act_parts)
                # Gather immediately following tool outputs
                obs_parts = []
                j = i + 1
                while j < n_msgs and isinstance(msgs[j], dict) and msgs[j].get("role") == "tool":
                    obs_parts.append((msgs[j].get("content") or "").strip())
                    j += 1
                obs = "\n".join(obs_parts)
                if intent or action or obs:
                    # Estimate universal salience from structural friction + non-empty reasoning length
                    low_obs = obs.lower()
                    fric = 0.65 if ("traceback" in low_obs or "[timeout" in low_obs or "[blocked]" in low_obs or "[exit=1" in low_obs) else 0.0
                    richness = min(1.0, len(intent) / 1200.0)
                    sal = float(np.clip(0.22 + 0.35 * fric + 0.25 * richness, 0.12, 0.88))
                    est_ts = mtime - max(0, n_msgs - i) * 18.0
                    before_n = self.count()
                    eid = self.inscribe(
                        intent=intent,
                        action=action,
                        observation=obs,
                        salience=sal,
                        valence=-0.45 * fric,
                        ts=est_ts,
                        session_id=sid,
                        prev_episode_id=prev_id,
                    )
                    if eid is not None:
                        prev_id = eid
                        if self.count() > before_n:
                            added += 1
                i = max(i + 1, j)
        return added
