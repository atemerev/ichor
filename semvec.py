"""
Semantic Vector Memory Layer (bge-small-en-v1.5 on CUDA).

Provides dense-embedding retrieval over the `memories` table in state/autonoma.db,
complementing FTS5 keyword search. Embeddings are computed in a background daemon
thread whenever `memory_store` is called, stored as float32 BLOBs in `memory_vecs`,
and searched via cached numpy cosine similarity.
"""
from __future__ import annotations

import sqlite3
import threading
import time
import numpy as np
from typing import Any, Optional

from config import DB_PATH

MODEL_NAME = "BAAI/bge-small-en-v1.5"

_lock = threading.Lock()
_model = None
_model_err: Optional[str] = None
_matrix_lock = threading.Lock()
_matrix: Optional[np.ndarray] = None  # (N, 384) float32, row-aligned with memory_vecs.id
_matrix_ids: Optional[np.ndarray] = None  # (N,) int64 memory ids


def _get_model():
    global _model, _model_err
    with _lock:
        if _model is not None:
            return _model
        if _model_err is not None:
            raise RuntimeError(_model_err)
        try:
            from sentence_transformers import SentenceTransformer
            # Run on CPU (0 MiB GPU VRAM so SGLang is never touched) & offline-only (avoids IPv6 HF hub hangs!)
            _model = SentenceTransformer(MODEL_NAME, device="cpu", local_files_only=True)
            return _model
        except Exception as e:
            _model_err = f"{type(e).__name__}: {e}"
            raise


def encode(texts: list[str]) -> np.ndarray:
    m = _get_model()
    return m.encode(texts, normalize_embeddings=True, batch_size=32,
                    convert_to_numpy=True).astype(np.float32)


def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH, timeout=30)
    c.execute("PRAGMA journal_mode=WAL")
    return c


def ensure_schema() -> None:
    with _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS memory_vecs (
                memory_id INTEGER PRIMARY KEY,
                emb BLOB NOT NULL,
                ts REAL NOT NULL
            )
        """)
        c.commit()


def embed_memory_async(memory_id: int, title: str, content: str) -> None:
    """Background best-effort embedding of one memory row."""
    def work():
        try:
            ensure_schema()
            text = f"{title}. {content}"[:2000]
            emb = encode([text])[0]
            with _conn() as c:
                c.execute("INSERT OR REPLACE INTO memory_vecs (memory_id, emb, ts) VALUES (?, ?, ?)",
                          (memory_id, emb.tobytes(), time.time()))
                c.commit()
            _invalidate_matrix_cache()
        except Exception:
            pass  # never break the harness because embedding failed
    threading.Thread(target=work, daemon=True).start()


def _invalidate_matrix_cache() -> None:
    global _matrix, _matrix_ids
    with _matrix_lock:
        _matrix = None
        _matrix_ids = None


def _load_matrix() -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load (or refresh cached) embedding matrix from DB."""
    global _matrix, _matrix_ids
    with _matrix_lock:
        if _matrix is not None:
            return _matrix, _matrix_ids
        try:
            with _conn() as c:
                rows = c.execute("SELECT memory_id, emb FROM memory_vecs ORDER BY memory_id").fetchall()
            if not rows:
                return None, None
            ids = np.array([r[0] for r in rows], dtype=np.int64)
            mat = np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
            _matrix, _matrix_ids = mat, ids
            return mat, ids
        except Exception:
            return None, None


def semantic_search(query: str, limit: int = 8) -> list[dict[str, Any]]:
    """Cosine-similarity search over embedded memories. Returns [] if unavailable."""
    try:
        q_emb = encode([query])[0]
    except Exception:
        return []
    mat, ids = _load_matrix()
    if mat is None:
        return []
    sims = mat @ q_emb  # rows are L2-normalized
    top = np.argsort(-sims)[:limit]
    results = []
    with _conn() as c:
        for idx in top:
            mid = int(ids[idx])
            row = c.execute(
                "SELECT id, ts, kind, drive, tags, title, content, importance FROM memories WHERE id = ?",
                (mid,),
            ).fetchone()
            if row:
                results.append({
                    "id": row[0], "ts": row[1], "kind": row[2], "drive": row[3],
                    "tags": row[4], "title": row[5], "content": row[6],
                    "importance": row[7], "score": float(sims[idx]),
                })
    return results


def _token_jaccard(a: str, b: str) -> float:
    """Zero-dependency fallback similarity if BGE embedder is unavailable."""
    import re
    ta = set(re.findall(r"[a-z0-9_]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9_]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def max_cosine_similarity(text: str, history_texts: list[str]) -> float:
    """
    Domain-agnostic semantic similarity between `text` and a list of recent texts.
    Returns max cosine similarity in [0.0, 1.0] using CPU bge-small-en-v1.5 (with Jaccard fallback).
    """
    cleaned = [t.strip()[:1200] for t in history_texts if t and t.strip()]
    q = (text or "").strip()[:1200]
    if not q or not cleaned:
        return 0.0
    try:
        vecs = encode([q] + cleaned)
        q_vec = vecs[0]
        h_mat = vecs[1:]
        sims = h_mat @ q_vec
        return float(max(0.0, min(1.0, float(np.max(sims)))))
    except Exception:
        return float(max(_token_jaccard(q, h) for h in cleaned))


def diverse_select(
    items: list[Any],
    text_fn,
    dup_threshold: float = 0.82,
    cluster_threshold: float = 0.72,
    max_per_cluster: int = 4,
) -> tuple[list[Any], int]:
    """
    Greedy domain-agnostic anti-autophagy filter:
      1) Drops near-duplicate items (cos_sim >= dup_threshold against any already-kept item).
      2) Caps any semantic topic cluster (cos_sim >= cluster_threshold to a cluster centroid)
         at `max_per_cluster` items so no single obsession can hijack a training batch.
    Returns (selected_items, n_dropped).
    """
    if len(items) <= 1:
        return list(items), 0
    texts = [(text_fn(x) or "").strip()[:1200] for x in items]
    try:
        vecs = encode(texts)
        use_emb = True
    except Exception:
        vecs = None
        use_emb = False

    kept_idx: list[int] = []
    # When BGE embeddings are unavailable offline, calibrate fallback Jaccard thresholds proportionally
    eff_dup = dup_threshold if use_emb else min(dup_threshold, dup_threshold * 0.68)
    eff_cluster = cluster_threshold if use_emb else min(cluster_threshold, cluster_threshold * 0.55)
    # Each cluster: (centroid_idx, count)
    clusters: list[list[Any]] = []
    for i in range(len(items)):
        # 1. Exact/near duplicate check against kept items
        is_dup = False
        if use_emb and kept_idx:
            kept_mat = vecs[kept_idx]
            if float(np.max(kept_mat @ vecs[i])) >= eff_dup:
                is_dup = True
        elif kept_idx:
            if max(_token_jaccard(texts[i], texts[j]) for j in kept_idx) >= eff_dup:
                is_dup = True
        if is_dup:
            continue

        # 2. Topic cluster cap check
        matched_cluster = None
        best_sim = -1.0
        for cl in clusters:
            c_idx = cl[0]
            sim = float(vecs[i] @ vecs[c_idx]) if use_emb else _token_jaccard(texts[i], texts[c_idx])
            if sim >= eff_cluster and sim > best_sim:
                best_sim = sim
                matched_cluster = cl
        if matched_cluster is not None:
            if matched_cluster[1] >= max_per_cluster:
                continue
            matched_cluster[1] += 1
        else:
            clusters.append([i, 1])
        kept_idx.append(i)

    selected = [items[i] for i in kept_idx]
    return selected, len(items) - len(selected)
