"""Tests for the semantic vector memory layer (semvec.py)."""
import time
import pytest
from memory import MemoryStore
import semvec


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    import semvec as sv
    db = str(tmp_path_factory.mktemp("db") / "test_semvec.db")
    sv.DB_PATH = db  # direct assignment (monkeypatch is function-scoped)
    sv.ensure_schema()  # create memory_vecs table before async embedder threads race
    s = MemoryStore(db_path=db, memory_dir=tmp_path_factory.mktemp("mem"))
    s.store_memory("insight", "self_understanding", "KV cache eviction",
                   "Under long conversations the SGLang KV cache is evicted oldest-first, causing prefill recomputation.", importance=0.9)
    s.store_memory("skill", "coding", "Git bisect workflow",
                   "Use git bisect to find the commit that introduced a regression by binary searching history.", importance=0.7)
    s.store_memory("experiment", "benchmarks", "Throughput measurement",
                   "Measured 208 tok/s decode throughput with DFlash speculative decoding on 4x RTX 4090.", importance=0.8)
    # Wait for background embeddings (skip instead of hanging if embedder unavailable)
    import sqlite3
    n = 0
    for _ in range(20):
        with sqlite3.connect(db) as c:
            n = c.execute("SELECT COUNT(*) FROM memory_vecs").fetchone()[0]
        if n >= 3:
            break
        time.sleep(1)
    if n < 3:
        pytest.skip("semantic embeddings unavailable (background embedder did not run)")
    return s


def test_semantic_search_finds_paraphrase(store):
    results = semvec.semantic_search("why does generation slow down after many turns", limit=3)
    assert len(results) >= 1
    assert "KV cache" in results[0]["title"] or "KV cache" in results[0]["content"]


def test_semantic_search_distinguishes_topics(store):
    results = semvec.semantic_search("how to find a bug-causing commit in git history", limit=1)
    assert "bisect" in results[0]["title"].lower() or "bisect" in results[0]["content"].lower()
