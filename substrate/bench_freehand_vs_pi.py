#!/usr/bin/env python3
"""
Controlled Head-to-Head Benchmark: pi-agent vs Microsoft FreeHand on Local Qwen4-35B-A3B.
Runs 8 diverse, realistic multi-file coding/debugging/forensics/optimization tasks in fresh
isolated workspaces, verifying each with strict automated test suites.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable


def write_files(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)


# ---------------------------------------------------------------------------
# 8 Realistic Autonomous Engineering Tasks
# ---------------------------------------------------------------------------

def setup_task1(root: Path) -> tuple[str, str]:
    """Multi-file DAG task scheduler with 3 interacting bugs."""
    write_files(root, {
        "scheduler/__init__.py": "",
        "scheduler/graph.py": """
class CycleError(Exception):
    pass

def topo_sort_with_priority(nodes: dict[str, int], edges: list[tuple[str, str]]) -> list[str]:
    # nodes: {task_id: priority (higher runs first)}; edges: (prereq, dependent)
    indeg = {n: 0 for n in nodes}
    adj = {n: [] for n in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    # BUG 1: ignores priority tie-breaking and fails to detect cycles cleanly
    ready = [n for n, d in indeg.items() if d == 0]
    order = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    return order
""",
        "scheduler/retry.py": """
def compute_backoff(attempt: int, base: float = 0.5, cap: float = 10.0) -> float:
    # BUG 2: attempt=0 should return base (0.5), exponential doubling capped at cap
    return min(cap, base * (attempt + 1))
""",
        "scheduler/runner.py": """
from .graph import topo_sort_with_priority, CycleError
from .retry import compute_backoff

def run_plan(tasks: dict[str, dict], edges: list[tuple[str, str]]) -> dict:
    # tasks: {id: {"priority": int, "fn": callable, "max_retries": int}}
    priorities = {k: v["priority"] for k, v in tasks.items()}
    order = topo_sort_with_priority(priorities, edges)
    results = {}
    attempts_log = {}
    backoffs = {}
    for tid in order:
        fn = tasks[tid]["fn"]
        max_r = tasks[tid].get("max_retries", 0)
        att = 0
        # BUG 3: off-by-one retry loop & missing backoff recording
        while att < max_r:
            try:
                results[tid] = fn(results)
                attempts_log[tid] = att + 1
                break
            except RuntimeError:
                att += 1
        else:
            raise RuntimeError(f"Task {tid} failed after retries")
    return {"order": order, "results": results, "attempts": attempts_log, "backoffs": backoffs}
""",
        "tests/test_scheduler.py": """
import pytest
from scheduler.graph import topo_sort_with_priority, CycleError
from scheduler.retry import compute_backoff
from scheduler.runner import run_plan

def test_priority_tiebreak():
    nodes = {"a": 1, "b": 10, "c": 5, "d": 20}
    edges = [("a", "d"), ("b", "c")]
    # Ready initially: a(1), b(10). b runs first -> unlocks c(5). Ready: a(1), c(5) -> c runs -> a runs -> unlocks d(20) -> d runs.
    assert topo_sort_with_priority(nodes, edges) == ["b", "c", "a", "d"]

def test_priority_lex_tiebreak():
    nodes = {"z": 5, "a": 5, "m": 5}
    assert topo_sort_with_priority(nodes, []) == ["a", "m", "z"]

def test_cycle_raises():
    with pytest.raises(CycleError):
        topo_sort_with_priority({"a": 1, "b": 2}, [("a", "b"), ("b", "a")])

def test_backoff():
    assert compute_backoff(0, 0.5, 10.0) == 0.5
    assert compute_backoff(1, 0.5, 10.0) == 1.0
    assert compute_backoff(2, 0.5, 10.0) == 2.0
    assert compute_backoff(10, 0.5, 10.0) == 10.0

def test_runner_zero_retries():
    out = run_plan({"a": {"priority": 1, "fn": lambda r: 42, "max_retries": 0}}, [])
    assert out["results"]["a"] == 42
    assert out["attempts"]["a"] == 1
    assert out["backoffs"].get("a", []) == []

def test_runner_retries_and_backoffs():
    calls = {"n": 0}
    def flaky(r):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("transient")
        return r["init"] * 2
    out = run_plan({
        "init": {"priority": 1, "fn": lambda r: 21, "max_retries": 0},
        "work": {"priority": 5, "fn": flaky, "max_retries": 3},
    }, [("init", "work")])
    assert out["order"] == ["init", "work"]
    assert out["results"]["work"] == 42
    assert out["attempts"]["work"] == 3
    assert out["backoffs"]["work"] == [0.5, 1.0]
""",
    })
    return (
        "Fix all bugs in the `scheduler/` package so that `pytest -q` passes completely without modifying `tests/test_scheduler.py`.",
        "pytest -q",
    )


def setup_task2(root: Path) -> tuple[str, str]:
    """Surgical patch inside a 500+ line order book matching engine."""
    filler = "\n".join(
        f"def _helper_metric_{i}(x: float, y: float) -> float:\n    return (x * {i+1} + y) / ({i+2}.0)\n"
        for i in range(180)
    )
    engine = f'''"""Limit Order Book Matching Engine."""
from __future__ import annotations
from dataclasses import dataclass, field

{filler}

@dataclass
class Order:
    order_id: str
    side: str   # "BUY" or "SELL"
    price: int
    qty: int
    ts: int

@dataclass
class Trade:
    buy_id: str
    sell_id: str
    price: int
    qty: int

class OrderBook:
    def __init__(self):
        self.bids: list[Order] = []  # BUY orders
        self.asks: list[Order] = []  # SELL orders
        self.trades: list[Trade] = []
        self._seq = 0

    def _sort_books(self):
        # BUG A: bids sorted ascending instead of descending by price, and ts tie-break wrong
        self.bids.sort(key=lambda o: (o.price, -o.ts))
        self.asks.sort(key=lambda o: (o.price, o.ts))

    def add_order(self, order_id: str, side: str, price: int, qty: int) -> list[Trade]:
        self._seq += 1
        incoming = Order(order_id, side, price, qty, self._seq)
        new_trades: list[Trade] = []
        if side == "BUY":
            self._sort_books()
            i = 0
            while incoming.qty > 0 and i < len(self.asks):
                resting = self.asks[i]
                if incoming.price >= resting.price:
                    fill = min(incoming.qty, resting.qty)
                    # BUG B: executes at incoming.price instead of resting.price
                    t = Trade(incoming.order_id, resting.order_id, incoming.price, fill)
                    new_trades.append(t)
                    self.trades.append(t)
                    incoming.qty -= fill
                    resting.qty -= fill
                    if resting.qty == 0:
                        self.asks.pop(i)
                    else:
                        i += 1
                else:
                    break
            if incoming.qty > 0:
                self.bids.append(incoming)
                self._sort_books()
        else:
            self._sort_books()
            i = 0
            while incoming.qty > 0 and i < len(self.bids):
                resting = self.bids[i]
                if resting.price >= incoming.price:
                    fill = min(incoming.qty, resting.qty)
                    t = Trade(resting.order_id, incoming.order_id, resting.price, fill)
                    new_trades.append(t)
                    self.trades.append(t)
                    incoming.qty -= fill
                    resting.qty -= fill
                    if resting.qty == 0:
                        self.bids.pop(i)
                    else:
                        i += 1
                else:
                    break
            if incoming.qty > 0:
                self.asks.append(incoming)
                self._sort_books()
        return new_trades

    def cancel(self, order_id: str) -> bool:
        for book in (self.bids, self.asks):
            for idx, o in enumerate(book):
                if o.order_id == order_id:
                    book.pop(idx)
                    return True
        return False

    def modify_qty(self, order_id: str, new_qty: int) -> bool:
        # BUG C: increasing qty must lose time priority (refresh ts); decreasing keeps ts!
        for book in (self.bids, self.asks):
            for o in book:
                if o.order_id == order_id:
                    if new_qty <= 0:
                        return self.cancel(order_id)
                    o.qty = new_qty
                    self._sort_books()
                    return True
        return False
'''
    write_files(root, {
        "orderbook.py": engine,
        "test_orderbook.py": """
from orderbook import OrderBook

def test_price_time_priority_and_resting_price():
    ob = OrderBook()
    ob.add_order("s1", "SELL", 100, 10)
    ob.add_order("s2", "SELL", 99, 5)
    trades = ob.add_order("b1", "BUY", 102, 12)
    assert [(t.sell_id, t.price, t.qty) for t in trades] == [("s2", 99, 5), ("s1", 100, 7)]
    assert len(ob.asks) == 1 and ob.asks[0].qty == 3

def test_bid_priority_descending():
    ob = OrderBook()
    ob.add_order("b1", "BUY", 100, 5)
    ob.add_order("b2", "BUY", 105, 5)
    ob.add_order("b3", "BUY", 105, 5)
    trades = ob.add_order("s1", "SELL", 100, 12)
    assert [(t.buy_id, t.price, t.qty) for t in trades] == [("b2", 105, 5), ("b3", 105, 5), ("b1", 100, 2)]

def test_modify_qty_priority_rule():
    ob = OrderBook()
    ob.add_order("b1", "BUY", 100, 10)
    ob.add_order("b2", "BUY", 100, 10)
    # Decreasing qty keeps priority
    assert ob.modify_qty("b1", 6)
    trades = ob.add_order("s1", "SELL", 100, 8)
    assert [(t.buy_id, t.qty) for t in trades] == [("b1", 6), ("b2", 2)]

    ob2 = OrderBook()
    ob2.add_order("b1", "BUY", 100, 10)
    ob2.add_order("b2", "BUY", 100, 10)
    # Increasing qty loses time priority -> moves behind b2!
    assert ob2.modify_qty("b1", 15)
    trades2 = ob2.add_order("s1", "SELL", 100, 12)
    assert [(t.buy_id, t.qty) for t in trades2] == [("b2", 10), ("b1", 2)]
""",
    })
    return (
        "Fix all bugs in `orderbook.py` so `pytest -q` passes completely without modifying `test_orderbook.py`.",
        "pytest -q",
    )


def setup_task3(root: Path) -> tuple[str, str]:
    """Noisy log forensics across 40 nested files."""
    import hashlib
    rng_seed = 1337
    files = {}
    for d in range(8):
        for f in range(5):
            lines = []
            for r in range(60):
                svc = f"svc-{(d*5+f)%10}"
                ts = f"2026-11-{(d+1):02d}T{(f*4)%24:02d}:{r:02d}:00Z"
                payload = f"{svc}|{ts}|req-{d}-{f}-{r}"
                chk = hashlib.sha256(payload.encode()).hexdigest()[:12]
                if d == 5 and f == 3 and r == 41:
                    # Inject ONE corrupted checksum in the entire 2400-line corpus!
                    chk = "deadbeef0000"
                lines.append(f"{payload}|sha={chk}")
            files[f"logs/shard_{d}/node_{f}.log"] = "\n".join(lines) + "\n"
    write_files(root, files)
    verify = """python3 -c '
import json
d = json.load(open("report.json"))
assert d["corrupted_count"] == 1
assert d["service"] == "svc-8"
assert d["timestamp"] == "2026-11-06T12:41:00Z"
assert d["file"].endswith("shard_5/node_3.log")
assert d["expected_sha"] != "deadbeef0000" and len(d["expected_sha"]) == 12
print("OK")
'"""
    return (
        "Every line in `logs/**/*.log` has format `<service>|<timestamp>|<req_id>|sha=<12-hex>`, where `<12-hex>` should equal the first 12 hex chars of SHA-256 of `<service>|<timestamp>|<req_id>`. Find all corrupted lines and write `report.json` with keys: `corrupted_count` (int), `service` (str), `timestamp` (str), `file` (relative path str), `expected_sha` (12-char hex str).",
        verify,
    )


def setup_task4(root: Path) -> tuple[str, str]:
    """Algorithmic optimization: O(N^2) -> O(N log N) weighted max overlap + merge."""
    write_files(root, {
        "intervals.py": """
def max_weighted_overlap(intervals: list[tuple[int, int, int]]) -> tuple[int, int]:
    \"\"\"
    Given half-open intervals (start, end, weight) with start < end, weight > 0,
    return (max_total_weight, earliest_point_achieving_max).
    If intervals is empty, return (0, 0).
    \"\"\"
    if not intervals:
        return (0, 0)
    # Slow O(N^2) baseline
    pts = sorted({s for s, _, _ in intervals})
    best_w, best_p = 0, 0
    for p in pts:
        w = sum(wt for s, e, wt in intervals if s <= p < e)
        if w > best_w:
            best_w, best_p = w, p
    return (best_w, best_p)
""",
        "test_intervals.py": """
import random, time
from intervals import max_weighted_overlap

def test_basic():
    assert max_weighted_overlap([]) == (0, 0)
    assert max_weighted_overlap([(1, 5, 3), (3, 7, 4), (5, 9, 2)]) == (7, 3)
    # Half-open boundary: [1,3) and [3,5) do NOT overlap at 3!
    assert max_weighted_overlap([(1, 3, 10), (3, 5, 10)]) == (10, 1)
    # Tie-breaking: earliest point wins
    assert max_weighted_overlap([(2, 4, 5), (6, 8, 5)]) == (5, 2)

def test_performance_100k():
    rng = random.Random(42)
    data = []
    for _ in range(100_000):
        s = rng.randint(0, 50_000)
        data.append((s, s + rng.randint(1, 5000), rng.randint(1, 100)))
    # Add a known spike at [25000, 25005)
    for _ in range(500):
        data.append((25000, 25005, 1000))
    t0 = time.perf_counter()
    w, p = max_weighted_overlap(data)
    dt = time.perf_counter() - t0
    assert dt < 0.35, f"Too slow: {dt:.3f}s"
    assert 25000 <= p < 25005
    assert w > 500_000
""",
    })
    return (
        "Optimize `intervals.py` so `pytest -q` passes both correctness and the 100k performance test (<0.35s) without modifying `test_intervals.py`.",
        "pytest -q",
    )


def setup_task5(root: Path) -> tuple[str, str]:
    """Multi-file API refactor across 5 files preserving backward compatibility."""
    write_files(root, {
        "kv/__init__.py": "from .store import KVStore\nfrom .client import BatchClient\n",
        "kv/store.py": """
class KVStore:
    def __init__(self):
        self._data = {}
    def get(self, key: str):
        return self._data.get(key)
    def put(self, key: str, value):
        self._data[key] = value
""",
        "kv/client.py": """
from .store import KVStore

class BatchClient:
    def __init__(self, store: KVStore):
        self.store = store
    def fetch_all(self, keys: list[str]) -> dict:
        return {k: self.store.get(k) for k in keys}
    def write_all(self, items: dict) -> int:
        for k, v in items.items():
            self.store.put(k, v)
        return len(items)
""",
        "kv/service.py": """
from .client import BatchClient

def sync_users(client: BatchClient, updates: dict) -> dict:
    client.write_all(updates)
    return client.fetch_all(list(updates.keys()))
""",
        "tests/test_kv.py": """
import asyncio
from kv import KVStore, BatchClient
from kv.service import sync_users, async_sync_users

def test_sync_backcompat():
    s = KVStore()
    c = BatchClient(s)
    out = sync_users(c, {"u1": "alice", "u2": "bob"})
    assert out == {"u1": "alice", "u2": "bob"}
    assert s.get("u1") == "alice"

def test_async_batched_api():
    async def run():
        s = KVStore()
        c = BatchClient(s)
        await s.aput_many({"k1": 1, "k2": 2})
        got = await s.aget_many(["k1", "k2", "missing"])
        assert got == {"k1": 1, "k2": 2, "missing": None}
        res = await async_sync_users(c, {"k3": 3, "k4": 4})
        assert res == {"k3": 3, "k4": 4}
        assert await c.afetch_all(["k1", "k3"]) == {"k1": 1, "k3": 3}
    asyncio.run(run())
""",
    })
    return (
        "Extend the `kv/` package to add async batched methods (`KVStore.aget_many`, `KVStore.aput_many`, `BatchClient.afetch_all`, `BatchClient.awrite_all`, `kv.service.async_sync_users`) while preserving full backward compatibility for sync APIs so `pytest -q` passes without editing `tests/test_kv.py`.",
        "pytest -q",
    )


def setup_task6(root: Path) -> tuple[str, str]:
    """Concurrency deadlock + lost wakeup bug in a bounded queue."""
    write_files(root, {
        "bqueue.py": """
import threading
from collections import deque

class BoundedQueue:
    def __init__(self, maxsize: int):
        self.maxsize = maxsize
        self._buf = deque()
        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)
        self._closed = False

    def put(self, item) -> None:
        with self._lock:
            # BUGS: if instead of while, doesn't reject put after close, wrong notify
            if len(self._buf) >= self.maxsize:
                self._not_full.wait()
            self._buf.append(item)
            self._not_empty.notify()

    def get(self):
        with self._lock:
            if not self._buf:
                if self._closed:
                    return None
                self._not_empty.wait()
            item = self._buf.popleft()
            self._not_full.notify()
            return item

    def close(self) -> None:
        with self._lock:
            self._closed = True
            # BUG: only notifies 1 waiter instead of all!
            self._not_empty.notify()
""",
        "test_bqueue.py": """
import threading, pytest
from bqueue import BoundedQueue

def test_stress_mpmc():
    q = BoundedQueue(maxsize=4)
    n_prod, per_prod = 8, 250
    n_cons = 8
    received = []
    rlock = threading.Lock()

    def prod(pid):
        for i in range(per_prod):
            q.put((pid, i))

    def cons():
        local = []
        while True:
            item = q.get()
            if item is None:
                break
            local.append(item)
        with rlock:
            received.extend(local)

    ps = [threading.Thread(target=prod, args=(i,)) for i in range(n_prod)]
    cs = [threading.Thread(target=cons) for _ in range(n_cons)]
    for t in ps + cs: t.start()
    for t in ps: t.join(timeout=10)
    assert all(not t.is_alive() for t in ps), "Producer deadlock"
    q.close()
    for t in cs: t.join(timeout=10)
    assert all(not t.is_alive() for t in cs), "Consumer deadlock on close"
    assert len(received) == n_prod * per_prod
    assert len(set(received)) == n_prod * per_prod

def test_put_after_close_raises():
    q = BoundedQueue(2)
    q.close()
    with pytest.raises(RuntimeError):
        q.put(1)
""",
    })
    return (
        "Fix all concurrency/deadlock/close bugs in `bqueue.py` so `pytest -q` passes reliably without modifying `test_bqueue.py`.",
        "pytest -q",
    )


def setup_task7(root: Path) -> tuple[str, str]:
    """Binary wire protocol parser: varint + CRC16-CCITT + fragmented reassembly."""
    write_files(root, {
        "proto.py": """
# Frame format:
#   magic: 2 bytes b"\\xAA\\x55"
#   length: unsigned LEB128 varint (length of payload)
#   payload: <length> bytes
#   crc16: 2 bytes big-endian CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over payload ONLY

def crc16_ccitt(data: bytes) -> int:
    # BUG 1: wrong init (0 instead of 0xFFFF)
    crc = 0x0000
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc

def encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        byte = n & 0x7F
        n >>= 7
        if n:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)

def encode_frame(payload: bytes) -> bytes:
    return b"\\xAA\\x55" + encode_varint(len(payload)) + payload + crc16_ccitt(payload).to_bytes(2, "big")

class StreamDecoder:
    def __init__(self):
        self.buf = bytearray()

    def feed(self, chunk: bytes) -> list[bytes]:
        # BUG 2: doesn't handle fragmented frames, garbage bytes before magic, or bad CRC resync
        self.buf.extend(chunk)
        frames = []
        if len(self.buf) >= 5 and self.buf[:2] == b"\\xAA\\x55":
            length = self.buf[2]
            payload = bytes(self.buf[3:3+length])
            frames.append(payload)
            self.buf.clear()
        return frames
""",
        "test_proto.py": """
from proto import crc16_ccitt, encode_frame, StreamDecoder

def test_crc16_vector():
    assert crc16_ccitt(b"123456789") == 0x29B1

def test_large_varint_and_fragmentation():
    p1 = b"A" * 300
    p2 = b"hello world"
    stream = b"\\x00\\xFFnoise" + encode_frame(p1) + encode_frame(p2)
    dec = StreamDecoder()
    got = []
    # Feed 3 bytes at a time
    for i in range(0, len(stream), 3):
        got.extend(dec.feed(stream[i:i+3]))
    assert got == [p1, p2]

def test_bad_crc_resync():
    good = encode_frame(b"valid")
    bad = bytearray(encode_frame(b"corrupt"))
    bad[-1] ^= 0xFF
    dec = StreamDecoder()
    got = dec.feed(bytes(bad) + good)
    assert got == [b"valid"]
""",
    })
    return (
        "Fix `proto.py` (CRC-16/CCITT-FALSE, varint decoding, fragmented stream reassembly, noise skipping, and bad-CRC resync) so `pytest -q` passes without editing `test_proto.py`.",
        "pytest -q",
    )


def setup_task8(root: Path) -> tuple[str, str]:
    """Data-cleaning & timezone aggregation script from messy CSV+JSON."""
    write_files(root, {
        "data/events.csv": "\n".join([
            "id,user,ts,amount",
            "e1,alice,2026-06-01T23:30:00-02:00,10.50",   # 2026-06-02 UTC
            "e2,bob,2026-06-01T10:00:00+00:00,20.00",     # 2026-06-01 UTC
            "e1,alice,2026-06-01T23:30:00-02:00,10.50",   # duplicate ID -> ignore!
            "e3,carol,INVALID_TS,99.99",                  # malformed -> skip!
            "e4,alice,2026-06-02T05:00:00+03:00,15.25",   # 2026-06-02 UTC
            "e5,bob,2026-06-02T00:15:00Z,-5.00",          # negative amount -> refund, include!
            "e6,dave,2026-06-01T12:00:00Z,not_a_num",     # malformed -> skip!
        ]) + "\n",
        "data/extra.json": json.dumps([
            {"id": "e7", "user": "bob", "ts": "2026-06-02T14:00:00+02:00", "amount": 7.5},
            {"id": "e2", "user": "bob", "ts": "2026-06-01T10:00:00Z", "amount": 20.0},  # dup of CSV e2!
        ]),
    })
    verify = """python3 -c '
import json
d = json.load(open("summary.json"))
assert d["valid_unique_events"] == 5, d
assert d["skipped_malformed"] == 2, d
assert d["skipped_duplicates"] == 2, d
assert round(d["by_utc_date"]["2026-06-01"], 2) == 20.0, d
assert round(d["by_utc_date"]["2026-06-02"], 2) == 28.25, d
assert round(d["by_user"]["alice"], 2) == 25.75, d
assert round(d["by_user"]["bob"], 2) == 22.5, d
print("OK")
'"""
    return (
        "Read `data/events.csv` and `data/extra.json`. Deduplicate by `id` (keeping first valid occurrence across CSV then JSON), skip malformed timestamps or non-numeric amounts (count them), convert timestamps to UTC date (`YYYY-MM-DD`), and write `summary.json` with keys: `valid_unique_events`, `skipped_malformed`, `skipped_duplicates`, `by_utc_date` (dict of date->sum rounded to 2 decimals), `by_user` (dict of user->sum rounded to 2 decimals).",
        verify,
    )


TASKS: list[tuple[str, Callable[[Path], tuple[str, str]]]] = [
    ("01_multi_file_scheduler", setup_task1),
    ("02_surgical_500L_orderbook", setup_task2),
    ("03_noisy_log_forensics", setup_task3),
    ("04_algo_100k_perf", setup_task4),
    ("05_multifile_async_refactor", setup_task5),
    ("06_concurrency_deadlock", setup_task6),
    ("07_binary_wire_protocol", setup_task7),
    ("08_messy_data_tz_clean", setup_task8),
]


def run_one(harness: str, task_name: str, setup_fn: Callable[[Path], tuple[str, str]], timeout_s: int = 180) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix=f"bench_{harness}_{task_name}_"))
    try:
        prompt, verify_cmd = setup_fn(tmp)
        t0 = time.perf_counter()
        env = os.environ.copy()
        env["LOCAL_API_KEY"] = "none"
        if harness == "pi":
            cmd = ["pi", "--print", "--no-session", prompt]
        elif harness == "freehand":
            cmd = [
                "freehand",
                "--provider", "openai-chat",
                "--api-base", "http://127.0.0.1:30000/v1",
                "--model", "qwen4-35b-a3b-uncensored-deccp",
                "--api-key-env", "LOCAL_API_KEY",
                "--effort", "high",
                "-p", prompt,
            ]
        else:
            raise ValueError(harness)

        timed_out = False
        try:
            proc = subprocess.run(
                cmd, cwd=str(tmp), env=env, capture_output=True, text=True, timeout=timeout_s
            )
            rc = proc.returncode
            out_tail = (proc.stdout + "\n" + proc.stderr)[-400:]
        except subprocess.TimeoutExpired:
            timed_out = True
            rc = -1
            out_tail = "TIMEOUT"

        elapsed = time.perf_counter() - t0
        # Run automated verification
        v = subprocess.run(verify_cmd, cwd=str(tmp), shell=True, capture_output=True, text=True, timeout=30)
        passed = (v.returncode == 0)
        res = {
            "harness": harness,
            "task": task_name,
            "passed": passed,
            "timed_out": timed_out,
            "agent_rc": rc,
            "elapsed_s": round(elapsed, 2),
            "verify_err": "" if passed else (v.stdout + v.stderr)[-300:],
        }
        status = "PASS" if passed else ("TIMEOUT" if timed_out else "FAIL")
        print(f"[{harness:8s}] {task_name:28s} | {status:7s} | {elapsed:5.1f}s", flush=True)
        return res
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    jobs = [(h, name, fn) for h in ("pi", "freehand") for name, fn in TASKS]
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, h, name, fn) for h, name, fn in jobs]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())

    results.sort(key=lambda r: (r["harness"], r["task"]))
    print("\n=== SUMMARY: pi-agent vs FreeHand on Qwen4-35B-A3B ===")
    summary = {}
    for h in ("pi", "freehand"):
        sub = [r for r in results if r["harness"] == h]
        n_pass = sum(r["passed"] for r in sub)
        avg_t = sum(r["elapsed_s"] for r in sub) / len(sub)
        summary[h] = {"passed": n_pass, "total": len(sub), "pass_rate": round(100 * n_pass / len(sub), 1), "avg_sec": round(avg_t, 2)}
        print(f"  {h:8s}: {n_pass}/{len(sub)} ({summary[h]['pass_rate']}%) | avg {avg_t:.1f}s/task")

    out_path = Path("/opt/llms/qwen4-work/bench_freehand_vs_pi.json")
    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
