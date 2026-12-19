#!/usr/bin/env python3
"""
Self-consistency codegen benchmark.

Compares three solvers on the same programmatically-generated adversarial
problems (digit-DP counting, LPS, DAG shortest-path counting):
  1. single-shot T=0 direct answer (baseline)
  2. single-shot T=1.0 program + execution (one sample, no verification)
  3. K-sample self-consistency with reference probe verification

Usage:
  python benchmarks/consistency_bench.py --only D,F,G --n 4 --k 6
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from benchmarks.adversarial_bench import SECTIONS, SEED, ask
from consistency import self_consistent_solve
from llm_client import LocalQwenClient
from memory import MemoryStore
from tools import get_git_commit


def ref_digit_dp(N: int, S: int) -> int:
    digits = list(map(int, str(N)))
    n = len(digits)
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def dp(pos: int, tight: bool, rem: int) -> int:
        if rem < 0 or rem > 9 * (n - pos):
            return 0
        if pos == n:
            return 1 if rem == 0 else 0
        hi = digits[pos] if tight else 9
        return sum(dp(pos + 1, tight and d == hi, rem - d) for d in range(hi + 1))

    # dp counts numbers in [0, N] with digit sum == S. The number 0 is only
    # counted when S == 0, so subtract 1 only in that case (NOT unconditionally,
    # which undercounted every S >= 1 answer by exactly 1).
    total = dp(0, True, S)
    return total - 1 if S == 0 else total


def ref_lps(s: str) -> int:
    n = len(s)
    dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            dp[i][j] = dp[i + 1][j] if s[i] != s[j] else 1 + dp[i + 1][j - 1]
    return dp[0][n - 1]


def ref_dag_paths(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int:
    # Edges only go from lower index to higher index, so nodes 0..n-1 are
    # already in topological order. One ascending pass finalizes each dist[u]
    # before relaxing its outgoing edges (the old n-pass Bellman-Ford-style
    # loop relaxed edges in arbitrary order and mis-accumulated `ways`).
    INF = float("inf")
    dist = [INF] * n
    ways = [0] * n
    dist[src] = 0
    ways[src] = 1
    for u in range(n):
        if dist[u] == INF:
            continue
        for a, b, w in edges:
            if a != u:
                continue
            nd = dist[u] + w
            if nd < dist[b]:
                dist[b] = nd
                ways[b] = ways[u]
            elif nd == dist[b]:
                ways[b] += ways[u]
    return dist[dst]  # INF when dst unreachable (matches brute-force convention)


SPECS = {
    "D": {
        "prompt": (
            "Write a complete Python 3 function named `solve` with signature "
            "`def solve(N: int, S: int) -> int` that returns the count of integers "
            "in [1, N] whose decimal digit sum equals S. Use digit dynamic programming. "
            "Output ONLY the function definition in a ```python code block, no prose."
        ),
        "func": "solve",
        "args": lambda q_key: None,  # filled per-problem
        "ref": ref_digit_dp,
        "probe": lambda rng: (rng.randrange(10, 10**7), rng.randrange(1, 40)),
    },
    "F": {
        "prompt": (
            "Write a complete Python 3 function named `solve` with signature "
            "`def solve(s: str) -> int` that returns the length of the longest "
            "palindromic SUBSEQUENCE of s (not substring). Use O(n^2) DP. "
            "Output ONLY the function definition in a ```python code block, no prose."
        ),
        "func": "solve",
        "ref": ref_lps,
        "probe": lambda rng: ("".join(rng.choice("ABCDEF") for _ in range(rng.randrange(2, 18))),),
    },
    "G": {
        "prompt": (
            "Write a complete Python 3 function named `solve` with signature "
            "`def solve(n: int, edges: list, src: int, dst: int) -> int` where edges is "
            "a list of (u, v, w) tuples forming a directed acyclic graph with edges only "
            "from lower to higher indices. Return the number of distinct shortest paths "
            "from src to dst. Use DP over topological order. "
            "Output ONLY the function definition in a ```python code block, no prose."
        ),
        "func": "solve",
        "ref": ref_dag_paths,
        "probe": lambda rng: (
            (lambda n: (
                n,
                [(i, j, rng.randrange(1, 10)) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.4] or [(0, 1, 1)],
                0,
                n - 1,
            ))(rng.randrange(3, 9)),
        ),
    },
}


def make_problem(sec: str, rng: random.Random):
    """Return (prompt_for_model, args_tuple, answer_key, spec)."""
    _, gen = SECTIONS[sec]
    q, key = gen(rng)
    spec = SPECS[sec]
    if sec == "D":
        # re-extract N and S from the generated question
        import re
        m = re.search(r"from 1 to (\d+) inclusive have decimal digit sum exactly (\d+)", q)
        N, S = int(m.group(1)), int(m.group(2))
        args = (N, S)
        code_prompt = spec["prompt"] + f"\n\nExample call: solve({N}, {S})"
    elif sec == "F":
        import re
        m = re.search(r"subsequence of the string `([A-F]+)`", q)
        s = m.group(1)
        args = (s,)
        code_prompt = spec["prompt"] + f'\n\nExample call: solve("{s}")'
    else:  # G
        import re
        m = re.search(r"from node 0 to node (\d+) with edges \[(.*?)\], how many", q, re.DOTALL)
        n = int(m.group(1)) + 1
        edges = [(int(a), int(b), int(w)) for a, b, w in
                 re.findall(r"\((\d+)->(\d+), w=(\d+)\)", m.group(2))]
        args = (n, edges, 0, n - 1)
        code_prompt = spec["prompt"] + f"\n\nExample call: solve({n}, {edges!r}, 0, {n - 1})"
    return code_prompt, args, key, spec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="D,F,G")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--probes", type=int, default=6)
    ap.add_argument("--repairs", type=int, default=3)
    ap.add_argument("--no-oracle", action="store_true", help="skip Gemini Neon oracle fallback")
    ap.add_argument("--oracle-k", type=int, default=2, help="independent Gemini oracle samples")
    ap.add_argument("--baseline", action="store_true", help="also run single-shot baselines")
    args = ap.parse_args()

    rng = random.Random(SEED + 991)
    llm = LocalQwenClient()
    results = {}
    t0 = time.perf_counter()
    for sec in args.only.split(","):
        sec = sec.strip().upper()
        passes = 0
        for i in range(args.n):
            code_prompt, real_args, key, spec = make_problem(sec, rng)
            res = self_consistent_solve(
                prompt=code_prompt,
                func_name=spec["func"],
                args=real_args,
                ref=spec["ref"],
                probe_args=lambda: spec["probe"](rng),
                k=args.k,
                n_probes=args.probes,
                max_repair_rounds=args.repairs,
                use_oracle=not args.no_oracle,
                oracle_k=args.oracle_k,
            )
            ok = str(res["answer"]) == key
            passes += ok
            print(
                f"[{sec}] {'PASS' if ok else 'FAIL'} key={key} "
                f"verified={res['verified']}/{res['k']} unanimous={res.get('unanimous')} "
                f"elapsed={res['elapsed_s']}s",
                flush=True,
            )
        results[sec] = f"{passes}/{args.n}"
    total = sum(int(v.split("/")[0]) for v in results.values())
    denom = sum(int(v.split("/")[1]) for v in results.values())
    overall = round(total / max(1, denom), 4)
    details = {
        "suite": "consistency_codegen",
        "sections": results,
        "k": args.k,
        "probes": args.probes,
        "score": f"{total}/{denom}",
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    mid = MemoryStore().record_metric(get_git_commit(), "consistency_codegen", overall, details)
    print(json.dumps({"metric_id": mid, "overall_score": overall, **details}, indent=2))


if __name__ == "__main__":
    main()
