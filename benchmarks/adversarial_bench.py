#!/usr/bin/env python3
"""
AUTONOMA Adversarial Capability Benchmark.

Unlike self_bench.py (saturated at 1.0), every problem here is generated
programmatically from a fixed RNG seed with answer keys computed in Python,
so there are zero hand-computed answer-key bugs. Problems probe:

  A. Exact big-integer arithmetic (15-18 digit products, modular exponentiation)
  B. Multi-constraint CRT systems (4 moduli)
  C. Digit-DP counting (numbers in [1,N] with digit sum == S / no repeated digits)
  D. String algorithms (run-length decode, longest palindromic subsequence length)
  E. Graph counting (number of distinct shortest paths in a DAG)
  F. Multi-hop generated word problems (chains of arithmetic dependencies)
  G. Context-degradation probe (needle question buried under ~40K tokens of filler)

Usage:
  python benchmarks/adversarial_bench.py            # run all sections
  python benchmarks/adversarial_bench.py --only A,B # run selected sections
  python benchmarks/adversarial_bench.py --n 5      # problems per section
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm_client import LocalQwenClient
from memory import MemoryStore
from tools import get_git_commit

SEED = 20261205


# ---------------------------------------------------------------- generators
def gen_big_mul(rng: random.Random) -> tuple[str, str]:
    a = rng.randrange(10**14, 10**15)
    b = rng.randrange(10**14, 10**15)
    q = (
        f"Compute the exact product of {a} and {b}. "
        "Do not approximate. End with `ANSWER: <exact integer>`."
    )
    return q, str(a * b)


def gen_mod_pow(rng: random.Random) -> tuple[str, str]:
    p = rng.choice([1000003, 1000033, 999983, 1048576, 2**31 - 1])
    b = rng.randrange(2, p - 1)
    e = rng.randrange(10**9, 10**12)
    q = (
        f"Compute {b}^{e} mod {p} exactly. "
        "Use fast exponentiation reasoning. End with `ANSWER: <integer in [0, p-1]>`."
    )
    return q, str(pow(b, e, p))


def gen_crt(rng: random.Random) -> tuple[str, str]:
    moduli = rng.sample([7, 9, 11, 13, 16, 17, 19, 25, 27, 31], 4)
    M = 1
    for m in moduli:
        M *= m
    x = rng.randrange(0, M)
    residues = [x % m for m in moduli]
    lines = "; ".join(f"x ≡ {r} (mod {m})" for r, m in zip(residues, moduli))
    q = (
        f"Solve the simultaneous congruences: {lines}. "
        f"Give the unique smallest non-negative solution modulo {M}. "
        "End with `ANSWER: <integer>`."
    )
    return q, str(x)


def gen_digit_dp(rng: random.Random) -> tuple[str, str]:
    N = rng.randrange(10**11, 10**13)
    S = rng.randrange(5, 40)
    # count numbers in [1, N] whose decimal digit sum equals S
    def count_with_digit_sum(N: int, S: int) -> int:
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
            total = 0
            for d in range(0, hi + 1):
                total += dp(pos + 1, tight and d == hi, rem - d)
            return total

        # dp counts numbers in [0, N] with digit sum == S. Zero is only
        # counted when S == 0, so subtract 1 only in that case (the old
        # unconditional -1 made every S >= 1 key off by exactly one,
        # forcing consistency_codegen section D to score 0).
        total = dp(0, True, S)
        return total - 1 if S == 0 else total

    q = (
        f"How many integers from 1 to {N} inclusive have decimal digit sum exactly {S}? "
        "End with `ANSWER: <integer>`."
    )
    return q, str(count_with_digit_sum(N, S))


def gen_rle(rng: random.Random) -> tuple[str, str]:
    parts = []
    decoded = []
    for _ in range(rng.randrange(6, 12)):
        ch = rng.choice("abcdefgh")
        run = rng.randrange(1, 9)
        parts.append(f"{run}{ch}")
        decoded.append(ch * run)
    s = "".join(parts)
    q = (
        f"Decode the run-length encoding `{s}` (each pair is <count><character>, "
        "e.g. `3a` means `aaa`). Output the fully decoded string with no spaces. "
        "End with `ANSWER: <decoded string>`."
    )
    return q, "".join(decoded)


def gen_lps(rng: random.Random) -> tuple[str, str]:
    n = rng.randrange(12, 25)
    s = "".join(rng.choice("ABCDEF") for _ in range(n))

    def lps_len(s: str) -> int:
        n = len(s)
        dp = [[0] * n for _ in range(n)]
        for i in range(n - 1, -1, -1):
            dp[i][i] = 1
            for j in range(i + 1, n):
                dp[i][j] = dp[i + 1][j] if s[i] != s[j] else 1 + dp[i + 1][j - 1] if s[i] == s[j] else dp[i + 1][j]
        return dp[0][n - 1]

    # standard O(n^2) DP
    def lps(s: str) -> int:
        n = len(s)
        dp = [[0] * (n + 1) for _ in range(n + 1)]
        for i in range(n - 1, -1, -1):
            for j in range(i + 1, n):
                dp[i][j] = dp[i + 1][j] if s[i] != s[j] else 1 + dp[i + 1][j - 1]
                dp[i][j] = max(dp[i][j], dp[i][j + 1]) if False else dp[i][j]
            dp[i][i] = 1
        best = 0
        for i in range(n):
            best = max(best, dp[0][i])
        return best

    q = (
        f"What is the length of the longest palindromic subsequence of the string "
        f"`{s}`? (Subsequence, not substring.) End with `ANSWER: <integer>`."
    )
    return q, str(lps(s))


def gen_shortest_paths(rng: random.Random) -> tuple[str, str]:
    n = rng.randrange(8, 14)
    # random DAG: edges only i -> j with j > i
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < 0.35:
                edges.append((i, j, rng.randrange(1, 10)))
    if not edges:
        edges.append((0, 1, 1))
    src, dst = 0, n - 1

    def count_shortest_paths(n, edges, src, dst):
        INF = float("inf")
        dist = [INF] * n
        ways = [0] * n
        dist[src] = 0
        ways[src] = 1
        for _ in range(n):
            for u, v, w in edges:
                if dist[u] + w < dist[v]:
                    dist[v] = dist[u] + w
                    ways[v] = ways[u]
                elif dist[u] + w == dist[v]:
                    ways[v] += ways[u]
        return dist[dst], ways[dst]

    d, w = count_shortest_paths(n, edges, src, dst)
    edge_str = ", ".join(f"({u}->{v}, w={wt})" for u, v, wt in edges)
    q = (
        f"In the directed weighted DAG from node 0 to node {n - 1} with edges "
        f"[{edge_str}], how many distinct shortest paths exist from 0 to {n - 1}? "
        "End with `ANSWER: <integer>`."
    )
    return q, str(w)


def gen_multihop(rng: random.Random) -> tuple[str, str]:
    a = rng.randrange(120, 900)
    b = rng.randrange(120, 900)
    c = rng.randrange(11, 60)
    d = rng.randrange(11, 60)
    total = a + b
    pa = round(100 * a / total)
    tax = rng.choice([7, 13, 19])
    after_tax = total * (100 + tax) // 100
    split = after_tax * pa // 100
    final = split // c
    q = (
        f"A worker earns {a} USD/day on job A and {b} USD/day on job B. "
        f"The combined daily pay is taxed at {tax}%. The after-tax amount is split "
        f"in proportion to days worked ({pa}% to job A). The job-A share is divided "
        f"equally among {c} identical tasks. How many USD does one task yield? "
        "End with `ANSWER: <integer>`."
    )
    return q, str(final)


def gen_context_needle(filler_tokens: int = 40000) -> tuple[str, str]:
    rng = random.Random(SEED + 777)
    secret = rng.randrange(100000, 999999)
    filler_lines = []
    for i in range(filler_tokens // 12):
        x, y = rng.randrange(1000, 9999), rng.randrange(1000, 9999)
        filler_lines.append(
            f"Ledger row {i}: account {rng.choice(['alpha','beta','gamma','delta'])} "
            f"transferred {x} units to account {rng.choice(['epsilon','zeta','eta'])} "
            f"with fee {x % 7} and balance {x + y}."
        )
    filler = "\n".join(filler_lines)
    q = (
        "Below is a long ledger dump. At the very end, answer the question.\n\n"
        f"{filler}\n\n"
        f"QUESTION: In the ledger, the special account 'VAULT-{secret}' holds exactly "
        f"{secret} units. What is the exact balance of account VAULT-{secret}? "
        "End with `ANSWER: <integer>`."
    )
    return q, str(secret)


SECTIONS = {
    "A": ("big-integer exact multiplication", gen_big_mul),
    "B": ("modular exponentiation", gen_mod_pow),
    "C": ("4-modulus CRT system", gen_crt),
    "D": ("digit-DP counting", gen_digit_dp),
    "E": ("run-length decoding", gen_rle),
    "F": ("longest palindromic subsequence", gen_lps),
    "G": ("shortest-path counting in DAG", gen_shortest_paths),
    "H": ("multi-hop word arithmetic", gen_multihop),
    "N": ("40K-token context needle", gen_context_needle),
}


def ask(llm: LocalQwenClient, prompt: str, thinking: bool) -> str:
    r = llm.chat(
        [{"role": "user", "content": prompt}],
        max_tokens=2048,
        temperature=0.0,
        enable_thinking=thinking,
    )
    m = re.search(r"ANSWER:\s*([^\n]+)", r["content"], re.I)
    return (m.group(1).strip() if m else r["content"][-120:].strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="A,B,C,D,E,F,G,H")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--no-think", action="store_true")
    args = ap.parse_args()

    rng = random.Random(SEED)
    llm = LocalQwenClient()
    results = {}
    t0 = time.perf_counter()
    for sec in args.only.split(","):
        sec = sec.strip().upper()
        name, gen = SECTIONS[sec]
        passes = 0
        for _ in range(args.n):
            q, key = gen(rng)
            got = ask(llm, q, thinking=not args.no_think)
            ok = got.replace(" ", "") == key
            passes += ok
            print(f"[{sec}] {'PASS' if ok else 'FAIL'} key={key} got={got[:60]!r}", flush=True)
        results[sec] = f"{passes}/{args.n}"
    total = sum(int(v.split("/")[0]) for v in results.values())
    denom = sum(int(v.split("/")[1]) for v in results.values())
    overall = round(total / max(1, denom), 4)
    details = {
        "suite": "adversarial",
        "sections": results,
        "score": f"{total}/{denom}",
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    mid = MemoryStore().record_metric(get_git_commit(), "adversarial", overall, details)
    print(json.dumps({"metric_id": mid, "overall_score": overall, **details}, indent=2))


if __name__ == "__main__":
    main()
