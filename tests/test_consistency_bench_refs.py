"""Regression tests: consistency_bench reference solvers must match brute force.

Guards against off-by-one bugs in the grading references (ref_digit_dp, ref_lps,
ref_dag_paths) that would falsely reject every correct model program.
"""
import random

from benchmarks.consistency_bench import ref_digit_dp, ref_lps, ref_dag_paths


def _brute_digit_dp(N: int, S: int) -> int:
    return sum(1 for x in range(1, N + 1) if sum(map(int, str(x))) == S)


def _brute_lps(s: str) -> int:
    n = len(s)
    dp = [[0] * n for _ in range(n)]
    for i in range(n - 1, -1, -1):
        dp[i][i] = 1
        for j in range(i + 1, n):
            dp[i][j] = dp[i + 1][j] if s[i] != s[j] else 1 + dp[i + 1][j - 1]
    return dp[0][n - 1]


def _brute_dag_paths(n, edges, src, dst):
    adj = {i: [] for i in range(n)}
    for u, v, w in edges:
        adj[u].append((v, w))
    best = [float("inf")]

    def dfs(u, d):
        if u == dst:
            best[0] = min(best[0], d)
            return
        for v, w in adj[u]:
            dfs(v, d + w)

    dfs(src, 0)
    return best[0]


def test_ref_digit_dp_matches_brute_force():
    rng = random.Random(123)
    for _ in range(80):
        N = rng.randrange(1, 20000)
        S = rng.randrange(1, 40)
        assert ref_digit_dp(N, S) == _brute_digit_dp(N, S), (N, S)


def test_ref_digit_dp_zero_sum():
    # S == 0: only the number 0 has digit sum 0, and it is excluded from [1, N]
    assert ref_digit_dp(100, 0) == 0
    assert ref_digit_dp(1, 0) == 0


def test_ref_lps_matches_brute_force():
    rng = random.Random(456)
    for _ in range(80):
        s = "".join(rng.choice("ABCDEF") for _ in range(rng.randrange(2, 14)))
        assert ref_lps(s) == _brute_lps(s), s


def test_ref_dag_paths_matches_brute_force():
    rng = random.Random(789)
    for _ in range(80):
        n = rng.randrange(3, 8)
        edges = [
            (i, j, rng.randrange(1, 9))
            for i in range(n)
            for j in range(i + 1, n)
            if rng.random() < 0.5
        ] or [(0, 1, 1)]
        assert ref_dag_paths(n, edges, 0, n - 1) == _brute_dag_paths(n, edges, 0, n - 1)