"""Regression tests for consistency.py harness upgrades."""
import inspect

from consistency import run_code, self_consistent_solve


def test_run_code_signature_truncation():
    """A function defined with fewer required args than supplied must still run
    (args truncated to the required prefix) instead of raising TypeError."""
    code = "def solve(n, edges):\n    return sum(w for _, _, w in edges)\n"
    ok, val, err = run_code(code, "solve", (5, [(0, 1, 2), (1, 2, 3)], 0, 4))
    assert ok, err
    assert val == 5


def test_run_code_exact_signature_unaffected():
    code = "def solve(a, b):\n    return a + b\n"
    ok, val, err = run_code(code, "solve", (2, 3))
    assert ok and val == 5


def test_run_code_default_args_not_truncated():
    code = "def solve(a, b=10):\n    return a + b\n"
    ok, val, err = run_code(code, "solve", (2, 3))
    assert ok and val == 5  # b=3 passed positionally, not truncated to a


def test_oracle_k_parameter_exists():
    sig = inspect.signature(self_consistent_solve)
    assert "oracle_k" in sig.parameters
    assert sig.parameters["oracle_k"].default >= 1
