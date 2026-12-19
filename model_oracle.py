"""Executable Out-of-Sample Forecasting Model Oracle (`model_oracle.py`).

Forces genuine, generalizable algorithmic discovery instead of manual 5-minute gambling:
  1. Minds submit self-contained pure-Python forecasting models defining:
       `def predict(obs: dict, history: list[dict]) -> tuple[float, float]`
  2. Static AST validation + isolated subprocess execution (zero network, zero disk I/O,
     strict CPU/wall timeout, pure math/numpy/scipy allowlist).
  3. Walk-forward out-of-sample gate on the most recent 35% of `state/archive/stream_settlements.jsonl`
     (passing strictly past history `ts_settle <= row.ts_open`, zero leakage).
     Passing backtest earns ZERO credits — it is strictly a quality gate.
  4. Credits and Stream Model Crowns (+5.0 cr bounty) are awarded ONLY on LIVE UNSEEN FUTURE ticks
     evaluated by the host after submission (`predict()` runs at `t0` before `t1` exists).
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

from stream_oracle import gaussian_nll

MAX_MODEL_CODE_BYTES = 24_576
MODEL_EXEC_TIMEOUT_SEC = 4.0

ALLOWED_IMPORTS: frozenset[str] = frozenset({
    "math",
    "statistics",
    "collections",
    "itertools",
    "functools",
    "bisect",
    "heapq",
    "decimal",
    "fractions",
    "random",
    "typing",
    "dataclasses",
    "numpy",
    "scipy",
})

FORBIDDEN_NAMES: frozenset[str] = frozenset({
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
    "os",
    "sys",
    "subprocess",
    "socket",
    "urllib",
    "http",
    "requests",
    "pathlib",
    "sqlite3",
    "shutil",
    "ctypes",
    "importlib",
    "builtins",
    "__builtins__",
    "__loader__",
    "__spec__",
})

FORBIDDEN_ATTRS: frozenset[str] = frozenset({
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__globals__",
    "__code__",
    "__builtins__",
    "__import__",
    "__class__",
})


def code_sha256(code: str) -> str:
    return hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]


def validate_model_code(code: str) -> tuple[bool, str]:
    """Statically validate an executable forecasting model via Python AST."""
    if not isinstance(code, str) or not code.strip():
        return False, "Model code is empty."
    raw_bytes = code.encode("utf-8", errors="ignore")
    if len(raw_bytes) > MAX_MODEL_CODE_BYTES:
        return False, f"Model code exceeds {MAX_MODEL_CODE_BYTES} bytes ({len(raw_bytes)}B)."
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError at line {e.lineno}: {e.msg}"

    has_predict = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "predict":
            has_predict = True
            if len(node.args.args) < 2 and node.args.vararg is None:
                return False, "`predict(obs, history)` must accept at least 2 positional arguments."
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in ALLOWED_IMPORTS:
                    return False, f"Forbidden import {alias.name!r}; allowed: {sorted(ALLOWED_IMPORTS)}"
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                return False, "Relative imports are forbidden."
            top = (node.module or "").split(".", 1)[0]
            if top not in ALLOWED_IMPORTS:
                return False, f"Forbidden import from {node.module!r}; allowed: {sorted(ALLOWED_IMPORTS)}"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return False, f"Forbidden identifier {node.id!r} in model code."
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            return False, f"Forbidden attribute access {node.attr!r} in model code."

    if not has_predict:
        return False, "Model must define `def predict(obs: dict, history: list[dict]) -> tuple[float, float]`."
    return True, "ok"


_RUNNER_SCRIPT = r"""
import builtins, json, math, resource, sys

try:
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
except Exception:
    pass

ALLOWED = {
    "math", "statistics", "collections", "itertools", "functools",
    "bisect", "heapq", "decimal", "fractions", "random", "typing",
    "dataclasses", "numpy", "scipy",
}

_orig_import = builtins.__import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    top = (name or "").split(".", 1)[0]
    if level != 0 or top not in ALLOWED:
        raise ImportError(f"Blocked import: {name}")
    return _orig_import(name, globals, locals, fromlist, level)

SAFE_BUILTINS = {
    k: getattr(builtins, k)
    for k in (
        "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "filter",
        "float", "frozenset", "int", "isinstance", "issubclass", "len", "list",
        "map", "max", "min", "next", "pow", "range", "reversed", "round", "set",
        "slice", "sorted", "str", "sum", "tuple", "zip", "None", "True", "False",
        "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError",
        "Exception", "RuntimeError",
    )
    if hasattr(builtins, k)
}
SAFE_BUILTINS["__import__"] = _safe_import

payload = json.loads(sys.stdin.read())
code = payload["code"]
cases = payload["cases"]

ns = {"__builtins__": SAFE_BUILTINS, "__name__": "__ichor_model__"}
try:
    exec(compile(code, "<model>", "exec"), ns, ns)
except Exception as e:
    print(json.dumps({"ok": False, "error": f"Load error: {type(e).__name__}: {e}"}))
    sys.exit(0)

fn = ns.get("predict")
if not callable(fn):
    print(json.dumps({"ok": False, "error": "Model does not define callable `predict`."}))
    sys.exit(0)

results = []
for case in cases:
    try:
        out = fn(case["obs"], case["history"])
        if isinstance(out, dict):
            mu = float(out["mu"])
            sigma = float(out["sigma"])
        else:
            mu, sigma = float(out[0]), float(out[1])
        if not (math.isfinite(mu) and math.isfinite(sigma)) or sigma <= 1e-4:
            results.append({"ok": False, "error": f"Non-finite or invalid (mu={mu}, sigma={sigma})"})
        else:
            results.append({"ok": True, "mu": mu, "sigma": sigma})
    except Exception as e:
        results.append({"ok": False, "error": f"{type(e).__name__}: {e}"})

print(json.dumps({"ok": True, "results": results}))
"""


def run_model_predict_batch(
    code: str,
    cases: list[dict[str, Any]],
    *,
    timeout_s: float = MODEL_EXEC_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute `predict(obs, history)` for a batch of cases inside a restricted isolated Python subprocess."""
    ok_ast, msg = validate_model_code(code)
    if not ok_ast:
        return {"ok": False, "error": msg, "results": []}

    payload = json.dumps({"code": code, "cases": cases}, ensure_ascii=False)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            timeout=max(1.0, float(timeout_s)),
            env={
                "PATH": "/usr/bin:/bin",
                "PYTHONNOUSERSITE": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Model execution timed out after {timeout_s:.1f}s.", "results": []}
    except Exception as e:
        return {"ok": False, "error": f"Runner failed: {type(e).__name__}: {e}", "results": []}

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
        return {"ok": False, "error": f"Runner exit={proc.returncode}: {err_tail}", "results": []}
    try:
        out = json.loads(proc.stdout.strip())
        if not isinstance(out, dict):
            return {"ok": False, "error": "Malformed runner JSON output.", "results": []}
        return out
    except Exception as e:
        return {"ok": False, "error": f"Bad runner JSON: {type(e).__name__}: {e}", "results": []}


def load_archive_settlements(
    archive_dir: Path,
    *,
    stream: str,
    target_filter: str = "",
    max_rows: int = 500,
) -> list[dict[str, Any]]:
    """Load chronologically sorted settled stream records from `state/archive/stream_settlements.jsonl`."""
    fp = Path(archive_dir) / "stream_settlements.jsonl"
    if not fp.exists():
        return []
    st = (stream or "").strip().lower()
    tf = (target_filter or "").strip().lower()
    rows: list[dict[str, Any]] = []
    for ln in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if str(obj.get("stream") or "").strip().lower() != st:
            continue
        tg = str(obj.get("target") or "").strip().lower()
        if tf and tf not in tg:
            continue
        if obj.get("realized_y") is None or obj.get("base_sigma") is None:
            continue
        if float(obj.get("base_sigma") or 0.0) <= 1e-4:
            continue
        rows.append(obj)
    rows.sort(key=lambda r: (float(r.get("ts_open") or 0.0), int(r.get("id") or 0)))
    return rows[-int(max_rows):]


def evaluate_model_walkforward(
    code: str,
    *,
    stream: str,
    archive_dir: Path,
    target_filter: str = "",
    holdout_frac: float = 0.35,
    max_eval_rows: int = 40,
) -> dict[str, Any]:
    """Strict zero-leakage walk-forward backtest on the most recent archive tail.

    For each holdout row `r`, passes ONLY strictly earlier settled rows (`ts_settle <= r.ts_open`).
    Per-row `delta_nll` is Winsorized to `[-4.0, +4.0]` nats so single tail outliers cannot hijack gating.
    """
    ok_ast, msg = validate_model_code(code)
    if not ok_ast:
        return {"ok": False, "error": msg, "evaluated": 0}

    rows = load_archive_settlements(archive_dir, stream=stream, target_filter=target_filter, max_rows=500)
    if len(rows) < 5:
        # Smoke test on synthetic obs so minds can register models on brand-new streams
        smoke_obs = {
            "stream": stream,
            "target": target_filter or f"{stream}:sample",
            "obs_t0": 10.0,
            "horizon_min": 30.0,
            "base_mu": 0.0 if stream in ("crypto_vol", "poly_move") else 10.0,
            "base_sigma": 30.0 if stream in ("crypto_vol", "poly_move") else 1.0,
            "ts_open": 1_800_000_000.0,
        }
        res = run_model_predict_batch(code, [{"obs": smoke_obs, "history": rows}])
        if not res.get("ok") or not res.get("results") or not res["results"][0].get("ok"):
            err = res.get("error") or (res.get("results", [{}])[0].get("error") if res.get("results") else "smoke failed")
            return {"ok": False, "error": f"Smoke test failed: {err}", "evaluated": 0}
        return {
            "ok": True,
            "evaluated": 0,
            "mean_delta_nll": 0.0,
            "win_rate": 0.0,
            "errors": 0,
            "note": f"Smoke test passed ({len(rows)} archive rows < 5 minimum for walk-forward gate; will score live out-of-sample).",
        }

    n_hold = min(max_eval_rows, max(5, int(round(len(rows) * float(holdout_frac)))))
    holdout = rows[-n_hold:]
    cases: list[dict[str, Any]] = []
    for r in holdout:
        t_open = float(r.get("ts_open") or 0.0)
        past = [
            {
                "ts_open": float(h.get("ts_open") or 0.0),
                "ts_settle": float(h.get("ts_settle") or 0.0),
                "stream": str(h.get("stream") or ""),
                "target": str(h.get("target") or ""),
                "horizon_min": float(h.get("horizon_min") or 30.0),
                "obs_t0": float(h.get("obs_t0") or 0.0),
                "obs_t1": float(h.get("obs_t1") or 0.0),
                "realized_y": float(h.get("realized_y") or 0.0),
                "base_mu": float(h.get("base_mu") or 0.0),
                "base_sigma": float(h.get("base_sigma") or 1.0),
            }
            for h in rows
            if float(h.get("ts_settle") or 0.0) <= t_open
        ][-120:]
        cases.append({
            "obs": {
                "stream": str(r.get("stream") or stream),
                "target": str(r.get("target") or ""),
                "obs_t0": float(r.get("obs_t0") or 0.0),
                "horizon_min": float(r.get("horizon_min") or 30.0),
                "base_mu": float(r.get("base_mu") or 0.0),
                "base_sigma": float(r.get("base_sigma") or 1.0),
                "ts_open": t_open,
            },
            "history": past,
        })

    batch = run_model_predict_batch(code, cases, timeout_s=max(MODEL_EXEC_TIMEOUT_SEC, 6.0))
    if not batch.get("ok"):
        return {"ok": False, "error": str(batch.get("error") or "Batch execution failed"), "evaluated": 0}

    deltas: list[float] = []
    wins = 0
    errors = 0
    sample_err = ""
    for r, pred in zip(holdout, batch.get("results") or []):
        if not pred.get("ok"):
            errors += 1
            if not sample_err:
                sample_err = str(pred.get("error") or "prediction error")
            deltas.append(-4.0)
            continue
        y = float(r["realized_y"])
        m_nll = gaussian_nll(y, float(pred["mu"]), float(pred["sigma"]))
        b_nll = gaussian_nll(y, float(r["base_mu"]), float(r["base_sigma"]))
        d_raw = b_nll - m_nll
        d_clip = max(-4.0, min(4.0, d_raw))
        deltas.append(d_clip)
        if d_clip > 0.0:
            wins += 1

    mean_d = sum(deltas) / max(1, len(deltas))
    return {
        "ok": True,
        "evaluated": len(deltas),
        "mean_delta_nll": round(mean_d, 4),
        "win_rate": round(wins / max(1, len(deltas)), 3),
        "errors": errors,
        "sample_error": sample_err,
    }
