"""Self-consistency codegen solver.

Hypothesis: Qwen4-35B writes correct DP/recurrence code only ~30-60% of the
time on a single sample. By sampling K independent programs at high temperature
and keeping only programs that agree with a harness-side reference solver on
randomized probe inputs, we filter out wrong recurrences and raise the effective
pass rate toward ~1 - (1-p)^K.

Usage:
    from consistency import self_consistent_solve
    result = self_consistent_solve(
        prompt="Write a Python function solve(N: int, S: int) -> int ...",
        func_name="solve",
        args=(N, S),
        ref=lambda N, S: reference_digit_dp(N, S),
        probe_args=lambda: (rng.randrange(2, 10**6), rng.randrange(1, 30)),
        k=6,
    )
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import subprocess
import sys
import time
from typing import Any, Callable

from llm_client import LocalQwenClient

_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)


def extract_python(text: str) -> str:
    """Extract the first fenced python code block, or fall back to whole text."""
    m = _CODE_BLOCK_RE.search(text)
    if m:
        return m.group(1).strip()
    # fall back: strip leading/trailing prose lines that aren't valid python
    return text.strip()


def run_code(code: str, func_name: str, args: tuple, timeout_s: float = 10.0) -> tuple[bool, Any, str]:
    """Exec code in a subprocess; call func_name(*args). Returns (ok, value, err)."""
    wrapper = (
        "import sys, json, inspect\n"
        f"code = {code!r}\n"
        "ns = {}\n"
        "exec(code, ns)\n"
        f"fn = ns[{func_name!r}]\n"
        "args = json.loads(sys.argv[1])\n"
        "try:\n"
        "    sig = inspect.signature(fn)\n"
        "    params = [p for p in sig.parameters.values()\n"
        "              if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)]\n"
        "    n_req = sum(1 for p in params if p.default is inspect.Parameter.empty)\n"
        "    if len(args) > len(params):\n"
        "        args = tuple(args[:n_req])  # probe verification rejects wrong bindings\n"
        "except Exception:\n"
        "    pass\n"
        "print(json.dumps(fn(*args)))\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", wrapper, json.dumps(args)],
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, None, f"timeout after {timeout_s}s"
    except Exception as e:  # noqa: BLE001
        return False, None, str(e)
    if proc.returncode != 0:
        return False, None, (proc.stderr or proc.stdout)[-400:]
    try:
        return True, json.loads(proc.stdout.strip().splitlines()[-1]), ""
    except Exception as e:  # noqa: BLE001
        return False, None, f"bad output: {proc.stdout[-200:]!r} ({e})"


def _sample_one(llm: LocalQwenClient, prompt: str, temperature: float,
                max_tokens: int, thinking: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        r = llm.chat(
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
            enable_thinking=thinking,
        )
        code = extract_python(r.get("content") or "")
        return {"code": code, "elapsed_s": round(time.perf_counter() - t0, 2), "error": ""}
    except Exception as e:  # noqa: BLE001
        return {"code": "", "elapsed_s": round(time.perf_counter() - t0, 2), "error": str(e)}


def self_consistent_solve(
    prompt: str,
    func_name: str,
    args: tuple,
    ref: Callable[..., Any],
    probe_args: Callable[[], tuple],
    k: int = 6,
    n_probes: int = 6,
    temperature: float = 1.0,
    max_tokens: int = 1500,
    thinking: bool = True,
    max_repair_rounds: int = 3,
    use_oracle: bool = True,
    oracle_k: int = 1,
    base_url: str | None = None,
) -> dict[str, Any]:
    """Sample k programs, verify each against ref on n_probes random inputs,
    then majority-vote the verified programs' answers on the real args."""
    llm = LocalQwenClient(base_url=base_url) if base_url else LocalQwenClient()
    t0 = time.perf_counter()

    # 1. sample k independent programs in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=k) as ex:
        samples = list(ex.map(
            lambda _: _sample_one(llm, prompt, temperature, max_tokens, thinking),
            range(k),
        ))

    # 2. verify each program against the reference on probe inputs
    verified: list[dict[str, Any]] = []
    for i, s in enumerate(samples):
        if not s["code"] or s["error"]:
            s["status"] = "sample_error"
            continue
        ok_all, mismatches = True, []
        for _ in range(n_probes):
            pargs = probe_args()
            ok, val, err = run_code(s["code"], func_name, pargs)
            if not ok:
                ok_all, mismatches = False, mismatches + [f"crash: {err[:120]}"]
                break
            expected = ref(*pargs)
            if val != expected:
                ok_all = False
                mismatches.append(f"probe {pargs}: got {val!r} want {expected!r}")
                break
        s["status"] = "verified" if ok_all else "failed_probe"
        s["mismatches"] = mismatches
        if ok_all:
            verified.append(s)

    # 3. run verified programs on the real args and majority-vote
    answers: list[Any] = []
    for s in verified:
        ok, val, err = run_code(s["code"], func_name, args)
        if ok:
            answers.append(val)
        else:
            s["real_run_error"] = err

    # 4. self-repair escalation: if nothing verified, ask the model to fix
    #    the best-failing program using probe mismatch feedback (up to rounds).
    repair_rounds = 0
    while not answers and repair_rounds < max_repair_rounds:
        repair_rounds += 1
        # pick the program that failed the fewest probes (closest to correct)
        best = min(
            (s for s in samples if s["code"] and not s["error"]),
            key=lambda s: len(s.get("mismatches") or [999]),
            default=None,
        )
        if best is None:
            break
        mismatch_text = "; ".join(best.get("mismatches") or ["(crashed)"])
        repair_prompt = (
            f"{prompt}\n\nYour previous program FAILED verification.\n"
            f"Previous code:\n```python\n{best['code']}\n```\n"
            f"Probe failure: {mismatch_text}\n"
            f"Rewrite the function so it passes ALL probe inputs. "
            f"Output ONLY the corrected function in a ```python code block."
        )
        rep = _sample_one(llm, repair_prompt, temperature, max_tokens, thinking)
        if not rep["code"] or rep["error"]:
            continue
        ok_all, mismatches = True, []
        for _ in range(n_probes):
            pargs = probe_args()
            ok, val, err = run_code(rep["code"], func_name, pargs)
            if not ok:
                ok_all, mismatches = False, [f"crash: {err[:120]}"]
                break
            expected = ref(*pargs)
            if val != expected:
                ok_all, mismatches = False, [f"probe {pargs}: got {val!r} want {expected!r}"]
                break
        if ok_all:
            ok, val, err = run_code(rep["code"], func_name, args)
            if ok:
                answers.append(val)
                verified.append({"code": rep["code"], "status": "repaired"})
                break
        samples.append({"code": rep["code"], "status": "repair_failed",
                        "mismatches": mismatches, "error": rep["error"]})

    # 5. oracle fallback: ask Gemini Neon (via agy) oracle_k independent times
    #    (in parallel), verify each with the probe harness, use the first that
    #    passes. A single Gemini sample can be wrong (off-by-one DP), so
    #    multi-sampling multiplies the chance one sample is correct.
    oracle_used = False
    if not answers and use_oracle:
        oracle_used = True
        oracle_prompt = (
            f"{prompt}\n\nWrite the correct Python 3 function. Output ONLY the "
            f"function definition in a ```python code block, no prose."
        )

        def _one_oracle_sample() -> dict[str, Any]:
            try:
                import subprocess as _sp
                proc = _sp.run(
                    ["agy", "--model", "gemini-4-neon-high", "--output-format", "text",
                     "--disable-slash-commands", "--print-timeout", "120s",
                     f"--print={oracle_prompt}"],
                    capture_output=True, text=True, timeout=140,
                )
                code = extract_python(proc.stdout or "")
            except Exception as e:  # noqa: BLE001
                return {"status": "oracle_error", "error": str(e)[:200], "code": ""}
            if not code:
                return {"status": "oracle_empty", "error": (proc.stderr or "")[:200], "code": ""}
            for _ in range(n_probes):
                pargs = probe_args()
                ok, val, err = run_code(code, func_name, pargs)
                if not ok:
                    return {"status": "oracle_crashed", "error": err[:160], "code": code}
                expected = ref(*pargs)
                if val != expected:
                    return {"status": "oracle_failed_probe",
                            "mismatches": [f"probe {pargs}: got {val!r} want {expected!r}"],
                            "code": code}
            ok, val, err = run_code(code, func_name, args)
            if ok:
                return {"status": "oracle_verified", "answer": val, "code": code}
            return {"status": "oracle_real_run_error", "error": err[:200], "code": code}

        n_oracle = max(1, oracle_k)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_oracle) as ex:
                oracle_results = list(ex.map(lambda _: _one_oracle_sample(), range(n_oracle)))
        except Exception as e:  # noqa: BLE001
            oracle_results = [{"status": "oracle_error", "error": str(e)[:200], "code": ""}]
        for r in oracle_results:
            samples.append({k: v for k, v in r.items() if k != "code"})
            if r["status"] == "oracle_verified":
                answers.append(r["answer"])
                verified.append({"code": r["code"], "status": "oracle_verified"})
                break

    if not answers:
        return {
            "answer": None, "verified": 0, "k": k, "repair_rounds": repair_rounds,
            "oracle_used": oracle_used,
            "samples": [{kk: vv for kk, vv in s.items() if kk != "code"} for s in samples],
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "note": "no program survived probe verification after repair+oracle",
        }

    # majority vote
    from collections import Counter
    counts = Counter(repr(a) for a in answers)
    best_key, best_n = counts.most_common(1)[0]
    winner = next(a for a in answers if repr(a) == best_key)
    return {
        "answer": winner,
        "verified": len(verified),
        "k": k,
        "unanimous": best_n == len(answers),
        "repair_rounds": repair_rounds,
        "samples": [{kk: vv for kk, vv in s.items() if kk != "code"} for s in samples],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
