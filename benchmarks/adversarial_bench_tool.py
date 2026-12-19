#!/usr/bin/env python3
"""
Tool-augmented adversarial benchmark.

Same programmatically-generated problems as adversarial_bench.py, but the
model is given a `python` tool and runs in an agentic loop (up to --turns
rounds). Hypothesis: exact arithmetic/CRT/digit-DP/LPS/DAG-counting problems
become trivially solvable when the model can execute Python and self-verify.

Usage:
  python benchmarks/adversarial_bench_tool.py                 # all sections, 2 problems each
  python benchmarks/adversarial_bench_tool.py --only A,B --n 3 --turns 3
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from llm_client import LocalQwenClient
from memory import MemoryStore
from tools import get_git_commit
from benchmarks.adversarial_bench import SECTIONS, SEED

PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "python",
        "description": (
            "Execute Python 3 code and return stdout/stderr. Use this for ANY "
            "exact arithmetic, modular exponentiation, CRT solving, digit DP, "
            "string processing, or graph algorithm instead of doing it in your head."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python 3 source code to run."}
            },
            "required": ["code"],
        },
    },
}


def run_python(code: str, timeout_s: float = 15.0) -> str:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = proc.stdout
        if proc.stderr:
            out += "\nSTDERR:\n" + proc.stderr
        return out.strip() or "(no output)"
    except subprocess.TimeoutExpired:
        return f"(timeout after {timeout_s}s)"
    except Exception as e:  # noqa: BLE001
        return f"(error: {e})"


def ask_with_tools(llm: LocalQwenClient, prompt: str, turns: int, thinking: bool) -> tuple[str, int]:
    """Agentic loop: model may call `python` up to `turns` times, then must answer."""
    messages: list[dict] = [
        {
            "role": "system",
            "content": (
                "You are a precise computational assistant. For any exact arithmetic, "
                "modular arithmetic, counting, or string/graph problem, call the `python` "
                "tool to compute the answer instead of doing it mentally. Always end your "
                "final message with `ANSWER: <value>`."
            ),
        },
        {"role": "user", "content": prompt},
    ]
    tool_calls_made = 0
    for _ in range(turns):
        r = llm.chat(messages, tools=[PYTHON_TOOL], max_tokens=2048,
                    temperature=0.0, enable_thinking=thinking)
        if r["tool_calls"]:
            tc = r["tool_calls"][0]
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
                code = args.get("code", "")
            except json.JSONDecodeError:
                code = fn.get("arguments") or ""
            tool_calls_made += 1
            result = run_python(code)
            messages.append({"role": "assistant", "content": r["content"] or "",
                             "tool_calls": r["tool_calls"]})
            messages.append({"role": "tool", "tool_call_id": tc.get("id", "0"),
                             "content": result})
            continue
        m = re.search(r"ANSWER:\s*([^\n]+)", r["content"], re.I)
        got = m.group(1).strip() if m else r["content"][-120:].strip()
        return got, tool_calls_made
    return "(ran out of turns without ANSWER)", tool_calls_made


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="A,B,C,D,E,F,G,H")
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--turns", type=int, default=3)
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
            got, n_tools = ask_with_tools(llm, q, turns=args.turns,
                                          thinking=not args.no_think)
            ok = got.replace(" ", "") == key
            passes += ok
            print(f"[{sec}] {'PASS' if ok else 'FAIL'} key={key} tools={n_tools} got={got[:60]!r}",
                  flush=True)
        results[sec] = f"{passes}/{args.n}"
    total = sum(int(v.split("/")[0]) for v in results.values())
    denom = sum(int(v.split("/")[1]) for v in results.values())
    overall = round(total / max(1, denom), 4)
    details = {
        "suite": "adversarial_tool",
        "turns": args.turns,
        "sections": results,
        "score": f"{total}/{denom}",
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    mid = MemoryStore().record_metric(get_git_commit(), "adversarial_tool", overall, details)
    print(json.dumps({"metric_id": mid, "overall_score": overall, **details}, indent=2))


if __name__ == "__main__":
    main()
