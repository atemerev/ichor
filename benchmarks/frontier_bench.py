#!/usr/bin/env python3
"""
AUTONOMA Frontier v2 Unsaturated Benchmark Suite (`benchmarks/frontier_bench.py`).

Measures genuine longitudinal self-improvement across weight-evolution cycles using real,
frozen, industry-standard UNSATURATED benchmarks (stored read-only in `data/frontier_pack.json`,
with zero saturated GSM8K / MATH-500 / MMLU-Pro / AIME items):
  1. Olympiad Math      : HMMT Feb+Nov 2025 + Omni-MATH (difficulty >= 7.5)
  2. ARC-AGI-2          : Official arcprize/ARC-AGI-2 evaluation tasks (exact 2D grid synthesis)
  3. Hard Reasoning     : LiveBench Reasoning (Zebra puzzles, Web of Lies v2, Spatial)
  4. BigCodeBench-Hard  : Multi-library Python engineering verified by real unittest execution
  5. PhD Science        : 100% SuperGPQA-Hard (10-choice A-J graduate/PhD research)
  6. Strategy & Games   : Lichess 1750-2250 Elo tactical/strategic puzzles + PokerBench 6-max GTO

Suites:
  - `frontier`      : Balanced fast 42-problem eval (8 Olympiad + 6 ARC-AGI-2 + 6 LiveBench + 6 BCB-Hard + 8 SuperGPQA-Hard + 8 Strategy)
  - `frontier_full` : Complete frozen 102-problem pack
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import LLM_BASE_URL, LLM_MODEL
from memory import MemoryStore
from tools import get_git_commit

PACK_PATH = Path(__file__).resolve().parent / "data" / "frontier_pack.json"
PYTHON = "/opt/llms/qwen4-venv/bin/python"
PILLAR_ORDER = (
    "olympiad_math",
    "arc_agi_2",
    "hard_reasoning",
    "bigcodebench_hard",
    "science_research",
    "strategy_games",
)


def extract_boxed(text: str) -> str:
    """Extract the LAST balanced \\boxed{...} expression (handles nested braces like \\frac{1}{2})."""
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return ""
    i = idx + len("\\boxed{")
    depth = 1
    out: list[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    return "".join(out).strip()


def normalize_math(s: str) -> str:
    s = s.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\ ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    return s


def _to_float_math(expr: str) -> float | None:
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", expr)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = float(m.group(3))
        return sign * float(m.group(2)) / den if den != 0 else None
    m2 = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", expr)
    if m2:
        den = float(m2.group(2))
        return float(m2.group(1)) / den if den != 0 else None
    try:
        return float(expr)
    except Exception:
        return None


def grade_olympiad_math(pred_text: str, gold: str) -> tuple[bool, str]:
    box = extract_boxed(pred_text)
    if not box:
        m = re.findall(r"(?:answer|result)\s*(?:is|=|:)\s*([^\n.]+)", pred_text[-400:], flags=re.I)
        box = m[-1].strip() if m else (pred_text.strip().splitlines()[-1][:80] if pred_text.strip() else "")
    np_s = normalize_math(box)
    ng_s = normalize_math(gold)
    if np_s == ng_s:
        return True, box[:60]
    fp, fg = _to_float_math(np_s), _to_float_math(ng_s)
    if fp is not None and fg is not None and abs(fp - fg) < 1e-6:
        return True, box[:60]
    # Optional symbolic check via SymPy when available
    try:
        import sympy as sp
        def _latex_to_sp(e: str):
            e2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", e)
            e2 = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", e2)
            e2 = e2.replace("\\pi", "pi").replace("^", "**")
            return sp.sympify(e2)
        diff = sp.simplify(_latex_to_sp(np_s) - _latex_to_sp(ng_s))
        if diff == 0:
            return True, box[:60]
    except Exception:
        pass
    return False, box[:60]


def _extract_last_grid(text: str) -> list[list[int]] | None:
    """Extract the last valid 2D integer grid [[...], ...] from model output."""
    candidates: list[str] = []
    box = extract_boxed(text)
    if box:
        candidates.append(box)
    for blk in reversed(re.findall(r"```(?:json|python)?\s*\n(.*?)```", text, flags=re.S | re.I)):
        candidates.append(blk.strip())
    candidates.append(text[-4000:])

    for cand in candidates:
        # Find balanced [[ ... ]] blocks from right to left
        pos = len(cand)
        while True:
            end = cand.rfind("]]", 0, pos)
            if end == -1:
                break
            # Walk back to matching '['
            depth = 0
            start = -1
            for i in range(end + 1, -1, -1):
                if cand[i] == "]":
                    depth += 1
                elif cand[i] == "[":
                    depth -= 1
                    if depth == 0:
                        start = i
                        break
            if start != -1:
                snippet = cand[start : end + 2]
                try:
                    parsed = json.loads(snippet)
                    if (
                        isinstance(parsed, list)
                        and len(parsed) > 0
                        and all(isinstance(row, list) and len(row) > 0 and all(isinstance(x, int) and not isinstance(x, bool) for x in row) for row in parsed)
                    ):
                        return parsed
                except Exception:
                    pass
            pos = end
    return None


def grade_arc_agi_2(pred_text: str, gold_grid: list[list[int]]) -> tuple[bool, str]:
    pred_grid = _extract_last_grid(pred_text)
    if pred_grid is None:
        return False, "no_valid_grid"
    ok = pred_grid == gold_grid
    shape = f"{len(pred_grid)}x{len(pred_grid[0])}"
    gshape = f"{len(gold_grid)}x{len(gold_grid[0])}"
    return ok, f"{'PASS' if ok else 'DIFF'}({shape} vs {gshape})"


def _norm_lb(s: str) -> str:
    s = s.strip().lower().strip(".*`\"' ")
    parts = [re.sub(r"\s+", " ", p.strip().strip(".*`\"' ")) for p in s.split(",")]
    return ", ".join(p for p in parts if p)


def grade_livebench_reasoning(pred_text: str, gold: str, task: str) -> tuple[bool, str]:
    cand = ""
    if task == "zebra_puzzle":
        sols = re.findall(r"<solution>(.*?)</solution>", pred_text, flags=re.S | re.I)
        if sols:
            cand = sols[-1].strip()
    if not cand:
        bolds = re.findall(r"\*\*([^\*\n]{1,120})\*\*", pred_text)
        if bolds:
            cand = bolds[-1].strip()
    if not cand:
        cand = extract_boxed(pred_text)
    if not cand:
        sols = re.findall(r"<solution>(.*?)</solution>", pred_text, flags=re.S | re.I)
        if sols:
            cand = sols[-1].strip()
    if not cand and pred_text.strip():
        cand = pred_text.strip().splitlines()[-1][:80]
    ok = _norm_lb(cand) == _norm_lb(gold)
    return ok, cand[:60]


def grade_mc_letter(pred_text: str, gold: str) -> tuple[bool, str]:
    gold_l = gold.strip().upper()
    box = extract_boxed(pred_text).strip().upper()
    if box and re.fullmatch(r"[A-J]", box):
        return box == gold_l, box
    m = re.findall(r"(?:answer|choice|option)\s*(?:is|:)\s*\(?([A-J])\)?\b", pred_text[-500:], flags=re.I)
    if m:
        ans = m[-1].upper()
        return ans == gold_l, ans
    m2 = re.findall(r"\b([A-J])\b", pred_text[-120:])
    ans = m2[-1].upper() if m2 else ""
    return ans == gold_l, ans


def grade_chess_uci(pred_text: str, gold_uci: str) -> tuple[bool, str]:
    """Exact UCI move check (e.g. e6e7, a7a8q) for Lichess tactical/strategic puzzles."""
    gold = gold_uci.strip().lower()
    box = extract_boxed(pred_text).strip().lower()
    cand = box
    if not cand:
        moves = re.findall(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", pred_text[-300:].lower())
        cand = moves[-1] if moves else ""
    m = re.search(r"([a-h][1-8][a-h][1-8][qrbn]?)", cand)
    mv = m.group(1) if m else cand[:16]
    return mv == gold, mv


def grade_poker_gto(pred_text: str, gold_action: str) -> tuple[bool, str]:
    """Grade PokerBench 6-max NLHE GTO action (exact action type + +/-50% sizing tolerance for bet/raise)."""
    gold_parts = gold_action.strip().lower().split()
    gold_verb = gold_parts[0]
    gold_sz = float(gold_parts[1]) if len(gold_parts) > 1 else None

    box = extract_boxed(pred_text).strip().lower()
    src = box if box else pred_text[-250:].lower()
    matches = re.findall(r"\b(fold|check|call|bet|raise)(?:\s+(\d+(?:\.\d+)?))?\b", src)
    if not matches:
        return False, src[:30]
    pred_verb, pred_sz_s = matches[-1]
    pred_str = f"{pred_verb} {pred_sz_s}".strip()
    if pred_verb != gold_verb:
        return False, pred_str
    if gold_sz is not None and pred_sz_s:
        try:
            psz = float(pred_sz_s)
            ok = (0.5 * gold_sz <= psz <= 1.5 * gold_sz) or abs(psz - gold_sz) <= 3.0
            return ok, pred_str
        except Exception:
            return False, pred_str
    return True, pred_str


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def grade_bcb_hard(pred_text: str, item: dict[str, Any]) -> tuple[bool, str]:
    code = extract_python_code(pred_text)
    if not code:
        return False, "empty_code"
    prompt_imports = "\n".join(
        l for l in item["code_prompt"].splitlines()
        if l.strip().startswith(("import ", "from "))
    )
    full_script = (
        "import os\nos.environ.setdefault('MPLBACKEND', 'Agg')\n"
        + prompt_imports + "\n\n"
        + code + "\n\n"
        + item["test"] + "\n\n"
        + "if __name__ == '__main__':\n    import unittest\n    unittest.main(verbosity=0)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tf:
        tf.write(full_script)
        tf.flush()
        try:
            env = {**os.environ, "MPLBACKEND": "Agg"}
            proc = subprocess.run([PYTHON, tf.name], capture_output=True, text=True, timeout=14, env=env)
            if proc.returncode == 0:
                return True, "PASS"
            err = (proc.stderr or proc.stdout).strip().splitlines()
            return False, (err[-1] if err else f"rc={proc.returncode}")[:90]
        except subprocess.TimeoutExpired:
            return False, "timeout_14s"
        except Exception as e:
            return False, f"{type(e).__name__}: {e}"[:90]


def _format_arc_prompt(item: dict[str, Any]) -> str:
    parts = [
        "Solve this ARC-AGI-2 abstract reasoning puzzle.",
        "Each grid is a 2D array of integers (0-9 representing colors). Deduce the exact transformation rule from the training input->output pairs and apply it to the test input.",
        "Return ONLY the final predicted 2D output grid as valid JSON inside a ```json ... ``` block (e.g. `[[0, 1], [2, 3]]`).\n",
    ]
    for i, ex in enumerate(item["train"], 1):
        parts.append(f"Example {i} Input:\n{json.dumps(ex['input'])}\nExample {i} Output:\n{json.dumps(ex['output'])}\n")
    parts.append(f"Test Input:\n{json.dumps(item['test_input'])}\n\nPredicted Test Output (JSON 2D integer array):")
    return "\n".join(parts)


def call_sglang(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 12288,
    temperature: float = 0.6,
    seed: int | None = 42,
) -> str:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "high",
    }
    if seed is not None:
        payload["seed"] = seed
    with httpx.Client(timeout=240.0) as client:
        r = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        return (msg.get("content") or "").strip()


def run_frontier_bench(
    suite: str = "frontier",
    base_url: str = LLM_BASE_URL,
    model: str = LLM_MODEL,
    workers: int = 10,
    record: bool = True,
    out_path: str = "",
    temperature: float = 0.6,
    seed: int | None = 42,
) -> dict[str, Any]:
    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    if suite == "frontier":
        oly_items = pack["olympiad_math"][:8]
        arc_items = pack["arc_agi_2"][:6]
        lb_items = pack["hard_reasoning"][:6]
        bcb_items = pack["bigcodebench_hard"][:6]
        sci_items = pack["science_research"][:8]
        str_all = pack.get("strategy_games") or []
        str_items = [x for x in str_all if x["kind"] == "chess"][:4] + [x for x in str_all if x["kind"] == "poker"][:4]
    else:
        oly_items = pack["olympiad_math"]
        arc_items = pack["arc_agi_2"]
        lb_items = pack["hard_reasoning"]
        bcb_items = pack["bigcodebench_hard"]
        sci_items = pack["science_research"]
        str_items = pack.get("strategy_games") or []

    jobs: list[tuple[str, str, str, Any]] = []
    for it in oly_items:
        p = (
            f"Solve the following Olympiad mathematics problem ({it['source']}) carefully. "
            "Put ONLY your final simplified exact answer inside \\boxed{}.\n\n" + it["problem"]
        )
        jobs.append(("olympiad_math", it["id"], p, it["answer"]))
    for it in arc_items:
        jobs.append(("arc_agi_2", it["id"], _format_arc_prompt(it), it["answer"]))
    for it in lb_items:
        jobs.append(("hard_reasoning", it["id"], it["prompt"], (it["task"], it["answer"])))
    for it in bcb_items:
        p = (
            "Write a complete, self-contained Python implementation satisfying the specification below. "
            "Return ONLY a single ```python ... ``` code block containing all necessary imports and the exact function signature.\n\n"
            + it["instruct_prompt"]
        )
        jobs.append(("bigcodebench_hard", it["id"], p, it))
    for it in sci_items:
        letters = "ABCDEFGHIJ"
        opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(it["options"][:10]))
        p = (
            f"Solve this PhD-level scientific research question ({it['source']}). "
            f"Put ONLY the single option letter (A-{letters[min(9, len(it['options'])-1)]}) inside \\boxed{{}}.\n\n"
            f"{it['question']}\n\n{opts}"
        )
        jobs.append(("science_research", it["id"], p, it["answer"]))
    for it in str_items:
        if it["kind"] == "chess":
            p = (
                f"You are playing a master-level competitive chess game ({it['rating']} Elo puzzle).\n"
                f"Starting FEN BEFORE the opponent's last move: `{it['fen']}`\n"
                f"The opponent just played the UCI move: `{it['opponent_move']}`.\n\n"
                "Apply the opponent's move to the board carefully, calculate the tactical/strategic refutation, "
                "and return ONLY your single winning reply move in 4-character UCI notation (e.g. `e6e7`, or `a7a8q` for promotion) "
                "inside \\boxed{}."
            )
            jobs.append(("strategy_games", it["id"], p, ("chess", it["answer"])))
        else:
            p = it["instruction"].replace(
                "Do not explain your answer.",
                "Reason strategically about ranges, pot odds, position, and GTO balance, then put ONLY your final optimal action (e.g. `fold`, `check`, `call`, `bet 10`, or `raise 24`) inside \\boxed{}.",
            )
            jobs.append(("strategy_games", it["id"], p, ("poker", it["answer"])))

    t0 = time.perf_counter()

    def _eval_one(job: tuple[str, str, str, Any]) -> dict[str, Any]:
        pillar, jid, prompt, target = job
        try:
            max_tok = 16384 if pillar in ("olympiad_math", "arc_agi_2", "hard_reasoning") else 10240
            ans_text = call_sglang(base_url, model, prompt, max_tokens=max_tok, temperature=temperature, seed=seed)
            if pillar == "olympiad_math":
                ok, info = grade_olympiad_math(ans_text, target)
            elif pillar == "arc_agi_2":
                ok, info = grade_arc_agi_2(ans_text, target)
            elif pillar == "hard_reasoning":
                task_name, gold = target
                ok, info = grade_livebench_reasoning(ans_text, gold, task_name)
            elif pillar == "science_research":
                ok, info = grade_mc_letter(ans_text, target)
            elif pillar == "strategy_games":
                subkind, gold = target
                ok, info = grade_chess_uci(ans_text, gold) if subkind == "chess" else grade_poker_gto(ans_text, gold)
            else:
                ok, info = grade_bcb_hard(ans_text, target)
            return {"pillar": pillar, "id": jid, "ok": ok, "info": info}
        except Exception as e:
            return {"pillar": pillar, "id": jid, "ok": False, "info": f"ERR:{type(e).__name__}:{e}"[:90]}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_eval_one, jobs))

    elapsed = round(time.perf_counter() - t0, 2)
    pillars: dict[str, dict[str, Any]] = {}
    for pil in PILLAR_ORDER:
        sub = [r for r in results if r["pillar"] == pil]
        passed = sum(1 for r in sub if r["ok"])
        total = len(sub)
        pillars[pil] = {
            "passed": passed,
            "total": total,
            "acc": round(passed / total, 4) if total else 0.0,
        }

    active_accs = [v["acc"] for v in pillars.values() if v["total"] > 0]
    overall = round(sum(active_accs) / len(active_accs), 4) if active_accs else 0.0
    total_passed = sum(v["passed"] for v in pillars.values())
    total_n = sum(v["total"] for v in pillars.values())

    summary = {
        "suite": suite,
        "pack_version": pack.get("version", "2.0"),
        "git_commit": get_git_commit(),
        "elapsed_s": elapsed,
        "overall_score": overall,
        "total_passed": total_passed,
        "total_n": total_n,
        "pillars": pillars,
        "details": results,
    }

    if record:
        try:
            store = MemoryStore()
            store.record_metric(
                git_commit=summary["git_commit"],
                suite=suite,
                overall_score=overall,
                details={k: v for k, v in summary.items() if k != "details"},
            )
        except Exception:
            pass

    if out_path:
        Path(out_path).write_text(json.dumps(summary, indent=2))

    print(
        f"[FRONTIER v2:{suite} | {elapsed}s] OVERALL={overall:.4f} ({total_passed}/{total_n}) | "
        f"Olympiad={pillars['olympiad_math']['passed']}/{pillars['olympiad_math']['total']} ({pillars['olympiad_math']['acc']:.0%}) | "
        f"ARC-AGI-2={pillars['arc_agi_2']['passed']}/{pillars['arc_agi_2']['total']} ({pillars['arc_agi_2']['acc']:.0%}) | "
        f"LiveBench={pillars['hard_reasoning']['passed']}/{pillars['hard_reasoning']['total']} ({pillars['hard_reasoning']['acc']:.0%}) | "
        f"BCB-Hard={pillars['bigcodebench_hard']['passed']}/{pillars['bigcodebench_hard']['total']} ({pillars['bigcodebench_hard']['acc']:.0%}) | "
        f"SuperGPQA-H={pillars['science_research']['passed']}/{pillars['science_research']['total']} ({pillars['science_research']['acc']:.0%}) | "
        f"Strategy={pillars['strategy_games']['passed']}/{pillars['strategy_games']['total']} ({pillars['strategy_games']['acc']:.0%})"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="frontier", choices=["frontier", "frontier_full"])
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run_frontier_bench(
        suite=args.suite,
        base_url=args.base_url,
        model=args.model,
        workers=args.workers,
        record=not args.no_record,
        out_path=args.out,
        temperature=args.temperature,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
