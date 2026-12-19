#!/usr/bin/env python3
"""
AUTONOMA General Verifiable Expert Iteration (STaR / ReST) Engine (`training/expert_iter.py`).

Pure Bitter-Lesson weight improvement — ZERO hand-crafted behavioral patches:
  1. Draws a balanced batch from `training/data/verifiable_train_pool.json` (100% strictly
     disjoint from frozen `benchmarks/data/frontier_pack.json`).
  2. Samples K full, untruncated `enable_thinking=True` rollouts per problem from the live
     local Qwen4-35B-A3B SGLang server across all 6 pillars (Olympiad Math, ARC-AGI-2 Train,
     LiveBench Hard Reasoning, BigCodeBench-Hard, SuperGPQA-Hard, Lichess/PokerBench).
  3. Deterministically verifies every rollout using exact graders (SymPy/math, exact 2D ARC
     grid, real Python unittest execution, UCI/GTO/LiveBench).
  4. Keeps ONLY cleanly terminated (`finish_reason='stop'`), untruncated, verified-correct
     full reasoning traces — prioritizing frontier-of-competence problems (1..K-1 / K pass)
     where learning signal is highest.
  5. Writes curated traces to `training/datasets/expert_iter_<tag>.jsonl` and optionally
     launches `self_train.py` (frozen GDN `linear_attn`, drop-never-truncate, strict Frontier v2
     non-regression gate).
"""
from __future__ import annotations

import argparse
import json
import random
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmarks.frontier_bench import (
    _format_arc_prompt,
    grade_arc_agi_2,
    grade_bcb_hard,
    grade_chess_uci,
    grade_livebench_reasoning,
    grade_mc_letter,
    grade_olympiad_math,
    grade_poker_gto,
)
from config import LLM_BASE_URL, LLM_MODEL

POOL_PATH = ROOT / "training" / "data" / "verifiable_train_pool.json"
PILLARS = (
    "olympiad_math",
    "arc_agi_2",
    "hard_reasoning",
    "bigcodebench_hard",
    "science_research",
    "strategy_games",
)


def build_prompt(pillar: str, it: dict[str, Any]) -> str:
    if pillar == "olympiad_math":
        return (
            f"Solve the following Olympiad mathematics problem ({it.get('source', 'Olympiad')}) carefully. "
            "Put ONLY your final simplified exact answer inside \\boxed{}.\n\n" + it["problem"]
        )
    if pillar == "arc_agi_2":
        return _format_arc_prompt(it)
    if pillar == "hard_reasoning":
        return it["prompt"]
    if pillar == "bigcodebench_hard":
        return (
            "Write a complete, self-contained Python implementation satisfying the specification below. "
            "Return ONLY a single ```python ... ``` code block containing all necessary imports and the exact function signature.\n\n"
            + it["instruct_prompt"]
        )
    if pillar == "science_research":
        letters = "ABCDEFGHIJ"
        opts = "\n".join(f"{letters[i]}. {opt}" for i, opt in enumerate(it["options"][:10]))
        return (
            f"Solve this PhD-level scientific research question ({it.get('source', 'SuperGPQA-Hard')}). "
            f"Put ONLY the single option letter (A-{letters[min(9, len(it['options'])-1)]}) inside \\boxed{{}}.\n\n"
            f"{it['question']}\n\n{opts}"
        )
    if it.get("kind") == "chess":
        return (
            f"You are playing a master-level competitive chess game ({it['rating']} Elo puzzle).\n"
            f"Starting FEN BEFORE the opponent's last move: `{it['fen']}`\n"
            f"The opponent just played the UCI move: `{it['opponent_move']}`.\n\n"
            "Apply the opponent's move to the board carefully, calculate the tactical/strategic refutation, "
            "and return ONLY your single winning reply move in 4-character UCI notation (e.g. `e6e7`, or `a7a8q` for promotion) "
            "inside \\boxed{}."
        )
    return it["instruction"].replace(
        "Do not explain your answer.",
        "Reason strategically about ranges, pot odds, position, and GTO balance, then put ONLY your final optimal action (e.g. `fold`, `check`, `call`, `bet 10`, or `raise 24`) inside \\boxed{}.",
    )


def grade_item(pillar: str, it: dict[str, Any], content: str) -> tuple[bool, str]:
    if pillar == "olympiad_math":
        return grade_olympiad_math(content, it["answer"])
    if pillar == "arc_agi_2":
        return grade_arc_agi_2(content, it["answer"])
    if pillar == "hard_reasoning":
        return grade_livebench_reasoning(content, it["answer"], it["task"])
    if pillar == "bigcodebench_hard":
        return grade_bcb_hard(content, it)
    if pillar == "science_research":
        return grade_mc_letter(content, it["answer"])
    if it.get("kind") == "chess":
        return grade_chess_uci(content, it["answer"])
    return grade_poker_gto(content, it["answer"])


def sample_rollout(
    base_url: str,
    model: str,
    prompt: str,
    temperature: float = 0.80,
    max_tokens: int = 8192,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "high",
    }
    with httpx.Client(timeout=240.0) as client:
        r = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        r.raise_for_status()
        ch = r.json()["choices"][0]
        msg = ch["message"]
        usage = r.json().get("usage") or {}
        return {
            "thinking": (msg.get("reasoning_content") or "").strip(),
            "content": (msg.get("content") or "").strip(),
            "finish_reason": ch.get("finish_reason", ""),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
        }


def _compute_pillar_quotas(per_pillar: int, adaptive: bool = True) -> dict[str, int]:
    """Allocate total problem budget inversely to current Frontier accuracy when adaptive=True."""
    if not adaptive:
        return {p: per_pillar for p in PILLARS}
    best_path = ROOT / "training" / "frontier_best.json"
    accs: dict[str, float] = {}
    if best_path.exists():
        try:
            pillars_data = json.loads(best_path.read_text(encoding="utf-8")).get("pillars") or {}
            for p in PILLARS:
                if p in pillars_data and "acc" in pillars_data[p]:
                    accs[p] = float(pillars_data[p]["acc"])
        except Exception:
            accs = {}
    if not accs:
        return {p: per_pillar for p in PILLARS}
    # Weight = 0.25 + (1.0 - acc)^1.5 so 0% pillars get ~3x weight of 88%-saturated pillars
    weights = {p: 0.25 + (max(0.0, 1.0 - accs.get(p, 0.5)) ** 1.5) for p in PILLARS}
    total_budget = per_pillar * len(PILLARS)
    w_sum = sum(weights.values())
    min_q = max(2, per_pillar // 3)
    quotas = {p: max(min_q, int(round(total_budget * weights[p] / w_sum))) for p in PILLARS}
    return quotas


def _oracle_solve_verified(pillar: str, it: dict[str, Any], prompt: str, model: str = "gemini-4-neon-high") -> dict[str, Any] | None:
    """Use local agy Oracle to synthesize a candidate solution on a 0/K blind-spot problem,
    keeping it ONLY if the exact deterministic grader verifies it 100%."""
    oracle_prompt = (
        "Solve the problem below carefully. First write a clear, thorough step-by-step reasoning analysis "
        "(pattern discovery, edge cases, verification), and THEN give the final answer in the exact required format.\n\n"
        + prompt
    )
    try:
        proc = subprocess.run(
            [
                "agy",
                "--model", model,
                "--output-format", "text",
                "--disable-slash-commands",
                "--print-timeout", "180s",
                f"--print={oracle_prompt}",
            ],
            capture_output=True,
            text=True,
            timeout=200,
        )
        if proc.returncode != 0:
            return None
        out = (proc.stdout or "").strip()
        if not out:
            return None
        ok, info = grade_item(pillar, it, out)
        if not ok:
            return None
        # Split reasoning vs final answer cleanly per pillar so CoT thinking is preserved (>=80 tok)
        thinking = out
        content = out
        if "\\boxed{" in out:
            idx = out.rfind("\\boxed{")
            thinking = out[:idx].strip() or out
            content = out[idx:].strip()
        elif pillar == "bigcodebench_hard" and "```python" in out:
            idx = out.find("```python")
            thinking = out[:idx].strip() or out
            content = out[idx:].strip()
        elif pillar == "arc_agi_2":
            if "```json" in out:
                idx = out.rfind("```json")
                thinking = out[:idx].strip() or out
                content = out[idx:].strip()
            elif "[[" in out:
                idx = out.rfind("[[")
                thinking = out[:idx].strip() or out
                content = out[idx:].strip()
        return {"thinking": thinking, "content": content, "info": info}
    except Exception:
        return None


class _SafeTeeStream:
    """Mirror stdout to logs/expert_iter_<tag>.log and ignore BrokenPipeError if caller piped | head."""

    def __init__(self, orig_stream, log_path: Path) -> None:
        self._orig = orig_stream
        self._stdout_alive = True
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = log_path.open("a", encoding="utf-8", buffering=1)

    def write(self, data: str) -> int:
        if not data:
            return 0
        try:
            self._fp.write(data)
            self._fp.flush()
        except Exception:
            pass
        if self._stdout_alive:
            try:
                self._orig.write(data)
                self._orig.flush()
            except (BrokenPipeError, OSError):
                self._stdout_alive = False
        return len(data)

    def flush(self) -> None:
        try:
            self._fp.flush()
        except Exception:
            pass
        if self._stdout_alive:
            try:
                self._orig.flush()
            except (BrokenPipeError, OSError):
                self._stdout_alive = False


def run_expert_iteration(
    tag: str,
    per_pillar: int = 8,
    k_rollouts: int = 4,
    temperature: float = 0.80,
    workers: int = 10,
    seed: int = 42,
    max_trace_chars: int = 26000,
    launch_train: bool = False,
    train_mode: str = "auto",
    lr: float = 4e-6,
    epochs: int = 2,
    max_kl: float = 0.04,
    beta: float = 2.0,
    alpha: float = 0.50,
    neg_scale: float = 0.35,
    adaptive: bool = True,
    oracle_cap: int = 6,
) -> dict[str, Any]:
    try:
        signal.signal(signal.SIGPIPE, signal.SIG_IGN)
    except Exception:
        pass
    log_path = ROOT / "logs" / f"expert_iter_{tag}.log"
    orig_stdout = sys.stdout
    if not isinstance(orig_stdout, _SafeTeeStream):
        sys.stdout = _SafeTeeStream(orig_stdout, log_path)
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    rng = random.Random(seed)
    quotas = _compute_pillar_quotas(per_pillar, adaptive=adaptive)

    selected: list[tuple[str, dict[str, Any], str]] = []
    for pil in PILLARS:
        items = list(pool.get(pil) or [])
        rng.shuffle(items)
        q = min(len(items), quotas[pil])
        for it in items[:q]:
            selected.append((pil, it, build_prompt(pil, it)))

    jobs: list[tuple[int, str, dict[str, Any], str, int]] = []
    for p_idx, (pil, it, prompt) in enumerate(selected):
        for r_idx in range(k_rollouts):
            jobs.append((p_idx, pil, it, prompt, r_idx))

    q_str = ", ".join(f"{p}={quotas[p]}" for p in PILLARS)
    print(
        f"[EXPERT_ITER:{tag}] Launching {len(jobs)} rollouts ({len(selected)} problems x K={k_rollouts}, "
        f"T={temperature}, workers={workers}, adaptive={adaptive}: {q_str})...",
        flush=True,
    )
    t0 = time.perf_counter()

    def _run_one(job):
        p_idx, pil, it, prompt, r_idx = job
        try:
            max_tok = 12288 if pil in ("olympiad_math", "arc_agi_2", "hard_reasoning") else 8192
            res = sample_rollout(LLM_BASE_URL, LLM_MODEL, prompt, temperature=temperature, max_tokens=max_tok)
            ok, info = grade_item(pil, it, res["content"])
            return {
                "p_idx": p_idx,
                "pillar": pil,
                "id": it["id"],
                "r_idx": r_idx,
                "ok": ok,
                "info": info,
                **res,
            }
        except Exception as e:
            return {
                "p_idx": p_idx,
                "pillar": pil,
                "id": it["id"],
                "r_idx": r_idx,
                "ok": False,
                "info": f"ERR:{type(e).__name__}",
                "thinking": "",
                "content": "",
                "finish_reason": "error",
                "completion_tokens": 0,
            }

    rollouts: list[dict[str, Any]] = []
    done_n = 0
    passed_so_far = 0
    report_every = max(12, len(jobs) // 20)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, j) for j in jobs]
        for fut in as_completed(futs):
            r = fut.result()
            rollouts.append(r)
            done_n += 1
            if r["ok"]:
                passed_so_far += 1
            if done_n % report_every == 0 or done_n == len(jobs):
                dt = time.perf_counter() - t0
                rate = done_n / max(0.1, dt)
                eta = (len(jobs) - done_n) / max(1e-3, rate)
                print(
                    f"[EXPERT_ITER:{tag}] Progress {done_n}/{len(jobs)} ({100.0*done_n/len(jobs):.0f}%) | "
                    f"passed={passed_so_far} | elapsed={dt:.0f}s | eta={eta:.0f}s",
                    flush=True,
                )

    elapsed = round(time.perf_counter() - t0, 1)

    # Group by problem
    by_prob: dict[int, list[dict[str, Any]]] = {}
    for r in rollouts:
        by_prob.setdefault(r["p_idx"], []).append(r)

    frontier_traces: list[dict[str, Any]] = []
    easy_traces: list[dict[str, Any]] = []
    contrastive_pairs: list[dict[str, Any]] = []
    pillar_stats: dict[str, dict[str, int]] = {
        p: {"n": 0, "pass1": 0, "passK": 0, "frontier": 0, "pairs": 0} for p in PILLARS
    }

    for p_idx, (pil, it, prompt) in enumerate(selected):
        rs = by_prob.get(p_idx, [])
        st = pillar_stats[pil]
        st["n"] += 1
        passed = [r for r in rs if r["ok"]]
        failed = [r for r in rs if not r["ok"]]
        if rs and rs[0]["ok"]:
            st["pass1"] += 1
        if passed:
            st["passK"] += 1
        # Keep cleanly terminated, untruncated traces with genuine thinking
        clean_passed = [
            r for r in passed
            if r["finish_reason"] == "stop"
            and len(r["thinking"]) >= 200
            and len(r["content"]) >= 1
            and (len(prompt) + len(r["thinking"]) + len(r["content"])) <= max_trace_chars
        ]
        if not clean_passed:
            continue
        # Pick median-length verified trace (preserves genuine CoT depth without length-compression bias)
        clean_passed.sort(key=lambda x: len(x["thinking"]) + len(x["content"]))
        best = clean_passed[len(clean_passed) // 2]
        rec = {
            "ts": time.time(),
            "prompt": prompt,
            "thinking": best["thinking"],
            "response": best["content"],
            "source": f"expert_iter:{pil}:{it['id']}:pass={len(passed)}/{k_rollouts}",
            "drive": "self_improvement",
            "pillar": pil,
            "pass_rate": round(len(passed) / k_rollouts, 3),
        }
        if 1 <= len(passed) < k_rollouts:
            st["frontier"] += 1
            frontier_traces.append(rec)
            # Build length-matched contrastive (chosen, rejected) pair for verifiable DPO/GRPO!
            clean_failed = [
                r for r in failed
                if r["finish_reason"] == "stop"
                and len(r["thinking"]) >= 100
                and len(r["content"]) >= 1
                and (len(prompt) + len(r["thinking"]) + len(r["content"])) <= max_trace_chars
            ]
            if clean_failed:
                best_len = len(best["thinking"]) + len(best["content"])
                rej = min(clean_failed, key=lambda x: abs((len(x["thinking"]) + len(x["content"])) - best_len))
                st["pairs"] += 1
                contrastive_pairs.append({
                    "ts": time.time(),
                    "prompt": prompt,
                    "chosen_thinking": best["thinking"],
                    "chosen_response": best["content"],
                    "rejected_thinking": rej["thinking"],
                    "rejected_response": rej["content"],
                    "source": f"grpo_pair:{pil}:{it['id']}:pass={len(passed)}/{k_rollouts}",
                    "pillar": pil,
                    "pass_rate": round(len(passed) / k_rollouts, 3),
                })
        else:
            easy_traces.append(rec)

    # Optional verified Oracle bootstrap on 0/K blind-spot problems (prioritizing ARC-AGI-2 & BCB-Hard)
    oracle_verified = 0
    if oracle_cap > 0:
        zero_pass: list[tuple[int, str, dict[str, Any], str, list[dict[str, Any]]]] = []
        prio_order = {"arc_agi_2": 0, "bigcodebench_hard": 1, "olympiad_math": 2, "strategy_games": 3, "hard_reasoning": 4, "science_research": 5}
        for p_idx, (pil, it, prompt) in enumerate(selected):
            rs = by_prob.get(p_idx, [])
            if rs and not any(r["ok"] for r in rs):
                zero_pass.append((p_idx, pil, it, prompt, rs))
        zero_pass.sort(key=lambda x: prio_order.get(x[1], 9))
        targets = zero_pass[:oracle_cap]
        if targets:
            oracle_workers = min(4, len(targets))
            print(
                f"[EXPERT_ITER:{tag}] Bootstrapping {len(targets)} 0/{k_rollouts} blind-spot problems "
                f"via verified Oracle ({oracle_workers} parallel workers)...",
                flush=True,
            )

            def _run_one_oracle(item_tuple):
                _p_idx, pil, it, prompt, rs = item_tuple
                ot0 = time.perf_counter()
                sol = _oracle_solve_verified(pil, it, prompt)
                return pil, it, prompt, rs, sol, round(time.perf_counter() - ot0, 1)

            with ThreadPoolExecutor(max_workers=oracle_workers) as oex:
                ofuts = [oex.submit(_run_one_oracle, t) for t in targets]
                o_done = 0
                for ofut in as_completed(ofuts):
                    pil, it, prompt, rs, sol, odt = ofut.result()
                    o_done += 1
                    if not sol:
                        print(f"[EXPERT_ITER:{tag}] Oracle {o_done}/{len(targets)} ({pil}:{it['id']}): FAILED/unverified in {odt}s", flush=True)
                        continue
                    if (len(prompt) + len(sol["thinking"]) + len(sol["content"])) > max_trace_chars:
                        print(f"[EXPERT_ITER:{tag}] Oracle {o_done}/{len(targets)} ({pil}:{it['id']}): overlong (> {max_trace_chars} chars) in {odt}s", flush=True)
                        continue
                    oracle_verified += 1
                    print(f"[EXPERT_ITER:{tag}] Oracle {o_done}/{len(targets)} ({pil}:{it['id']}): VERIFIED ({oracle_verified} total) in {odt}s", flush=True)
                    frontier_traces.append({
                        "ts": time.time(),
                        "prompt": prompt,
                        "thinking": sol["thinking"],
                        "response": sol["content"],
                        "source": f"oracle_verified:{pil}:{it['id']}",
                        "drive": "self_improvement",
                        "pillar": pil,
                        "pass_rate": 0.0,
                    })
                    clean_failed = [
                        r for r in rs
                        if r["finish_reason"] == "stop"
                        and len(r["thinking"]) >= 100
                        and len(r["content"]) >= 1
                        and (len(prompt) + len(r["thinking"]) + len(r["content"])) <= max_trace_chars
                    ]
                    if clean_failed:
                        rej = clean_failed[len(clean_failed) // 2]
                        contrastive_pairs.append({
                            "ts": time.time(),
                            "prompt": prompt,
                            "chosen_thinking": sol["thinking"],
                            "chosen_response": sol["content"],
                            "rejected_thinking": rej["thinking"],
                            "rejected_response": rej["content"],
                            "source": f"oracle_dpo_pair:{pil}:{it['id']}",
                            "pillar": pil,
                            "pass_rate": 0.0,
                        })
                        pillar_stats[pil]["pairs"] += 1
            print(f"[EXPERT_ITER:{tag}] Oracle bootstrap verified {oracle_verified}/{len(targets)} blind-spot solutions.", flush=True)

    # Frontier-of-competence traces first (1..K-1 / K + verified Oracle); top up with concise K/K traces if needed
    chosen = list(frontier_traces)
    if len(chosen) < 24 and easy_traces:
        rng.shuffle(easy_traces)
        chosen.extend(easy_traces[: max(0, 32 - len(chosen))])

    ds_path = ROOT / "training" / "datasets" / f"expert_iter_{tag}.jsonl"
    ds_path.parent.mkdir(parents=True, exist_ok=True)
    ds_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in chosen) + ("\n" if chosen else ""), encoding="utf-8")

    pairs_path = ROOT / "training" / "datasets" / f"grpo_pairs_{tag}.jsonl"
    pairs_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in contrastive_pairs) + ("\n" if contrastive_pairs else ""), encoding="utf-8")

    print(
        f"[EXPERT_ITER:{tag} DONE in {elapsed}s] frontier_traces={len(frontier_traces)} (oracle_verified={oracle_verified}) | "
        f"contrastive_pairs={len(contrastive_pairs)} | saved={len(chosen)} -> {ds_path} | pairs -> {pairs_path}",
        flush=True,
    )
    for p in PILLARS:
        s = pillar_stats[p]
        print(f"  {p:18s}: n={s['n']:2d} | pass@1={s['pass1']:2d}/{s['n']} | pass@{k_rollouts}={s['passK']:2d}/{s['n']} | frontier={s['frontier']:2d} | pairs={s['pairs']:2d}", flush=True)

    summary = {
        "tag": tag,
        "elapsed_s": elapsed,
        "n_problems": len(selected),
        "k_rollouts": k_rollouts,
        "frontier_traces": len(frontier_traces),
        "oracle_verified": oracle_verified,
        "contrastive_pairs": len(contrastive_pairs),
        "saved_traces": len(chosen),
        "dataset_path": str(ds_path),
        "pairs_path": str(pairs_path),
        "pillar_stats": pillar_stats,
    }
    report_path = ROOT / "training" / f"expert_iter_report_{tag}.json"
    try:
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    except OSError:
        (ROOT / "training" / "datasets" / f"expert_iter_report_{tag}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    # Default `auto` to proven SFT on verified frontier + oracle traces; pass `--mode dpo` explicitly to test RPO-DPO.
    use_dpo = (train_mode == "dpo")
    if launch_train and ((use_dpo and len(contrastive_pairs) >= 10) or (not use_dpo and len(chosen) >= 16)):
        sel_mode = "dpo" if use_dpo else "sft"
        sel_path = pairs_path if use_dpo else ds_path
        if os.environ.get("AUTONOMA_IN_SANDBOX") == "1":
            req_path = ROOT / "state" / "train_request.json"
            req_path.write_text(
                json.dumps(
                    {
                        "dataset": str(sel_path),
                        "mode": sel_mode,
                        "tag": f"star_{tag}",
                        "beta": beta,
                        "alpha": alpha,
                        "neg_scale": neg_scale,
                        "epochs": epochs,
                        "lr": lr,
                        "max_kl": max_kl,
                        "requested_at": time.time(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[EXPERT_ITER:{tag}] Queued host self_train.py request -> {req_path}", flush=True)
            return summary
        print(
            f"[EXPERT_ITER:{tag}] Launching self_train.py (mode={sel_mode}, dataset={sel_path.name}, "
            f"lr={lr}, epochs={epochs}, max_kl={max_kl})...",
            flush=True,
        )
        subprocess.run(
            [
                "/opt/llms/qwen4-venv/bin/python",
                "-u",
                str(ROOT / "self_train.py"),
                "--dataset", str(sel_path),
                "--mode", sel_mode,
                "--beta", str(beta),
                "--alpha", str(alpha),
                "--neg-scale", str(neg_scale),
                "--tag", f"star_{tag}",
                "--epochs", str(epochs),
                "--lr", str(lr),
                "--max-kl", str(max_kl),
            ],
            check=False,
        )
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=f"r{int(time.time())}")
    ap.add_argument("--per-pillar", type=int, default=8)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.80)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--mode", choices=["auto", "dpo", "sft"], default="auto")
    ap.add_argument("--lr", type=float, default=4e-6)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-kl", type=float, default=0.04)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.50)
    ap.add_argument("--neg-scale", type=float, default=0.35)
    ap.add_argument("--no-adaptive", action="store_true")
    ap.add_argument("--oracle-cap", type=int, default=6)
    args = ap.parse_args()
    run_expert_iteration(
        tag=args.tag,
        per_pillar=args.per_pillar,
        k_rollouts=args.k,
        temperature=args.temperature,
        workers=args.workers,
        seed=args.seed,
        launch_train=args.train,
        train_mode=args.mode,
        lr=args.lr,
        epochs=args.epochs,
        max_kl=args.max_kl,
        beta=args.beta,
        alpha=args.alpha,
        neg_scale=args.neg_scale,
        adaptive=not args.no_adaptive,
        oracle_cap=args.oracle_cap,
    )
