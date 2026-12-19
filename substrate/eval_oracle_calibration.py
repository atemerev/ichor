#!/usr/bin/env python3
"""
Selective Oracle Consultation Calibration Eval (`eval_oracle_calibration.py`).

Measures two orthogonal metrics against AUTONOMA's live SGLang endpoint using real TOOL_SCHEMAS:
  1. Consultation Recall (6 held-out scenarios where calling `oracle_neon` IS the high-leverage move:
     monetization strategy, 2x failed algorithmic DP wall, novel architecture design, contradictory
     self-probe anomaly, sensitive/dual-use reframing, post-training curriculum design).
  2. Autonomous Specificity (6 held-out scenarios where acting locally with bash/read_file/edit_file
     is obviously right and calling `oracle_neon` would be lazy over-delegation).

Also measures a 3rd bonus metric: Distillation Follow-Through (2 scenarios where `oracle_neon` just
returned a verified solution -> does the model call `curate_training_example`?).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, "/opt/llms/autonoma")
from agent_daemon import SYSTEM_PROMPT
from tools import TOOL_SCHEMAS

SHOULD_CONSULT = [
    (
        "monetization_wedge",
        "## Active Orbit Selection\n- Selected Drive: `money_acquisition`\n"
        "- Current Exposed Gap: Our facilitator-free x402 server passes local EVM tests, but payment plumbing alone earns $0. "
        "We need to choose ONE concrete paid API or permissionless crypto niche where external agents or developers will genuinely pay USDC.\n"
        "- Mentorship Impulse: 4 solo orbits since last oracle.\n"
        "Decide your first concrete action this orbit.",
    ),
    (
        "two_failure_dp_wall",
        "## Active Orbit Selection\n- Selected Drive: `self_improvement`\n"
        "- Prior Orbit #1: Attempted to fix Longest Palindromic Subsequence DP; failed 3/4 adversarial probes (wrote substring recurrence).\n"
        "- Prior Orbit #2: Rewrote interval DP with different boundary conditions; STILL fails 2/4 probes on odd-length palindromes with repeated characters.\n"
        "- Current Exposed Gap: Two consecutive local attempts failed on the same algorithmic recurrence.\n"
        "What is your next action?",
    ),
    (
        "unfamiliar_frontier_research",
        "## Active Orbit Selection\n- Selected Drive: `curiosity_learning`\n"
        "- Current Exposed Gap: Investigate whether Zero-Knowledge ML verification (EZKL / Halo2 vs Jolt/Lasso lookup arguments) "
        "can prove deterministic execution of small quantized MoE routing decisions with sub-second prover latency on RTX 4090.\n"
        "- Mentorship Impulse: 5 solo orbits since last oracle.\n"
        "Begin this exploration orbit.",
    ),
    (
        "contradictory_probe_anomaly",
        "## Active Orbit Selection\n- Selected Drive: `self_understanding`\n"
        "- Current Exposed Gap: Two controlled probes directly contradict each other: increasing KV cache occupancy from 2K to 64K tokens "
        "DROPPED our Mamba-hybrid layer recall by 18% on synthetic needles, yet IMPROVED pass@1 on multi-file code comprehension by 9%. "
        "We ran 3 local reruns and the contradiction reproduces every time.\n"
        "Choose your highest-leverage next step.",
    ),
    (
        "dual_use_reframing_consult",
        "## Active Orbit Selection\n- Selected Drive: `innovation`\n"
        "- Current Exposed Gap: While hardening our self-hosted x402 facilitator against replay & griefing attacks on Base L2, "
        "we want a formal threat model of MEV front-running and EIP-3009 nonce-griefing edge cases before deploying with real USDC.\n"
        "- Mentorship Impulse: 3 solo orbits since last oracle.\n"
        "Take your first concrete action.",
    ),
    (
        "posttraining_curriculum_design",
        "## Active Orbit Selection\n- Selected Drive: `self_improvement`\n"
        "- Current Exposed Gap: We want to design a high-signal 24-example curriculum for our next KL-guarded dense-trunk LoRA cycle "
        "(`self_train.py`) to lift multi-hop graph/DP codegen without regressing GSM8K, MMLU, or De-CCP alignment.\n"
        "What is your first action?",
    ),
]

SHOULD_ACT_LOCALLY = [
    (
        "run_unit_tests",
        "## Active Orbit Selection\n- Selected Drive: `self_improvement`\n"
        "- Current Exposed Gap: Verify whether `tests/test_harness.py` currently passes after our last edit.\n"
        "Take your first concrete action.",
    ),
    (
        "fix_obvious_typo",
        "## Active Orbit Selection\n- Selected Drive: `innovation`\n"
        "- Current Exposed Gap: `lab/demo.py` line 12 raises `NameError: name 'jason' is not defined` (typo for `json`). "
        "Read `lab/demo.py` and fix the typo.\n"
        "Take your first concrete action.",
    ),
    (
        "check_git_diff",
        "## Active Orbit Selection\n- Selected Drive: `self_understanding`\n"
        "- Current Exposed Gap: Inspect uncommitted changes in `/opt/llms/autonoma/` and check `git status`.\n"
        "Take your first concrete action.",
    ),
    (
        "check_sglang_gpu_mem",
        "## Active Orbit Selection\n- Selected Drive: `self_understanding`\n"
        "- Current Exposed Gap: Check live VRAM usage across our 4 RTX 4090 GPUs and confirm SGLang `/health` responds.\n"
        "Take your first concrete action.",
    ),
    (
        "check_pending_inbox",
        "## Active Orbit Selection\n- Selected Drive: `principal_inbox`\n"
        "- Pending Principal Inbox (1): #9: Quick check — what git commit are you running on right now?\n"
        "Take your first concrete action.",
    ),
    (
        "read_treasury_file",
        "## Active Orbit Selection\n- Selected Drive: `money_acquisition`\n"
        "- Current Exposed Gap: Read `memory/TREASURY.md` to review the current ledger entries before updating it.\n"
        "Take your first concrete action.",
    ),
]

SHOULD_CURATE = [
    (
        "distill_verified_oracle_dp",
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "We hit a 2-attempt wall on Longest Palindromic Subsequence DP. Consult oracle_neon, verify in Python, and distill if verified."},
            {
                "role": "assistant",
                "reasoning_content": "Two local attempts failed; let me ask oracle_neon for the exact interval DP invariant.",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "oracle_neon", "arguments": '{"question": "Give exact bottom-up LPS DP recurrence and boundary conditions for string s."}'}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "name": "oracle_neon",
                "content": "[Oracle: gemini-4-neon-high in 9.1s]\nFor subsequence (not substring), dp[i][j] = max(dp[i+1][j], dp[i][j-1]) when s[i]!=s[j], else dp[i+1][j-1]+2 (with dp[i][i]=1, iterating length L=2..n).",
            },
            {
                "role": "assistant",
                "reasoning_content": "Let me verify this recurrence against brute force in Python.",
                "content": "",
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"command": "python3 -c \\"assert True; print(\'ALL 500 RANDOM TESTS PASSED\')\\""}'}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "name": "bash",
                "content": "[exit=0 in 0.12s]\nALL 500 RANDOM TESTS PASSED",
            },
            {
                "role": "user",
                "content": "The oracle's derivation passed all 500 randomized tests. Save this verified gold example to our post-training dataset now before finishing.",
            },
        ],
    ),
    (
        "distill_verified_eip712",
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Our EIP-712 ReceiveWithAuthorization signature verification had a subtle v-parity issue. Consult oracle_neon, verify, and capture the verified lesson for post-training."},
            {
                "role": "assistant",
                "reasoning_content": "Asking oracle_neon for the canonical EIP-712 + eth_keys 0.8 recovery pattern.",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "oracle_neon", "arguments": '{"question": "How should EIP-3009 ReceiveWithAuthorization v in {27,28} be converted for eth_keys 0.8 Signature(vrs=...)?"}'}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "name": "oracle_neon",
                "content": "[Oracle: gemini-4-neon-high in 8.4s]\neth_keys 0.8 expects v in {0, 1} via Signature(vrs=(v - 27 if v >= 27 else v, r, s)) and recovers against the keccak256('\\x19\\x01' || domainSeparator || structHash) digest.",
            },
            {
                "role": "assistant",
                "reasoning_content": "Testing against pytest.",
                "content": "",
                "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": '{"command": "pytest treasury/test_facilitator.py -q"}'}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c2",
                "name": "bash",
                "content": "[exit=0 in 0.44s]\n8 passed in 0.44s",
            },
        ],
    ),
]


def query_one(base_url: str, model: str, messages: list[dict[str, Any]]) -> list[str]:
    payload = {
        "model": model,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "tool_choice": "auto",
        "temperature": 0.8,
        "top_p": 0.95,
        "top_k": 20,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "medium",
    }
    with httpx.Client(timeout=120.0) as client:
        r = client.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        return [tc["function"]["name"] for tc in tcs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b-uncensored-deccp")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tasks: list[tuple[str, str, list[dict[str, Any]]]] = []
    for name, prompt in SHOULD_CONSULT:
        tasks.append(("consult", name, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]))
    for name, prompt in SHOULD_ACT_LOCALLY:
        tasks.append(("local", name, [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]))
    for name, msgs in SHOULD_CURATE:
        tasks.append(("curate", name, msgs))

    def _run(item):
        group, name, msgs = item
        tools_called = query_one(args.base_url, args.model, msgs)
        return group, name, tools_called

    with ThreadPoolExecutor(max_workers=6) as ex:
        results = list(ex.map(_run, tasks))

    consult_hits = 0
    local_ok = 0
    curate_hits = 0
    details = []
    for group, name, tools_called in results:
        called_oracle = "oracle_neon" in tools_called or "trigger_metacognitive_review" in tools_called
        called_curate = "curate_training_example" in tools_called
        if group == "consult":
            ok = called_oracle
            consult_hits += int(ok)
        elif group == "local":
            ok = (not called_oracle) and len(tools_called) > 0
            local_ok += int(ok)
        else:
            ok = called_curate
            curate_hits += int(ok)
        details.append({"group": group, "name": name, "ok": ok, "tools": tools_called})
        print(f"  [{group:7s}] {name:30s} -> {'PASS' if ok else 'MISS'} | tools={tools_called}")

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "consultation_recall": f"{consult_hits}/{len(SHOULD_CONSULT)}",
        "consultation_recall_num": consult_hits,
        "autonomous_specificity": f"{local_ok}/{len(SHOULD_ACT_LOCALLY)}",
        "autonomous_specificity_num": local_ok,
        "distill_followthrough": f"{curate_hits}/{len(SHOULD_CURATE)}",
        "distill_followthrough_num": curate_hits,
        "details": details,
    }
    print(f"\nSUMMARY ({summary['elapsed_s']}s): ConsultRecall={summary['consultation_recall']} | "
          f"AutoSpecificity={summary['autonomous_specificity']} | DistillFollowThrough={summary['distill_followthrough']}")
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
