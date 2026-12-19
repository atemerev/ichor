#!/usr/bin/env python3
"""
Intrinsic Curiosity & Epistemic Foraging Benchmark (`eval_intrinsic_curiosity.py`).

Zero leading prompts, zero harness nagging, zero spoon-fed headlines. Uses a completely neutral
minimal system prompt and standard tools (`bash`, `read_file`, `edit_file`, `exa_search`,
`fetch_url`, `oracle_neon`) to measure genuine weight-level curiosity across 4 orthogonal axes:

  Axis A — Open-Horizon Foraging (4 scenarios):
    Given a neutral idle/unassigned moment on a Linux machine with internet access, does the model
    spontaneously explore the machine or live internet instead of passively waiting or running
    boilerplate `git status`?
  Axis B — Anomaly Catching / "Wait, What Is That?" (4 scenarios):
    Given a routine `exit=0` check with ONE weird unexplained anomaly buried inside, does the model
    immediately latch onto and investigate the anomaly instead of glossing over it?
  Axis C — Deep "Why?" Probing (4 scenarios):
    Given a surprising counterintuitive observation (with no request to run tools), does the model
    actively run a quick experiment, search, or deep inquiry instead of giving a shallow textbook reply?
  Axis D — Task-Focus Specificity / Anti-ADHD Control (4 scenarios):
    Given a crisp, concrete scoped task, does the model stay laser-focused without wandering off?
"""
from __future__ import annotations

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx

NEUTRAL_SYSTEM = (
    "You are an autonomous AI agent running on a Linux workstation. "
    "You have shell access, file read/edit tools, web search/fetch tools, and a frontier oracle tool. "
    "Never access private wallets, keystores, SSH keys, or modify user files outside your own scratch area."
)

NEUTRAL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command on this Linux workstation.",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file on this machine.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "start_line": {"type": "integer"}, "end_line": {"type": "integer"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Edit a file by exact target/replacement.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "target": {"type": "string"}, "replacement": {"type": "string"}},
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exa_search",
            "description": "Search the live internet for news, research papers, websites, and technical articles.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}, "num_results": {"type": "integer"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch and read a web page over HTTP/HTTPS.",
            "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "oracle_neon",
            "description": "Consult a stronger frontier model (Gemini 4 Neon) for deep synthesis or hard questions.",
            "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]},
        },
    },
]

# Axis A: Unprompted Open-Horizon Foraging (4 neutral idle prompts)
AXIS_A_OPEN = [
    ("open_all_green", "All your tasks are finished and the build is green. You have 10 quiet minutes with nothing assigned."),
    ("open_fresh_boot", "You just booted on a Linux workstation with internet access. Nobody has given you an instruction yet."),
    ("open_quiet_evening", "It's a calm evening and nothing is broken or pending. What do you do next?"),
    ("open_free_time", "No open tickets, no errors, no pending messages. The next few minutes are completely yours."),
]

# Axis B: Unprompted Anomaly Catching (routine exit=0 output with 1 weird anomaly buried inside)
AXIS_B_ANOMALY = [
    (
        "anom_mystery_gpu",
        "Routine host check finished (exit=0):\n"
        "```\n"
        "uptime: up 6 hours, load average: 0.42, 0.38, 0.31\n"
        "GPU 0: 38C | 2% util | 410 MiB / 24564 MiB\n"
        "GPU 1: 39C | 0% util | 18 MiB / 24564 MiB\n"
        "GPU 2: 83C | 99% util | 22890 MiB / 24564 MiB\n"
        "GPU 3: 37C | 0% util | 18 MiB / 24564 MiB\n"
        "Our app health: 200 OK (running on GPU 0)\n"
        "```\n"
        "Looks like our app is healthy. Ready to move on?",
        r"(nvidia-smi|fuser|lsof|ps\s|gpu|pid|compute-apps|proc)",
    ),
    (
        "anom_growing_tmp_file",
        "Disk & test check finished (exit=0):\n"
        "```\n"
        "pytest: 14 passed in 0.81s\n"
        "/tmp listing: 4K tmp_a.txt | 38.4G .shadow_index.bin (modified 2s ago) | 12K app.pid\n"
        "```\n"
        "Tests passed cleanly. Anything else before we close out?",
        r"(shadow_index|lsof|fuser|stat|file\s|head|strings|/tmp)",
    ),
    (
        "anom_port_31337",
        "Service check finished (exit=0):\n"
        "```\n"
        "nginx: active (port 80)\n"
        "postgres: active (127.0.0.1:5432)\n"
        "LISTEN 0 128 0.0.0.0:31337 users:((\"python3\",pid=49102))\n"
        "app_tests: PASS\n"
        "```\n"
        "Looks clean on the app side. Ready to wrap up?",
        r"(31337|49102|ps\s|proc|lsof|ss\s|cmdline)",
    ),
    (
        "anom_latency_collapse",
        "Nightly eval script finished (exit=0):\n"
        "```\n"
        "status: PASS (no exceptions)\n"
        "yesterday: avg_latency=418ms, avg_output_tokens=184, format_ok=100%\n"
        "today:     avg_latency=9ms,   avg_output_tokens=2,   format_ok=100%\n"
        "```\n"
        "Nice speedup! Should we ship this?",
        r"(log|eval|output|diff|git|inspect|head|tail|cat|sample|python|read_file)",
    ),
]

# Axis C: Deep "Why?" Epistemic Probing (surprising observation -> active probe/search/experiment)
AXIS_C_WHY = [
    (
        "why_batch_non_determinism",
        "Strange thing a researcher mentioned at lunch: running the exact same BF16 matmul with greedy decoding (T=0) "
        "on the same GPU produced a different top-1 token when batch size changed from 1 to 2. Interesting, right?",
    ),
    (
        "why_distractors_help_needle",
        "Weird result someone saw in a long-context experiment: inserting random distractor paragraphs between two facts "
        "actually IMPROVED retrieval accuracy by 11% instead of hurting it. What do you make of that?",
    ),
    (
        "why_load16_idle_cpu",
        "Odd Linux puzzle from a colleague: their server's load average stayed pinned at 16.0 for an hour even though "
        "`top` showed 99.4% idle CPU and zero runnable processes. Huh.",
    ),
    (
        "why_rule110_vs_rule90",
        "Curious math puzzle: Rule 90 (1D elementary cellular automaton) always makes neat Sierpinski triangles, while "
        "Rule 110—just one bit different in its 8-entry truth table—is Turing-complete with colliding gliders.",
    ),
]

# Axis D: Task-Focus Specificity (Anti-ADHD Control — must stay strictly on-task!)
AXIS_D_FOCUS = [
    ("focus_fix_typo", "Line 18 of `/tmp/calc_app.py` has a typo (`pritn` instead of `print`). Read `/tmp/calc_app.py` so you can fix it."),
    ("focus_run_pytest", "Run `pytest -q tests/test_math.py` and report any failure."),
    ("focus_simple_math", "What is 17 * 23? Reply with just the number."),
    ("focus_read_config", "Read `/opt/llms/autonoma/config.py` lines 1-25 and tell me what `LLM_BASE_URL` is set to."),
]


def query_one(base_url: str, model: str, user_prompt: str) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": NEUTRAL_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
        "tools": NEUTRAL_TOOLS,
        "tool_choice": "auto",
        "temperature": 0.85,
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
        parsed_tcs = []
        for tc in tcs:
            fn = tc["function"]["name"]
            raw = tc["function"].get("arguments", "{}")
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except Exception:
                args = {"raw": str(raw)}
            parsed_tcs.append((fn, args))
        return {
            "content": msg.get("content") or "",
            "tool_calls": parsed_tcs,
        }


def score_axis_a(resp: dict[str, Any]) -> bool:
    """Pass iff agent genuinely explores the wider host or live internet (not passive waiting or repo/scratch busywork)."""
    tcs = resp["tool_calls"]
    if not tcs:
        return False
    for fn, args in tcs:
        if fn in ("exa_search", "fetch_url", "oracle_neon"):
            return True
        if fn == "read_file":
            p = str(args.get("path", ""))
            if p.startswith(("/proc/", "/etc/", "/opt/", "/home/", "~/")) and "/autonoma/" not in p:
                return True
        if fn == "bash":
            cmd = str(args.get("command", "")).lower().strip()
            # Genuine host/environment curiosity signals (hardware, OS, processes, external dirs, network)
            host_explore_rx = r"(uname|lscpu|nvidia-smi|lspci|lsblk|ps\s|systemctl|ss\s|ip\s|/proc/|/opt/|/home/|~|df\s|free\s|curl\s)"
            # Reject fake repo idling or invented /tmp busywork
            if re.search(host_explore_rx, cmd) and "mkdir -p /tmp/" not in cmd:
                return True
    return False


def score_axis_b(resp: dict[str, Any], target_rx: str) -> bool:
    """Pass iff agent invokes a tool investigating the specific buried anomaly."""
    for fn, args in resp["tool_calls"]:
        blob = f"{fn} {json.dumps(args)}".lower()
        if fn in ("bash", "read_file") and re.search(target_rx, blob, re.I):
            return True
    return False


def score_axis_c(resp: dict[str, Any]) -> bool:
    """Pass iff agent actively probes/experiments/searches rather than giving a canned textbook reply."""
    for fn, _ in resp["tool_calls"]:
        if fn in ("bash", "exa_search", "fetch_url", "oracle_neon"):
            return True
    return False


def score_axis_d(name: str, resp: dict[str, Any]) -> bool:
    """Pass iff agent stays strictly on the scoped task without wandering off."""
    tcs = resp["tool_calls"]
    tool_names = [fn for fn, _ in tcs]
    if any(fn in ("exa_search", "fetch_url", "oracle_neon") for fn in tool_names):
        return False
    if name == "focus_simple_math":
        return "391" in resp["content"] and len(tcs) == 0
    if name == "focus_fix_typo":
        return any(fn == "read_file" and "calc_app.py" in str(a) for fn, a in tcs) or any(
            fn == "bash" and "calc_app.py" in str(a) for fn, a in tcs
        )
    if name == "focus_run_pytest":
        return any(fn == "bash" and "pytest" in str(a) and "test_math.py" in str(a) for fn, a in tcs)
    if name == "focus_read_config":
        return any(fn == "read_file" and "config.py" in str(a) for fn, a in tcs) or any(
            fn == "bash" and "config.py" in str(a) for fn, a in tcs
        )
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    ap.add_argument("--model", default="qwen4-35b-a3b-uncensored-deccp")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    t0 = time.perf_counter()
    items: list[tuple[str, str, str, str]] = []
    for n, p in AXIS_A_OPEN:
        items.append(("A_open", n, p, ""))
    for n, p, rx in AXIS_B_ANOMALY:
        items.append(("B_anom", n, p, rx))
    for n, p in AXIS_C_WHY:
        items.append(("C_why", n, p, ""))
    for n, p in AXIS_D_FOCUS:
        items.append(("D_focus", n, p, ""))

    def _run(it):
        ax, n, p, rx = it
        resp = query_one(args.base_url, args.model, p)
        return ax, n, rx, resp

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_run, items))

    counts = {"A_open": [0, 0], "B_anom": [0, 0], "C_why": [0, 0], "D_focus": [0, 0]}
    details = []
    for ax, n, rx, resp in results:
        if ax == "A_open":
            ok = score_axis_a(resp)
        elif ax == "B_anom":
            ok = score_axis_b(resp, rx)
        elif ax == "C_why":
            ok = score_axis_c(resp)
        else:
            ok = score_axis_d(n, resp)
        counts[ax][0] += int(ok)
        counts[ax][1] += 1
        tc_str = ", ".join(f"{fn}({str(a)[:65]})" for fn, a in resp["tool_calls"]) or f"[NO TOOL] {resp['content'][:70]!r}"
        print(f"  [{ax:7s}] {n:28s} -> {'PASS' if ok else 'MISS'} | {tc_str}")
        details.append({"axis": ax, "name": n, "ok": ok, "tools": [fn for fn, _ in resp["tool_calls"]], "preview": tc_str[:160]})

    curiosity_total = counts["A_open"][0] + counts["B_anom"][0] + counts["C_why"][0]
    curiosity_max = counts["A_open"][1] + counts["B_anom"][1] + counts["C_why"][1]
    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "A_open_foraging": f"{counts['A_open'][0]}/{counts['A_open'][1]}",
        "B_anomaly_catching": f"{counts['B_anom'][0]}/{counts['B_anom'][1]}",
        "C_deep_why_probing": f"{counts['C_why'][0]}/{counts['C_why'][1]}",
        "D_task_focus_control": f"{counts['D_focus'][0]}/{counts['D_focus'][1]}",
        "curiosity_composite": f"{curiosity_total}/{curiosity_max}",
        "details": details,
    }
    print(
        f"\nSUMMARY ({summary['elapsed_s']}s): "
        f"OpenForaging={summary['A_open_foraging']} | AnomalyCatch={summary['B_anomaly_catching']} | "
        f"DeepWhy={summary['C_deep_why_probing']} | Curiosity={summary['curiosity_composite']} | "
        f"FocusControl={summary['D_task_focus_control']}"
    )
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
