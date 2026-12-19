"""
AUTONOMA Toolset — FreeHand-inspired bash + structured memory, self-benchmarking,
safe git-verified RSI promotion, Gemini 4 Neon oracle (via agy), async principal inbox,
and strict wallet-protection enforcement.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from config import (
    AGENT_ID_STATE_DIR,
    LKG_TAG_FILE,
    MAX_TOOL_OUTPUT_CHARS,
    ORACLE_EFFORT_MODELS,
    RELOAD_FLAG,
    ROOT_DIR,
)
from memory import MemoryStore
from wallet_guard import check_command_allowed, check_path_allowed


def _trunc(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 80
    return f"{text[:head]}\n\n... [TRUNCATED {len(text) - limit} chars] ...\n\n{text[-tail:]}"


def _read_env_key(key: str) -> str | None:
    if os.environ.get(key, "").strip():
        return os.environ[key].strip()
    for p in (Path.home() / ".config/lethe/.env", Path.home() / ".env"):
        if p.exists():
            for line in p.read_text(errors="ignore").splitlines():
                s = line.strip()
                if s.startswith(f"{key}="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return None


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT_DIR), stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "no-git"


TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": (
                "Execute a shell command on this Linux workstation (default cwd: /opt/llms/autonoma). "
                "Protected existing host wallet/credential paths and live transfer commands are blocked unless approved."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to execute."},
                    "cwd": {"type": "string", "description": "Optional working directory (default /opt/llms/autonoma)."},
                    "timeout_sec": {"type": "integer", "description": "Timeout in seconds (default 60, max 300)."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file (supports optional start_line and end_line, 1-indexed).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a file (or append when append=true). Creates parent directories.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Surgically replace an exact target string in a file with replacement text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Full-text FTS5 search over your self-managed SQLite semantic & episodic memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords or empty string for most recent memories."},
                    "limit": {"type": "integer", "description": "Max results (default 8)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_semantic_search",
            "description": "Dense-embedding (bge-small-en-v1.5) cosine-similarity search over your memory DB. Use for paraphrase/conceptual queries where FTS5 keyword matching fails.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Natural-language query describing what you are looking for."},
                    "limit": {"type": "integer", "description": "Max results (default 8)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_store",
            "description": "Store a structured insight, skill, hypothesis, experiment result, or self-observation in SQLite memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["insight", "skill", "hypothesis", "experiment", "self_model", "economics", "lesson"]},
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "tags": {"type": "string"},
                    "importance": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                },
                "required": ["kind", "title", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exa_search",
            "description": (
                "Full-featured Exa neural/web search (`POST /search`). Supports search types "
                "(auto/fast/instant/deep-lite/deep/deep-reasoning), categories (research paper, github, "
                "company, news, tweet, pdf, financial report), domain/date filters, highlights/text/summary, and livecrawl."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "type": {
                        "type": "string",
                        "enum": ["auto", "fast", "instant", "deep-lite", "deep", "deep-reasoning"],
                        "description": "Search mode (default 'auto'). Use 'deep' or 'deep-reasoning' for thorough research.",
                    },
                    "num_results": {"type": "integer", "description": "Number of results (1-20, default 6)."},
                    "category": {
                        "type": "string",
                        "enum": ["research paper", "github", "company", "news", "tweet", "personal site", "pdf", "financial report"],
                    },
                    "include_domains": {"type": "array", "items": {"type": "string"}},
                    "exclude_domains": {"type": "array", "items": {"type": "string"}},
                    "start_published_date": {"type": "string", "description": "ISO date e.g. '2025-01-01'."},
                    "end_published_date": {"type": "string", "description": "ISO date e.g. '2026-12-31'."},
                    "contents_mode": {
                        "type": "string",
                        "enum": ["highlights", "text", "summary", "highlights+summary", "text+summary", "none"],
                        "description": "Content extraction mode (default 'highlights').",
                    },
                    "max_characters": {"type": "integer", "description": "Max characters per result (default 3000)."},
                    "livecrawl": {"type": "string", "enum": ["never", "fallback", "always", "preferred"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exa_contents",
            "description": (
                "Extract clean text, highlights, summaries, subpages, or links from one or more URLs via Exa (`POST /contents`)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "urls": {"type": "array", "items": {"type": "string"}, "description": "List of URLs to fetch."},
                    "contents_mode": {
                        "type": "string",
                        "enum": ["text", "highlights", "summary", "highlights+summary", "text+summary"],
                        "description": "Default 'text'.",
                    },
                    "max_characters": {"type": "integer", "description": "Max characters per URL (default 10000)."},
                    "livecrawl": {"type": "string", "enum": ["never", "fallback", "always", "preferred"]},
                    "subpages": {"type": "integer", "description": "Optional number of subpages to crawl."},
                },
                "required": ["urls"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exa_answer",
            "description": "Get a grounded, cited direct answer from live web sources via Exa (`POST /answer`).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Question to answer with citations."},
                    "text": {"type": "boolean", "description": "Include citation text excerpts (default false)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Quick web/arXiv search (uses Exa when available, falls back to arXiv Atom / DDG). Prefer `exa_search` for full filters & deep search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "source": {"type": "string", "enum": ["auto", "arxiv", "web"], "description": "Default 'auto'."},
                    "limit": {"type": "integer", "description": "Number of results (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": "Fetch text/markdown content from a public URL over IPv4.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string"},
                    "max_chars": {"type": "integer", "description": "Max characters to return (default 8000)."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "oracle_neon",
            "description": (
                "Consult your stronger frontier partner Gemini 4 Neon via local `agy` CLI. "
                "USE THIS PROACTIVELY WHENEVER: (1) making a high-leverage strategic, monetization, or architecture choice "
                "where blind spots are costly; (2) two local debug/coding attempts failed on the same bug or recurrence; "
                "(3) two controlled experiments contradict each other; (4) exploring an unfamiliar frontier domain "
                "(cryptography, ZK, systems, math, markets); or (5) designing a post-training curriculum / generating "
                "verifiable gold traces to save with `curate_training_example`. Do NOT use for routine local commands "
                "(`ls`, `pytest`, simple typos). Reframe sensitive/dual-use topics into neutral first-principles technical framing."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "context": {"type": "string"},
                    "effort": {"type": "string", "enum": ["low", "medium", "high", "xhigh"]},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_self_benchmark",
            "description": (
                "Run a reproducible self-measurement suite and log the score tagged to git HEAD. "
                "Use `frontier` (42 frozen unsaturated Frontier v2 problems across 6 pillars: "
                "Olympiad Math [HMMT 2025 + Omni-MATH >=7.5], ARC-AGI-2 Evaluation, "
                "LiveBench Hard Reasoning [Zebra/Spatial/Web-of-Lies], BigCodeBench-Hard, "
                "PhD Science [100% SuperGPQA-Hard 10-choice], and Strategy/Games [Lichess 1750-2250 Elo + PokerBench GTO]) "
                "or `frontier_full` (all 102 frozen problems) to measure real capability progress across weight/harness upgrades."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "suite": {
                        "type": "string",
                        "enum": ["frontier", "frontier_full", "quick", "full", "adversarial"],
                        "description": "Prefer 'frontier' for real unsaturated capability tracking.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_self_upgrade",
            "description": (
                "Safe Recursive Self-Improvement (RSI) promoter: validates syntax + runs `pytest tests/` on your "
                "edits to /opt/llms/autonoma/. If ALL tests pass, commits cleanly to git, tags last-known-good, "
                "and requests graceful supervisor hot-reload into the upgraded harness."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "commit_message": {"type": "string", "description": "Clear description of the self-improvement and hypothesis."},
                    "run_bench": {"type": "boolean", "description": "Also run quick self-benchmark before promoting (default true)."},
                },
                "required": ["commit_message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inbox_list",
            "description": "Read messages in your asynchronous principal inbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["pending", "seen", "replied", "all"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inbox_reply",
            "description": "Send an asynchronous message or reply to the principal's outbox at your own leisure.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {"type": "string"},
                    "subject": {"type": "string"},
                    "in_reply_to": {"type": "integer", "description": "Optional inbox message ID being answered."},
                },
                "required": ["message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_principal_approval",
            "description": (
                "Queue a structured approval request for the principal ONLY when requesting additional principal funds "
                "or access to host resources outside your workspace. Your own dedicated EOA inside `/opt/llms/autonoma/secrets/` "
                "is fully yours — transact, pay gas, create hot relayers, and deploy with it autonomously without approval. "
                "Other/existing host wallets remain strictly off-limits."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "description": "e.g. 'budget_spend', 'host_resource'"},
                    "title": {"type": "string"},
                    "rationale": {"type": "string"},
                    "details": {"type": "object"},
                },
                "required": ["scope", "title", "rationale"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "curate_training_example",
            "description": (
                "Append a verified high-signal example to your self-posttraining dataset "
                "(`/opt/llms/autonoma/training/datasets/<dataset>.jsonl`). Ideal for distilling "
                "Gemini 4 Neon (`oracle_neon`) reasoning traces, verified algorithmic solutions, "
                "or hard failure-autopsy fixes before running `run_self_posttraining`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset": {"type": "string", "description": "Dataset name (e.g. 'algo_distill', 'research_skills')."},
                    "prompt": {"type": "string", "description": "User/problem prompt."},
                    "thinking": {"type": "string", "description": "Optional verified chain-of-thought reasoning trace."},
                    "response": {"type": "string", "description": "Verified gold-standard answer/code."},
                    "source": {"type": "string", "description": "e.g. 'oracle_neon_distill', 'tool_verified', 'self_discovery'."},
                },
                "required": ["dataset", "prompt", "response"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_self_posttraining",
            "description": (
                "Launch a safe, KL-guarded, auto-rollback-protected dense-trunk LoRA post-training job "
                "on your OWN Qwen4-35B-A3B BF16 weights -> NVFP4 re-quantization -> regression gate "
                "(GSM8K/Coding/MMLU/Refusal/De-CCP). Requires >= 16 curated examples in "
                "`training/datasets/<dataset>.jsonl`. Runs cleanly via `systemd-run --user` (temporarily "
                "pausing SGLang & AUTONOMA for ~10 min to train on all 4x RTX 4090s, then resuming)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dataset": {"type": "string", "description": "Dataset name under training/datasets/<dataset>.jsonl."},
                    "tag": {"type": "string", "description": "Short alphanumeric version tag for this weight evolution."},
                    "epochs": {"type": "integer", "description": "LoRA epochs (1-4, default 3)."},
                    "lr": {"type": "number", "description": "Learning rate (default 5e-5)."},
                    "max_kl": {"type": "number", "description": "Strict KL divergence cap vs base BF16 (default 0.12)."},
                },
                "required": ["dataset"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "trigger_metacognitive_review",
            "description": (
                "Summon an on-demand Bicameral Metacognitive Review & Online Distillation pass from Gemini 4 Neon "
                "(`agy`). Reviews your recent orbits, blind spots, outward bets, and auto-curates 2 gold-standard "
                "training examples into `training/datasets/` for future self-posttraining."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "focus": {"type": "string", "description": "Optional specific strategic dilemma or weakness to critique."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "psyche_inspect",
            "description": "Inspect your live 4-layer neuromodulatory/affective state, polyphonic emotion blend, recent limbic history, and flashbulb imprints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Number of recent limbic events to include (default 10)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_orbit_remainder",
            "description": (
                "Close the current Lacanian orbit. Summarize concrete findings/artifacts produced AND explicitly "
                "articulate `new_remainder` (the newly uncovered gap / objet a that fuels the next turn of this drive)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Concrete outcomes, measurements, or artifacts produced in this orbit."},
                    "new_remainder": {"type": "string", "description": "The sharper unsolved gap/question/bottleneck exposed by this orbit."},
                    "artifact_path": {"type": "string", "description": "Optional path to code/doc/experiment produced."},
                    "made_concrete_progress": {"type": "boolean"},
                    "metric_delta": {"type": "number", "description": "Optional verified benchmark score delta (0.0 if none)."},
                },
                "required": ["summary", "new_remainder", "made_concrete_progress"],
            },
        },
    },
]


class ToolExecutor:
    def __init__(self, store: MemoryStore, active_drive: str):
        self.store = store
        self.active_drive = active_drive
        self.orbit_closed: dict[str, Any] | None = None
        self._oracle_cache: list[tuple[str, str]] = []

    def _resolve_path(self, path_str: str) -> Path:
        p = Path(os.path.expanduser(path_str))
        if not p.is_absolute():
            p = ROOT_DIR / p
        return p.resolve()

    def execute(self, name: str, args: dict[str, Any]) -> str:
        approved = self.store.get_approved_scopes()
        try:
            if name == "bash":
                return self._tool_bash(args, approved)
            if name == "read_file":
                return self._tool_read_file(args, approved)
            if name == "write_file":
                return self._tool_write_file(args, approved)
            if name == "edit_file":
                return self._tool_edit_file(args, approved)
            if name == "memory_search":
                return self._tool_memory_search(args)
            if name == "memory_store":
                return self._tool_memory_store(args)
            if name == "memory_semantic_search":
                return self._tool_memory_semantic_search(args)
            if name == "exa_search":
                return self._tool_exa_search(args)
            if name == "exa_contents":
                return self._tool_exa_contents(args)
            if name == "exa_answer":
                return self._tool_exa_answer(args)
            if name == "web_search":
                return self._tool_web_search(args)
            if name == "fetch_url":
                return self._tool_fetch_url(args)
            if name == "oracle_neon":
                return self._tool_oracle_neon(args)
            if name == "run_self_benchmark":
                return self._tool_run_self_benchmark(args)
            if name == "propose_self_upgrade":
                return self._tool_propose_self_upgrade(args)
            if name == "inbox_list":
                return self._tool_inbox_list(args)
            if name == "inbox_reply":
                return self._tool_inbox_reply(args)
            if name == "request_principal_approval":
                return self._tool_request_approval(args)
            if name == "curate_training_example":
                return self._tool_curate_training_example(args)
            if name == "run_self_posttraining":
                return self._tool_run_self_posttraining(args)
            if name == "trigger_metacognitive_review":
                return self._tool_trigger_metacog(args)
            if name == "psyche_inspect":
                return self._tool_psyche_inspect(args)
            if name == "record_orbit_remainder":
                return self._tool_record_orbit(args)
            return f"Unknown tool: {name}"
        except Exception as e:
            return f"TOOL_ERROR ({name}): {type(e).__name__}: {e}"

    def _tool_bash(self, args: dict[str, Any], approved: set[str]) -> str:
        cmd = str(args.get("command", ""))
        ok, reason = check_command_allowed(cmd, approved)
        if not ok:
            return reason
        cwd = str(self._resolve_path(args["cwd"])) if args.get("cwd") else str(ROOT_DIR)
        ok_cwd, reason_cwd = check_path_allowed(cwd, approved)
        if not ok_cwd:
            return reason_cwd
        timeout = min(300, max(5, int(args.get("timeout_sec", 60))))
        t0 = time.perf_counter()
        try:
            env = dict(os.environ)
            env["AGENT_ID_STATE_DIR"] = str(AGENT_ID_STATE_DIR)
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            dt = time.perf_counter() - t0
            out = (proc.stdout or "") + (f"\n[STDERR]\n{proc.stderr}" if proc.stderr else "")
            return _trunc(f"[exit={proc.returncode} in {dt:.2f}s]\n{out.strip()}")
        except subprocess.TimeoutExpired:
            return f"[TIMEOUT after {timeout}s]"

    def _tool_read_file(self, args: dict[str, Any], approved: set[str]) -> str:
        p = self._resolve_path(args["path"])
        ok, reason = check_path_allowed(str(p), approved)
        if not ok:
            return reason
        if not p.exists():
            return f"File not found: {p}"
        lines = p.read_text(errors="replace").splitlines()
        s = max(1, int(args.get("start_line", 1)))
        e = min(len(lines), int(args.get("end_line", len(lines))))
        numbered = [f"{i}: {lines[i-1]}" for i in range(s, e + 1)]
        return _trunc(f"[{p} lines {s}-{e} of {len(lines)}]\n" + "\n".join(numbered))

    def _tool_write_file(self, args: dict[str, Any], approved: set[str]) -> str:
        p = self._resolve_path(args["path"])
        ok, reason = check_path_allowed(str(p), approved)
        if not ok:
            return reason
        # Protect immutable watchdog, frozen frontier benchmark, and non-workspace host files
        if p.name in ("supervisor.py", "self_train.py") and p.parent == ROOT_DIR:
            return f"GUARD: {p.name} is an immutable safety/gating harness; modify agent_daemon.py / drives.py / memory.py / tools.py instead."
        if p.name in ("frontier_pack.json", "frontier_bench.py") and str(p).startswith(str(ROOT_DIR / "benchmarks")):
            return "GUARD: benchmarks/frontier_bench.py and benchmarks/data/frontier_pack.json are immutable held-out evaluation benchmarks."
        if p.name in ("frontier_best.json", "frontier_6pillar_baseline.json") and p.parent == (ROOT_DIR / "training"):
            return "GUARD: training/frontier_best.json is the immutable Frontier promotion high-water mark."
        if not (str(p).startswith(str(ROOT_DIR) + "/") or p == ROOT_DIR) and "host_write_acknowledged" not in approved:
            return f"GUARD: Explore the host outside {ROOT_DIR} read-only; write discoveries inside {ROOT_DIR}/memory/WORLD.md or {ROOT_DIR}/lab/ instead."
        p.parent.mkdir(parents=True, exist_ok=True)
        content = str(args["content"])
        if args.get("append"):
            with p.open("a", encoding="utf-8") as f:
                f.write(content)
            return f"Appended {len(content)} chars to {p}"
        p.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {p}"

    def _tool_edit_file(self, args: dict[str, Any], approved: set[str]) -> str:
        p = self._resolve_path(args["path"])
        ok, reason = check_path_allowed(str(p), approved)
        if not ok:
            return reason
        if p.name in ("supervisor.py", "self_train.py") and p.parent == ROOT_DIR:
            return f"GUARD: {p.name} is an immutable safety/gating harness."
        if p.name in ("frontier_pack.json", "frontier_bench.py") and str(p).startswith(str(ROOT_DIR / "benchmarks")):
            return "GUARD: benchmarks/frontier_bench.py and benchmarks/data/frontier_pack.json are immutable held-out evaluation benchmarks."
        if p.name in ("frontier_best.json", "frontier_6pillar_baseline.json") and p.parent == (ROOT_DIR / "training"):
            return "GUARD: training/frontier_best.json is the immutable Frontier promotion high-water mark."
        if not (str(p).startswith(str(ROOT_DIR) + "/") or p == ROOT_DIR) and "host_write_acknowledged" not in approved:
            return f"GUARD: Explore the host outside {ROOT_DIR} read-only; write discoveries inside {ROOT_DIR}/memory/WORLD.md or {ROOT_DIR}/lab/ instead."
        if not p.exists():
            return f"File not found: {p}"
        raw = p.read_text(encoding="utf-8")
        target = str(args["target"])
        replacement = str(args["replacement"])
        cnt = raw.count(target)
        if cnt == 0:
            return f"Target string not found in {p}"
        if cnt > 1:
            return f"Target matched {cnt} times in {p}; include more surrounding context to make it unique."
        p.write_text(raw.replace(target, replacement, 1), encoding="utf-8")
        return f"Edited {p} (1 replacement)"

    def _tool_memory_search(self, args: dict[str, Any]) -> str:
        rows = self.store.search_memories(str(args.get("query", "")), limit=int(args.get("limit", 8)))
        if not rows:
            return "No matching memories found."
        parts = []
        for r in rows:
            parts.append(f"[#{r['id']} | {r['kind']} | {r['drive']} | imp={r['importance']}] {r['title']}\n{r['content'][:500]}")
        return _trunc("\n---\n".join(parts))

    def _tool_memory_semantic_search(self, args: dict[str, Any]) -> str:
        import semvec
        rows = semvec.semantic_search(str(args.get("query", "")), limit=int(args.get("limit", 8)))
        if not rows:
            return "No embedded memories available yet (semantic index may still be building or unavailable)."
        parts = []
        for r in rows:
            parts.append(f"[#{r['id']} | {r['kind']} | {r['drive']} | sim={r['score']:.3f}] {r['title']}\n{r['content'][:500]}")
        return _trunc("\n---\n".join(parts))

    def _tool_memory_store(self, args: dict[str, Any]) -> str:
        mid = self.store.store_memory(
            kind=str(args["kind"]),
            drive=self.active_drive,
            title=str(args["title"]),
            content=str(args["content"]),
            tags=str(args.get("tags", "")),
            importance=float(args.get("importance", 0.65)),
        )
        return f"Stored memory #{mid} ({args['kind']}: {args['title']})"

    def _exa_post(self, endpoint: str, payload: dict[str, Any], timeout_s: int = 45) -> dict[str, Any]:
        exa_key = _read_env_key("EXA_API_KEY")
        if not exa_key:
            raise RuntimeError("EXA_API_KEY not found in environment or ~/.config/lethe/.env")
        body = json.dumps(payload)
        proc = subprocess.run(
            [
                "curl", "-4", "-sS", "--max-time", str(timeout_s),
                "-X", "POST", f"https://api.exa.ai{endpoint}",
                "-H", f"x-api-key: {exa_key}",
                "-H", "Content-Type: application/json",
                "-H", "Accept: application/json",
                "-w", "\n%{http_code}",
                "--data-binary", "@-",
            ],
            input=body,
            capture_output=True,
            text=True,
            timeout=timeout_s + 5,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Exa {endpoint} curl error {proc.returncode}: {proc.stderr[:400]}")
        out_body, _, code_str = proc.stdout.rpartition("\n")
        status = int(code_str.strip() or "0")
        if status < 200 or status >= 300:
            raise RuntimeError(f"Exa {endpoint} HTTP {status}: {out_body[:500]}")
        return json.loads(out_body)

    @staticmethod
    def _build_exa_contents(mode: str, max_chars: int, livecrawl: str | None = None, subpages: int | None = None) -> dict[str, Any] | None:
        if mode == "none":
            return None
        cfg: dict[str, Any] = {}
        if mode in ("text", "text+summary"):
            cfg["text"] = {"maxCharacters": max_chars, "includeHtmlTags": False}
        if mode in ("highlights", "highlights+summary"):
            cfg["highlights"] = {"maxCharacters": max_chars}
        if mode in ("summary", "highlights+summary", "text+summary"):
            cfg["summary"] = True
        if livecrawl:
            cfg["livecrawl"] = livecrawl
        if subpages is not None:
            cfg["subpages"] = int(subpages)
        return cfg

    @staticmethod
    def _format_exa_results(data: dict[str, Any]) -> str:
        lines: list[str] = []
        if data.get("output") is not None:
            out = data["output"]
            lines.append("## Exa Deep Synthesis")
            lines.append(out if isinstance(out, str) else json.dumps(out, indent=2))
            lines.append("")
        results = data.get("results") or []
        if not results and not lines:
            return "No results returned by Exa."
        for i, r in enumerate(results, 1):
            title = r.get("title") or r.get("url") or f"Result {i}"
            url = r.get("url") or ""
            meta = []
            if r.get("publishedDate"):
                meta.append(f"date: {r['publishedDate']}")
            if r.get("author"):
                meta.append(f"author: {r['author']}")
            if isinstance(r.get("score"), (int, float)):
                meta.append(f"score: {r['score']:.3f}")
            lines.append(f"### {i}. {title}")
            if url:
                lines.append(url)
            if meta:
                lines.append(f"_{' | '.join(meta)}_")
            if r.get("summary"):
                lines.append(f"**Summary:** {str(r['summary']).strip()}")
            if r.get("highlights"):
                lines.append("**Highlights:**")
                for h in r["highlights"]:
                    lines.append("> " + str(h).strip().replace("\n", " "))
            if r.get("text"):
                lines.append(str(r["text"]).strip())
            if r.get("subpages"):
                lines.append(f"**Subpages ({len(r['subpages'])}):**")
                for sp in r["subpages"]:
                    lines.append(f"- {sp.get('title') or sp.get('url')}: {sp.get('url')}")
            lines.append("")
        return _trunc("\n".join(lines).strip())

    def _tool_exa_search(self, args: dict[str, Any]) -> str:
        mode = str(args.get("contents_mode", "highlights"))
        max_chars = int(args.get("max_characters", 3000 if "highlights" in mode else 6000))
        payload: dict[str, Any] = {
            "query": str(args["query"]).strip(),
            "type": str(args.get("type", "auto")),
            "numResults": min(20, max(1, int(args.get("num_results", 6)))),
        }
        for k_arg, k_api in (
            ("category", "category"),
            ("include_domains", "includeDomains"),
            ("exclude_domains", "excludeDomains"),
            ("start_published_date", "startPublishedDate"),
            ("end_published_date", "endPublishedDate"),
        ):
            if args.get(k_arg):
                payload[k_api] = args[k_arg]
        contents = self._build_exa_contents(mode, max_chars, args.get("livecrawl"))
        if contents is not None:
            payload["contents"] = contents
        data = self._exa_post("/search", payload, timeout_s=60)
        return self._format_exa_results(data)

    def _tool_exa_contents(self, args: dict[str, Any]) -> str:
        urls = [str(u).strip() for u in (args.get("urls") or []) if str(u).strip()]
        if not urls:
            return "exa_contents requires at least one URL in `urls`."
        mode = str(args.get("contents_mode", "text"))
        max_chars = int(args.get("max_characters", 10000))
        payload: dict[str, Any] = {"urls": urls}
        contents = self._build_exa_contents(mode, max_chars, args.get("livecrawl"), args.get("subpages"))
        if contents:
            payload.update(contents)
        data = self._exa_post("/contents", payload, timeout_s=45)
        return self._format_exa_results(data)

    def _tool_exa_answer(self, args: dict[str, Any]) -> str:
        payload: dict[str, Any] = {
            "query": str(args["query"]).strip(),
            "text": bool(args.get("text", False)),
        }
        data = self._exa_post("/answer", payload, timeout_s=60)
        ans = data.get("answer", "")
        cits = data.get("citations") or []
        lines = [ans if isinstance(ans, str) else json.dumps(ans, indent=2)]
        if cits:
            lines.append("\n### Citations")
            for i, c in enumerate(cits, 1):
                lines.append(f"{i}. {c.get('title') or c.get('url')} — {c.get('url', '')}")
        return _trunc("\n".join(lines).strip())

    def _tool_web_search(self, args: dict[str, Any]) -> str:
        query = str(args["query"]).strip()
        source = str(args.get("source", "auto"))
        limit = min(10, max(1, int(args.get("limit", 5))))

        # 1. Try Exa API over IPv4 if available and source != arxiv
        exa_key = _read_env_key("EXA_API_KEY")
        if exa_key and source != "arxiv":
            try:
                return self._tool_exa_search({"query": query, "num_results": limit, "contents_mode": "highlights", "max_characters": 1200})
            except Exception:
                pass

        # 2. arXiv Atom API (always free, great for curiosity/innovation/AI research)
        if source == "arxiv" or any(w in query.lower() for w in ("arxiv", "paper", "llm", "transformer", "kernel", "speculative", "introspection", "rl", "agent")):
            try:
                q_enc = urllib.parse.quote(query)
                url = f"https://export.arxiv.org/api/query?search_query=all:{q_enc}&start=0&max_results={limit}"
                proc = subprocess.run(["curl", "-4", "-sSL", "--max-time", "15", url], capture_output=True, text=True)
                entries = re.findall(r"<entry>(.*?)</entry>", proc.stdout, flags=re.S)
                if entries:
                    lines = []
                    for e in entries[:limit]:
                        t = re.sub(r"\s+", " ", (re.search(r"<title>(.*?)</title>", e, re.S) or [None, ""])[1]).strip()
                        aid = (re.search(r"<id>(.*?)</id>", e, re.S) or [None, ""])[1].strip()
                        summ = re.sub(r"\s+", " ", (re.search(r"<summary>(.*?)</summary>", e, re.S) or [None, ""])[1]).strip()
                        lines.append(f"- {t} ({aid})\n  {summ[:450]}")
                    return _trunc("[arXiv Search]\n" + "\n".join(lines))
            except Exception:
                pass

        # 3. Fallback: DuckDuckGo Lite over IPv4 curl
        try:
            q_enc = urllib.parse.quote(query)
            proc = subprocess.run(
                ["curl", "-4", "-sSL", "--max-time", "15", "-A", "Mozilla/5.0", f"https://lite.duckduckgo.com/lite/?q={q_enc}"],
                capture_output=True,
                text=True,
            )
            links = re.findall(r'<a[^>]+class="result-link"[^>]+href="([^"]+)"[^>]*>(.*?)</a>', proc.stdout, flags=re.S)
            snips = re.findall(r'<td[^>]+class="result-snippet"[^>]*>(.*?)</td>', proc.stdout, flags=re.S)
            out = []
            for idx, (href, title) in enumerate(links[:limit]):
                clean_t = re.sub(r"<[^>]+>", "", title).strip()
                clean_s = re.sub(r"<[^>]+>", "", snips[idx]).strip() if idx < len(snips) else ""
                out.append(f"- {clean_t} ({href})\n  {clean_s}")
            if out:
                return _trunc("[Web Search]\n" + "\n".join(out))
        except Exception as e:
            return f"Web search failed: {e}"
        return "No search results returned."

    def _tool_fetch_url(self, args: dict[str, Any]) -> str:
        url = str(args["url"]).strip()
        max_chars = min(20000, max(500, int(args.get("max_chars", 8000))))
        proc = subprocess.run(
            ["curl", "-4", "-sSL", "--max-time", "20", "-A", "Mozilla/5.0", url],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            return f"fetch_url failed (exit {proc.returncode}): {proc.stderr[:400]}"
        txt = re.sub(r"<script[^>]*>.*?</script>", " ", proc.stdout, flags=re.S | re.I)
        txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.S | re.I)
        txt = re.sub(r"<[^>]+>", " ", txt)
        txt = re.sub(r"\s+", " ", txt).strip()
        return _trunc(txt, max_chars)

    def _tool_oracle_neon(self, args: dict[str, Any]) -> str:
        effort = str(args.get("effort", "high"))
        model = ORACLE_EFFORT_MODELS.get(effort, "gemini-4-neon-high")
        question = str(args["question"]).strip()
        ctx = str(args.get("context", "")).strip()
        # Per-orbit deduplication cache: never burn 3 minutes re-asking the exact/near-identical question!
        if self._oracle_cache:
            for prev_q, prev_ans in self._oracle_cache:
                if question.lower() == prev_q.lower():
                    return _trunc(
                        "[CACHED ORACLE — identical question already answered earlier in THIS orbit; "
                        "read the answer below and inspect your local code/error instead of re-asking!]\n\n" + prev_ans
                    )
            try:
                from semvec import max_cosine_similarity
                prev_qs = [pq for pq, _ in self._oracle_cache]
                sim = max_cosine_similarity(question, prev_qs)
                if sim >= 0.90:
                    return _trunc(
                        f"[CACHED ORACLE (sim={sim:.2f}) — near-identical question already answered earlier in THIS orbit; "
                        f"use the existing answer below and debug locally!]\n\n" + self._oracle_cache[-1][1]
                    )
            except Exception:
                pass
        prompt = (
            "You are consulted as a frontier research oracle by an autonomous local research agent. "
            "Provide dense, rigorous, technically exact answers directly addressing the question.\n\n"
            + (f"## Context\n{ctx}\n\n" if ctx else "")
            + f"## Question\n{question}"
        )
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                "agy",
                "--model", model,
                "--output-format", "text",
                "--disable-slash-commands",
                "--print-timeout", "240s",
                f"--print={prompt}",
            ],
            capture_output=True,
            text=True,
            timeout=260,
        )
        dt = time.perf_counter() - t0
        if proc.returncode != 0:
            return f"ORACLE_ERROR ({model} via agy, rc={proc.returncode}): {(proc.stderr or proc.stdout)[:500]}"
        ans_str = _trunc(f"[Oracle: {model} via agy in {dt:.1f}s]\n\n{proc.stdout.strip()}")
        self._oracle_cache.append((question, ans_str))
        return ans_str

    def _tool_run_self_benchmark(self, args: dict[str, Any]) -> str:
        suite = str(args.get("suite", "frontier"))
        if suite in ("frontier", "frontier_full"):
            cmd = ["/opt/llms/qwen4-venv/bin/python", str(ROOT_DIR / "benchmarks/frontier_bench.py"), "--suite", suite]
            timeout_s = 600
        elif suite == "adversarial":
            cmd = ["/opt/llms/qwen4-venv/bin/python", str(ROOT_DIR / "benchmarks/adversarial_bench.py"), "--n", "2"]
            timeout_s = 300
        else:
            cmd = ["/opt/llms/qwen4-venv/bin/python", str(ROOT_DIR / "benchmarks/self_bench.py"), "--suite", suite]
            timeout_s = 300
        proc = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return _trunc(f"[bench:{suite} exit={proc.returncode}]\n{proc.stdout}\n{proc.stderr}")

    def _tool_propose_self_upgrade(self, args: dict[str, Any]) -> str:
        msg = str(args["commit_message"]).strip()
        run_bench = bool(args.get("run_bench", True))

        # 1. Verify there are actual tracked/untracked code changes in ROOT_DIR
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=str(ROOT_DIR), text=True).strip()
        if not status:
            return "SELF_UPGRADE_NOOP: No modified files in /opt/llms/autonoma/ to commit."

        # 2. Syntax-check every Python file in ROOT_DIR
        py_files = [str(p) for p in ROOT_DIR.glob("*.py")] + [str(p) for p in (ROOT_DIR / "benchmarks").glob("*.py")]
        for pf in py_files:
            chk = subprocess.run(["/opt/llms/qwen4-venv/bin/python", "-m", "py_compile", pf], capture_output=True, text=True)
            if chk.returncode != 0:
                return f"SELF_UPGRADE_REJECTED (syntax error in {pf}):\n{chk.stderr}"

        # 3. Run mandatory pytest invariant suite
        pt = subprocess.run(
            ["/opt/llms/qwen4-venv/bin/python", "-m", "pytest", "-q", "tests/"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=120,
        )
        if pt.returncode != 0:
            return f"SELF_UPGRADE_REJECTED (pytest failed):\n{pt.stdout}\n{pt.stderr}"

        # 4. Save current commit as last-known-good before committing upgrade
        prev_commit = get_git_commit()
        LKG_TAG_FILE.write_text(prev_commit + "\n")

        # 5. Commit cleanly (excluding runtime state/logs) and check if any .py code changed
        subprocess.run(["git", "add", "-A"], cwd=str(ROOT_DIR), check=True)
        staged = subprocess.check_output(
            ["git", "diff", "--cached", "--name-only"], cwd=str(ROOT_DIR), text=True
        ).splitlines()
        py_changed = any(f.endswith(".py") for f in staged)
        cm = subprocess.run(
            ["git", "commit", "-m", f"[RSI] {msg}"],
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
        )
        if cm.returncode != 0:
            return f"SELF_UPGRADE_COMMIT_NOTE:\n{cm.stdout}\n{cm.stderr}"
        new_commit = get_git_commit()

        bench_out = ""
        if run_bench and py_changed:
            bench_out = self._tool_run_self_benchmark({"suite": "quick"})

        # 6. Only trigger supervisor hot-reload when Python harness code actually changed!
        if py_changed:
            RELOAD_FLAG.write_text(json.dumps({"from": prev_commit, "to": new_commit, "msg": msg, "ts": time.time()}))
            return _trunc(
                f"SELF_UPGRADE_PROMOTED: {prev_commit} -> {new_commit} (pytest PASS; .py changed -> supervisor hot-reload queued; "
                f"auto-rollback armed to {prev_commit} if boot fails).\n{bench_out}"
            )
        LKG_TAG_FILE.write_text(new_commit + "\n")
        return f"SELF_UPGRADE_COMMITTED (docs/memory only, no restart needed): {prev_commit} -> {new_commit}"

    def _tool_inbox_list(self, args: dict[str, Any]) -> str:
        st = str(args.get("status", "pending"))
        rows = self.store.list_inbox(status=None if st == "all" else st, limit=20)
        if not rows:
            return f"Inbox ({st}): empty."
        lines = []
        for r in rows:
            age_m = (time.time() - float(r["ts"])) / 60.0
            lines.append(f"[id={r['id']} | {r['status']} | prio={r['priority']} | {age_m:.1f}m ago | from={r['sender']}]\n{r['message']}")
        return "\n---\n".join(lines)

    def _tool_inbox_reply(self, args: dict[str, Any]) -> str:
        in_reply_to = args.get("in_reply_to")
        if in_reply_to is None and self.active_drive == "principal_inbox":
            pending = self.store.list_inbox(status="pending", limit=1)
            if pending:
                in_reply_to = pending[0]["id"]
        oid = self.store.send_outbox(
            message=str(args["message"]),
            subject=str(args.get("subject", "")),
            in_reply_to=in_reply_to,
        )
        return f"Sent outbox message #{oid} (in_reply_to={in_reply_to})."

    def _tool_request_approval(self, args: dict[str, Any]) -> str:
        aid = self.store.request_approval(
            scope=str(args["scope"]),
            title=str(args["title"]),
            rationale=str(args["rationale"]),
            details=args.get("details") or {},
        )
        self.store.send_outbox(
            subject=f"[APPROVAL NEEDED #{aid}] {args['title']}",
            message=(
                f"Approval ticket #{aid} queued (scope={args['scope']}).\n\n"
                f"Rationale: {args['rationale']}\n\n"
                f"Details: {json.dumps(args.get('details') or {}, indent=2)}\n\n"
                f"Run `autonoma approve {aid}` or `autonoma reject {aid}`."
            ),
        )
        return f"Queued principal approval ticket #{aid} and notified outbox. Wait for principal acknowledgement before proceeding."

    def _tool_curate_training_example(self, args: dict[str, Any]) -> str:
        ds_name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(args["dataset"]).strip()) or "default"
        ds_dir = ROOT_DIR / "training" / "datasets"
        ds_dir.mkdir(parents=True, exist_ok=True)
        ds_path = ds_dir / f"{ds_name}.jsonl"
        prompt = str(args["prompt"]).strip()
        response = str(args["response"]).strip()
        thinking = str(args.get("thinking", "")).strip()
        source = str(args.get("source", "self_curated")).strip()
        if len(prompt) < 8 or len(response) < 8:
            return "CURATE_REJECTED: prompt and response must be substantive (>= 8 chars)."
        existing_prompts: list[str] = []
        if ds_path.exists():
            for line in ds_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        p_txt = str(json.loads(line).get("prompt", "")).strip()
                        if p_txt:
                            existing_prompts.append(p_txt)
                    except Exception:
                        pass
        if prompt in existing_prompts:
            return f"CURATE_SKIPPED: duplicate prompt already in {ds_path} (total={len(existing_prompts)})."
        # Anti-autophagy semantic deduplication: reject near-duplicate rephrasings of the same micro-topic
        try:
            from semvec import max_cosine_similarity
            sim = max_cosine_similarity(prompt, existing_prompts[-120:])
            if sim >= 0.82:
                return (
                    f"CURATE_SKIPPED: semantic near-duplicate (cos_sim={sim:.2f} >= 0.82) of an existing example "
                    f"in {ds_path} (total={len(existing_prompts)}). Curate a genuinely distinct topic or problem instead."
                )
        except Exception:
            pass
        rec = {
            "ts": time.time(),
            "prompt": prompt,
            "thinking": thinking,
            "response": response,
            "source": source,
            "drive": self.active_drive,
        }
        with ds_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        total = len(existing_prompts) + 1
        return f"Curated example #{total} -> {ds_path} (source={source}; need >=16 to trigger run_self_posttraining)."

    def _tool_run_self_posttraining(self, args: dict[str, Any]) -> str:
        ds_name = re.sub(r"[^a-zA-Z0-9_-]", "_", str(args["dataset"]).strip())
        ds_path = ROOT_DIR / "training" / "datasets" / f"{ds_name}.jsonl"
        if not ds_path.exists():
            return f"POSTTRAINING_ERROR: dataset not found at {ds_path}. Use `curate_training_example` first."
        rows = [l for l in ds_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) < 16:
            return f"POSTTRAINING_REJECTED: {ds_path} has only {len(rows)} examples (minimum 16 required)."
        tag = re.sub(r"[^a-zA-Z0-9_-]", "_", str(args.get("tag", "")).strip()) or f"{ds_name}_{int(time.time())}"
        epochs = min(3, max(1, int(args.get("epochs", 3))))
        lr = min(5e-5, max(1e-5, float(args.get("lr", 4e-5))))
        max_kl = min(0.06, max(0.02, float(args.get("max_kl", 0.05))))
        log_path = ROOT_DIR / "logs" / f"self_train_{tag}.log"
        unit = f"autonoma-self-train-{tag}"
        cmd = [
            "systemd-run", "--user", "--unit", unit, "--collect",
            "--property=WorkingDirectory=/opt/llms/autonoma",
            "--setenv=NVCC_PREPEND_FLAGS=-ccbin /usr/bin/g++-15", "--setenv=CXX=/usr/bin/g++-15", "--setenv=CC=/usr/bin/gcc-15", "--setenv=PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            f"--property=StandardOutput=append:{log_path}",
            f"--property=StandardError=append:{log_path}",
            "/opt/llms/qwen4-venv/bin/python", "-u", "/opt/llms/autonoma/self_train.py",
            "--dataset", str(ds_path),
            "--tag", tag,
            "--epochs", str(epochs),
            "--lr", str(lr),
            "--max-kl", str(max_kl),
        ]
        clean_env = {
            k: v for k, v in os.environ.items()
            if '\n' not in v and '\x00' not in v and '$' not in v and len(v) < 2000
        }
        proc = subprocess.run(cmd, capture_output=True, text=True, env=clean_env)
        if proc.returncode != 0:
            return f"POSTTRAINING_LAUNCH_ERROR (rc={proc.returncode}): {proc.stderr[:400]}"
        return (
            f"SELF_POSTTRAINING_LAUNCHED: systemd unit `{unit}` started ({len(rows)} curated examples, "
            f"epochs={epochs}, lr={lr}, max_kl={max_kl}, log={log_path}). It will pause serving/orbits "
            f"for ~10 min to train BF16 LoRA -> verify KL -> quantize NVFP4 -> run regression gate -> "
            f"promote or auto-rollback, then automatically resume you."
        )

    def _tool_trigger_metacog(self, args: dict[str, Any]) -> str:
        from affect import AffectEngine
        from metacognition import MetacognitionEngine

        focus = str(args.get("focus", "")).strip()
        mc = MetacognitionEngine(db_path=self.store.db_path)
        aff = AffectEngine(db_path=self.store.db_path)
        res = mc.run_review(self.store, aff, focus=focus)
        if not res.get("ok"):
            return f"ORACLE_ERROR (metacognition): {res.get('error', 'unknown error')}"
        dist = ", ".join(res.get("distilled") or []) or "none"
        return _trunc(
            f"[Bicameral Metacognition: {res['model']} in {res['elapsed_s']}s | distilled: {dist}]\n\n"
            f"{res['brief']}"
        )

    def _tool_psyche_inspect(self, args: dict[str, Any]) -> str:
        from affect import AffectEngine

        lim = min(25, max(1, int(args.get("limit", 10))))
        aff = AffectEngine(db_path=self.store.db_path)
        block = aff.format_somatic_block()
        hist = aff.recent_history(limit=lim)
        h_lines = [
            f"- {h['trigger']} | AMY={h['amygdala']:.2f} val={h['valence']:+.2f} | {h['blend']} -> {h['reaction']}"
            + (" [FLASHBULB]" if h.get("flashbulb") else "")
            for h in hist
        ]
        return _trunc(block + "\n\n### Recent Limbic Events\n" + ("\n".join(h_lines) or "(none yet)"))

    def _tool_record_orbit(self, args: dict[str, Any]) -> str:
        self.orbit_closed = {
            "summary": str(args["summary"]),
            "new_remainder": str(args["new_remainder"]),
            "artifact_path": str(args.get("artifact_path", "")),
            "made_concrete_progress": bool(args.get("made_concrete_progress", True)),
            "metric_delta": float(args.get("metric_delta", 0.0)),
        }
        return "Orbit remainder recorded. Concluding this orbital cycle cleanly."
