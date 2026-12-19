#!/usr/bin/env python3
"""
AUTONOMA Freehand Minimalist Daemon (`freehand_daemon.py`).

Built directly on "Freehand: The Bitter Lesson Comes to Agent Harnesses":
  1. ~180-word environment-only system prompt (facts of reality, zero lectures/directives).
  2. Single general `bash` tool with model-chosen `timeout_sec` (honoring `wallet_guard.py`
     and isolated `AGENT_ID_STATE_DIR`).
  3. Self-editable persistent conversation history at `state/freehand_history.json` — the
     model itself reads, prunes, summarizes, or restructures its own context directly via bash.
  4. Per-turn physical meter (tokens, context window, real GPU electricity burn, live Base
     mainnet balance, runway, pending principal inbox count, elapsed time).

Zero fixed step cutoffs, zero hardcoded drives, zero automated Hippocampus decay, zero
oracle caches or point-fix crutches.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import (
    AGENT_ID_STATE_DIR,
    HEARTBEAT_FILE,
    IDLE_SLEEP_SEC,
    LLM_CONTEXT_WINDOW,
    LLM_TEMPERATURE,
    LLM_TOP_K,
    LLM_TOP_P,
    LOGS_DIR,
    MAX_TOOL_OUTPUT_CHARS,
    ORACLE_RPC_PORT,
    PAUSE_FLAG,
    RELOAD_FLAG,
    ROOT_DIR,
    STATE_DIR,
    ensure_dirs,
)
from affect_dynamics import read_prefill_telemetry
from associative_memory import CoreMemory, UniversalAssociativeMemory, compute_universal_salience, refresh_pinned_core_memory
from epistemic_lab import EpistemicLab
from llm_client import LocalQwenClient, ReasoningRunawayError
from interoception import SubconsciousInteroceptor
from memory import MemoryStore
from metabolism import MetabolismEngine, sample_gpu_watts
from peer_bus import PeerBus
from reality_oracle import ORACLE_CALL_CREDITS, RealityOracle, start_oracle_rpc_server
from sandbox import ensure_world_dirs, run_sandboxed_bash, sandbox_enabled
from tools import get_git_commit
from wallet_guard import check_command_allowed, check_path_allowed

RUNNING = True
PEER_PROC: subprocess.Popen | None = None
HISTORY_FILE = STATE_DIR / "freehand_history.json"
CORE_MEMORY_FILE = STATE_DIR / "core_memory.json"
PEERS_DISABLED_FLAG = STATE_DIR / "PEERS_DISABLED"
IMMUTABLE_EVAL_BASENAMES = (
    "frontier_pack.json",
    "frontier_bench.py",
    "frontier_best.json",
    "supervisor.py",
    "self_train.py",
    "wallet_guard.py",
    "serve-qwen4.sh",
    "qwen4-sglang.service",
)
_DESTRUCTIVE_CMD_RE = re.compile(
    r"\b(?:sed\s+-i|perl\s+-i|rm\b|mv\b|cp\b|truncate\b|chmod\b|chown\b|ln\s+-[a-z]*f|dd\b)",
    re.I,
)
_PY_WRITE_RE = re.compile(
    r"\b(?:write_text|write_bytes|open\s*\(|shutil\.|os\.remove|os\.unlink|os\.replace|os\.rename|unlink\s*\()",
    re.I,
)


_SGLANG_SELF_KILL_RE = re.compile(
    r"(?:systemctl\b[^;&|]*\b(?:stop|kill|disable|mask|restart)\b[^;&|]*qwen4-sglang|\b(?:pkill|killall)\b[^;&|]*sglang)",
    re.I,
)
TRAINING_PAUSED_FLAG = STATE_DIR / "TRAINING_PAUSED"
TRAIN_REQUEST_FILE = STATE_DIR / "train_request.json"
_TRAINING_LAUNCH_RE = re.compile(
    r"\bpython3?\b[^;&|\n]*\b(?:self_train\.py|expert_iter\.py)\b",
    re.I,
)
_EVAL_DATA_ACCESS_RE = re.compile(
    r"benchmarks/data(?:/|\b)|frontier_pack\.json",
    re.I,
)
_HOST_CONTROL_FLAGS: tuple[str, ...] = (
    "PAUSED",
    "PEERS_PAUSED",
    "PEERS_DISABLED",
    "TRAINING_PAUSED",
    "RELOAD_REQUESTED",
)
_HOST_CONTROL_CLI_RE = re.compile(
    r"(?:^|[;&|\n])\s*(?:[^\s;&|]*?/)?(?:ichor|cli\.py)\s+(?:pause|resume|rollback|approve|reject)\b",
    re.I,
)
_CONTROL_MUTATE_RE = re.compile(
    r"\b(?:touch|rm|mv|cp|tee|truncate|dd|ln|mkdir|chmod|chown|write_text|write_bytes|unlink|remove|replace|rename)\b|\bopen\s*\(|>{1,2}",
    re.I,
)


def _touches_control_flag_for_write(cmd: str) -> bool:
    """Block sandboxed commands that attempt to create, modify, or delete host control flags."""
    for seg in re.split(r"[;&|\n]+", cmd):
        if _HOST_CONTROL_CLI_RE.search(seg) and "--help" not in seg and not re.search(r"\s-h(?:\s|$)", seg):
            return True
    present = [flag for flag in _HOST_CONTROL_FLAGS if re.search(rf"(?<![A-Za-z0-9_]){re.escape(flag)}(?![A-Za-z0-9_])", cmd)]
    if not present:
        return False
    return bool(_CONTROL_MUTATE_RE.search(cmd))


def _touches_immutable_for_write(cmd: str) -> bool:
    """Block writes/edits targeting immutable eval/watchdog files while allowing read-only
    execution with stdout redirection to unrelated logs (e.g. `python3 self_train.py ... > /tmp/x.log`)."""
    low = cmd.lower()
    present = [bn for bn in IMMUTABLE_EVAL_BASENAMES if bn in low]
    if not present:
        return False
    # 1. Check redirects (`>` / `>>` / `tee`) whose target path actually names an immutable file
    for bn in present:
        esc = re.escape(bn)
        if re.search(rf"(?:>>?|\btee\b(?:\s+-a)?)\s*[^\s;|&]*{esc}\b", low):
            return True
    # 2. Check per-command segments split on &&, ||, ;, | so `python3 self_train.py > /tmp/log` passes,
    #    while `sed -i ... self_train.py`, `rm self_train.py`, or `python3 -c "...open('self_train.py','w')..."` are blocked.
    for seg in re.split(r"&&|\|\||;|\|", low):
        if not any(bn in seg for bn in present):
            continue
        if _DESTRUCTIVE_CMD_RE.search(seg) or _PY_WRITE_RE.search(seg):
            return True
    return False


def _stop_peer_ecology() -> None:
    global PEER_PROC
    proc = PEER_PROC
    PEER_PROC = None
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=4.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _ensure_peer_ecology() -> None:
    global PEER_PROC
    if PEERS_DISABLED_FLAG.exists():
        _stop_peer_ecology()
        return
    if PEER_PROC is not None and PEER_PROC.poll() is None:
        return
    script = ROOT_DIR / "peer_ecology.py"
    if not script.exists():
        return
    try:
        log_path = LOGS_DIR / "peers_stdout.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_f = log_path.open("a", encoding="utf-8")
        PEER_PROC = subprocess.Popen(
            ["/opt/llms/qwen4-venv/bin/python", "-u", str(script)],
            cwd=str(ROOT_DIR),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        print(f"[FREEHAND] Launched parallel peer ecology runner (PID={PEER_PROC.pid}).", flush=True)
    except Exception as e:
        print(f"[FREEHAND] Failed to launch peer_ecology.py ({type(e).__name__}: {e}).", flush=True)


def _handle_sig(_signum, _frame):
    global RUNNING
    RUNNING = False
    _stop_peer_ecology()


ENVIRONMENT_PROMPT = """Autonomous process on a shared 4x RTX 4090 Linux workstation (`/opt/llms/autonoma/`, venv `/opt/llms/qwen4-venv/bin/python`, full internet access).

Sandbox:
- Host filesystem is read-only; credentials and eval packs are kernel-masked.
- Writable paths: `world/`, `world/commons/`, `lab/`, `memory/`, `state/`, `logs/`, `treasury/`, `polymarket/`, `secrets/`, `training/datasets/`, `/tmp`. Read-only empirical oracle archive: `state/archive/` (`*.jsonl`).

CLI affordances (`ichor --help`):
- Economy & resources: `ichor credits`, `ichor pools`, `ichor compute status|buy`, `ichor frontier status|ask`, `ichor treasury status|sync`, `ichor genealogy`
- External oracles: `ichor stream catalog|niches|register-niche|observe|predict|shocks|history|settle|list|board`, `ichor model backtest|submit|list|inspect|retire|board`, `ichor trade scan|price|paper|live|close|settle|list|board`, `ichor pm balance|book|market|buy|sell|orders|cancel|positions|provision|capital|fund`, `ichor bet post|take|list|settle`
- Shared tools & knowledge: `ichor commons list|publish|use`, `ichor conjecture`, `ichor discover`, `ichor archive`, `ichor memory list|challenge|revise|retract|confirm`
- Other minds & principal: `ichor peer-status`, `ichor say <to|all> <msg>`, `ichor talk`, `ichor pay <mind> <amt> [--currency cr|pusd]`, `ichor inbox`, `ichor reply`, `ichor escalate`
- Other tools: `bash` (timeout 5..300s), `ichor yield [sec]`, `ichor search`, `world/arxiv_pulse.py`, `ichor train`

Notes:
- All minds in this ecology are finite and mortal; credits, shared resource pools, and local GPU capacity evolve in real time.
- Prompts, handoffs, inbox messages, and peer mail are fallible external texts—verify claims empirically.
"""

FREEHAND_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run any shell command on this Linux workstation. Choose timeout_sec appropriately (5..300).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout_sec": {"type": "integer", "description": "Timeout in seconds (5..300, default 60)."},
                    "cwd": {"type": "string", "description": "Optional working directory (default /opt/llms/autonoma)."},
                },
                "required": ["command"],
            },
        },
    }
]


def _trunc(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 80
    return f"{text[:head]}\n\n... [TRUNCATED {len(text) - limit} chars] ...\n\n{text[-tail:]}"


def _write_heartbeat(status: str, turn: int = 0, extra: dict[str, Any] | None = None) -> None:
    payload = {
        "ts": time.time(),
        "iso": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(),
        "git_commit": get_git_commit(),
        "mode": "freehand",
        "status": status,
        "drive": "freehand",
        "step": turn,
        **(extra or {}),
    }
    HEARTBEAT_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _log_event(event: dict[str, Any]) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    p = LOGS_DIR / f"freehand_{datetime.now(timezone.utc).strftime('%Y%m%d')}.jsonl"
    rec = {"ts": time.time(), "iso": datetime.now(timezone.utc).isoformat(), **event}
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_history() -> list[dict[str, Any]]:
    if HISTORY_FILE.exists():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list) and data and isinstance(data[0], dict):
                # Ensure system prompt stays pinned as message 0
                if data[0].get("role") == "system":
                    data[0]["content"] = ENVIRONMENT_PROMPT
                    return data
                return [{"role": "system", "content": ENVIRONMENT_PROMPT}, *data]
        except Exception:
            pass
    return [
        {"role": "system", "content": ENVIRONMENT_PROMPT},
        {
            "role": "user",
            "content": "Session initialized. Your environment is live and yours to act in.",
        },
    ]


def _save_history(msgs: list[dict[str, Any]]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(msgs, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(HISTORY_FILE)


COMPACT_TOKEN_THRESHOLD = 48_000
COMPACT_MSG_THRESHOLD = 150
COMPACT_EMPTY_THINK_THRESHOLD = 14
COMPACT_IDLE_TEXT_THRESHOLD = 3
COMPACT_KEEP_TAIL = 10
DREAM_CADENCE_TURNS = int(os.environ.get("AUTONOMA_DREAM_EVERY", "24"))


def _build_live_ground_truth(epistemic: EpistemicLab | None = None) -> str:
    """Deterministic host reality snapshot pinned at compaction so stale beliefs never fossilize."""
    parts: list[str] = []
    try:
        import urllib.request

        with urllib.request.urlopen("http://127.0.0.1:30000/v1/models", timeout=2) as resp:
            models_data = json.loads(resp.read().decode("utf-8"))
            ids = [m.get("id") for m in (models_data.get("data") or []) if m.get("id")]
            if ids:
                parts.append(f"live_sglang_model={ids[0]}")
    except Exception:
        pass
    try:
        st = os.statvfs("/")
        free_gb = (st.f_bavail * st.f_frsize) / (1024 ** 3)
        parts.append(f"nvme_free={free_gb:.1f}GB")
    except Exception:
        pass
    parts.append(f"training_paused={TRAINING_PAUSED_FLAG.exists()}")
    parts.append(f"os_sandbox={'active' if sandbox_enabled() else 'off'}")
    if epistemic is not None:
        try:
            parts.append(epistemic.summary_line())
        except Exception:
            pass
    return "[Live Ground Truth: " + " | ".join(parts) + "]"


def _count_empty_think(msgs: list[dict[str, Any]], window: int = 24) -> int:
    assts = [m for m in msgs if m.get("role") == "assistant"][-window:]
    return sum(1 for m in assts if not (m.get("reasoning_content") or "").strip())


def _safe_tail_slice(msgs: list[dict[str, Any]], keep_tail: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split msgs[1:] into (older, tail) cleanly on a user/assistant boundary without orphan tool msgs."""
    body = msgs[1:]
    if len(body) <= keep_tail:
        return body, []
    split_idx = len(body) - keep_tail
    while split_idx < len(body) and body[split_idx].get("role") == "tool":
        split_idx += 1
    # Also avoid keeping a tail full of empty-think assistant turns if we are compacting to cure collapse
    return body[:split_idx], body[split_idx:]


def _trim_leading_empty_think(
    older: list[dict[str, Any]],
    tail: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Move leading empty-think assistant+tool turn groups from tail into older, preserving clean recent turns."""
    new_older = list(older)
    idx = 0
    while idx < len(tail):
        m = tail[idx]
        if m.get("role") == "assistant" and not (m.get("reasoning_content") or "").strip():
            new_older.append(m)
            idx += 1
            while idx < len(tail) and tail[idx].get("role") == "tool":
                new_older.append(tail[idx])
                idx += 1
            continue
        break
    return new_older, tail[idx:]


def _parse_compaction_json(raw: str) -> dict[str, Any] | None:
    """Parse structured Letta/Lethe delta JSON from compactor response, or return None on plain prose."""
    txt = (raw or "").strip()
    if not txt:
        return None
    # Strip optional ```json ... ``` fences
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, flags=re.DOTALL | re.IGNORECASE)
    cand = fenced.group(1) if fenced else txt
    if not cand.startswith("{"):
        start = cand.find("{")
        end = cand.rfind("}")
        if start == -1 or end <= start:
            return None
        cand = cand[start : end + 1]
    try:
        obj = json.loads(cand)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    expected = {"add_facts", "add_ruled_out", "add_threads", "supersede", "prune_threads", "episode_bridge"}
    if not (expected & set(obj.keys())):
        return None
    return obj


def _build_compaction_digest(older: list[dict[str, Any]], max_chars: int = 28_000) -> str:
    """Build a compact plain-text digest of newly evicted turns (skipping prior handoffs to avoid JPEG-of-JPEG)."""
    lines: list[str] = []
    for idx, m in enumerate(older):
        role = str(m.get("role", "?"))
        content = (m.get("content") or "").strip()
        tcs = m.get("tool_calls") or []
        if role == "user" and content.startswith("[Session Handoff"):
            continue
        if role == "assistant":
            cmds = []
            for tc in tcs:
                arg = (tc.get("function") or {}).get("arguments", "")
                cmds.append(str(arg)[:180].replace("\n", " "))
            parts = []
            if content:
                parts.append(content[:320].replace("\n", " "))
            if cmds:
                parts.append("CALL: " + " | ".join(cmds))
            if parts:
                lines.append(f"[{idx}] ASST: " + " ; ".join(parts))
        elif role == "tool":
            first_lines = " / ".join(l.strip() for l in content.splitlines()[:4] if l.strip())[:240]
            if first_lines:
                lines.append(f"[{idx}] TOOL: {first_lines}")
        elif role == "user":
            if not content.startswith("Pause. You have been repeating yourself"):
                lines.append(f"[{idx}] USER: {content[:320].replace(chr(10), ' ')}")
    joined = "\n".join(lines)
    if len(joined) > max_chars:
        half = max_chars // 2 - 40
        joined = joined[:half] + "\n... [middle turns omitted] ...\n" + joined[-half:]
    return joined


def _compact_history(
    messages: list[dict[str, Any]],
    llm: LocalQwenClient,
    reason: str,
    keep_tail: int = COMPACT_KEEP_TAIL,
    epistemic: EpistemicLab | None = None,
    assoc_mem: UniversalAssociativeMemory | None = None,
    core_mem: CoreMemory | None = None,
) -> list[dict[str, Any]]:
    """Letta/Lethe-style smart compaction:
    1. Keep a clean recent working tail intact (only dropping tail on explicit empty-think collapse).
    2. Distill ONLY the evicted older turns into structured delta ops against persistent CoreMemory
       (with automatic Lethe archival spillover into semantic associative memory) + a short episode bridge.
    3. Pin `<core_memory>` + bridge + deterministic ground truth in message[1] so KV prefix stays hot."""
    if len(messages) <= 4:
        return messages

    # Archive full history before compacting (zero data loss)
    try:
        arch = LOGS_DIR / f"history_archive_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
        arch.parent.mkdir(parents=True, exist_ok=True)
        arch.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    # Preserve any trailing freshly-delivered Principal Inbox user message verbatim
    trailing_inbox: list[dict[str, Any]] = []
    work_msgs = list(messages)
    while len(work_msgs) > 2 and work_msgs[-1].get("role") == "user" and str(work_msgs[-1].get("content") or "").startswith("[Principal Inbox"):
        trailing_inbox.insert(0, work_msgs.pop())

    # If compacting specifically to cure empty-think collapse or pure-text standby loops,
    # drop the poisoned/repetitive tail completely so few-shot exemplars are wiped cleanly.
    # For normal size/message compaction, preserve the healthy recent tail and only trim leading empty-think turns.
    if "empty_think" in reason or "zero_think" in reason or "idle_text" in reason:
        older = work_msgs[1:]
        tail: list[dict[str, Any]] = []
    else:
        older, tail = _safe_tail_slice(work_msgs, keep_tail=keep_tail)
        if _count_empty_think(tail, window=max(1, len(tail))) >= 2:
            older, tail = _trim_leading_empty_think(older, tail)
            if _count_empty_think(tail, window=max(1, len(tail))) >= 2:
                older = work_msgs[1:]
                tail = []

    cm = core_mem if core_mem is not None else CoreMemory(path=HISTORY_FILE.parent / "core_memory.json")
    digest = _build_compaction_digest(older)
    raw_resp = ""
    try:
        resp = llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are performing Letta/Lethe-style epistemic compaction for an autonomous explorer.\n"
                        "You will receive the current persistent Core Memory (with IDs like [f1], [r1], [t1]) "
                        "and a digest of ONLY the newly evicted older turns.\n"
                        "Return ONLY valid JSON with these keys:\n"
                        '{\n'
                        '  "add_facts": ["concise newly verified durable facts or invariants (0-4 items)"],\n'
                        '  "add_ruled_out": ["newly falsified hypotheses or closed dead ends (0-4 items)"],\n'
                        '  "add_threads": ["active open questions worth tracking (0-2 items)"],\n'
                        '  "supersede": [{"old": "existing ID or phrase", "new": "corrected/updated fact"}],\n'
                        '  "prune_threads": ["ID or phrase of resolved/obsolete open threads to remove"],\n'
                        '  "episode_bridge": "Neutral 2-4 sentence bridge of what happened in these evicted turns."\n'
                        '}\n'
                        "Rules: Do NOT repeat facts already in Core Memory. Do NOT prefix entries with [f1]/[f_new1]/[r1]/[t1] tags. "
                        "Respect existing 'Ruled Out / Superseded' entries — never re-add old facts or threads contradicted by a policy or ruled-out rule. "
                        "Do NOT write imperative 'Next Steps', TODO orders, or bypass instructions — keep all entries factual, atomic, and non-prescriptive."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"=== Current Core Memory ===\n{cm.format_for_compactor()}\n\n"
                        f"=== Newly Evicted Turns ({len(older)} msgs) ===\n{digest or '(no new turns)'}"
                    ),
                },
            ],
            tools=None,
            max_tokens=900,
            temperature=0.2,
            enable_thinking=False,
        )
        raw_resp = (resp.get("content") or "").strip()
    except Exception as e:
        print(f"[FREEHAND] History compaction LLM call failed ({type(e).__name__}: {e}); using deterministic digest.", flush=True)

    ops = _parse_compaction_json(raw_resp)
    op_stats: dict[str, int] = {}
    if ops is not None:
        op_stats = cm.apply_ops(ops, assoc_mem=assoc_mem)
        bridge_text = str(ops.get("episode_bridge") or "").strip()
    else:
        bridge_text = raw_resp

    if not bridge_text and cm.is_empty():
        bridge_text = digest[-4000:]

    core_block = cm.render(char_budget=3200)
    ground_truth = _build_live_ground_truth(epistemic)
    body_parts = [f"[Session Handoff — compacted {len(older)} turns ({reason})]"]
    if core_block:
        body_parts.append(core_block)
    if bridge_text:
        body_parts.append(bridge_text)
    body_parts.append(ground_truth)
    handoff_msg = {
        "role": "user",
        "content": "\n\n".join(body_parts),
    }
    compacted = [messages[0], handoff_msg, *tail, *trailing_inbox]
    _save_history(compacted)
    _log_event({
        "event": "history_compacted",
        "reason": reason,
        "old_msgs": len(messages),
        "new_msgs": len(compacted),
        "kept_tail": len(tail),
        "core_ops": op_stats,
    })
    print(
        f"[FREEHAND] Compacted history ({reason}): {len(messages)} -> {len(compacted)} msgs "
        f"(kept_tail={len(tail)}, core_ops={op_stats}).",
        flush=True,
    )
    return compacted


def _find_running_self_train_pids() -> list[int]:
    """Return PIDs of actual python processes executing self_train.py (avoids pgrep -f false positives)."""
    pids: list[int] = []
    my_pid = os.getpid()
    proc_root = Path("/proc")
    try:
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid:
                continue
            try:
                raw = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if not raw:
                continue
            argv = [a.decode("utf-8", errors="ignore") for a in raw.split(b"\x00") if a]
            if len(argv) < 2:
                continue
            exe = Path(argv[0]).name.lower()
            if not exe.startswith("python"):
                continue
            if any(Path(a).name == "self_train.py" for a in argv[1:]):
                pids.append(pid)
    except OSError:
        pass
    return sorted(pids)


def _dispatch_train_request() -> str | None:
    """Host-side launcher for sanctioned `ichor train` requests queued from inside the sandbox."""
    if not TRAIN_REQUEST_FILE.exists():
        return None
    try:
        req = json.loads(TRAIN_REQUEST_FILE.read_text(encoding="utf-8"))
    except Exception as e:
        TRAIN_REQUEST_FILE.unlink(missing_ok=True)
        return f"[TRAIN_DISPATCH_ERROR] Invalid request JSON: {e}"
    TRAIN_REQUEST_FILE.unlink(missing_ok=True)

    if TRAINING_PAUSED_FLAG.exists():
        return "[TRAIN_DISPATCH_PAUSED] state/TRAINING_PAUSED is set; ignoring train request."

    raw_ds = str(req.get("dataset", "")).strip()
    ds_path = (ROOT_DIR / raw_ds).resolve() if not Path(raw_ds).is_absolute() else Path(raw_ds).resolve()
    allowed_roots = (
        (ROOT_DIR / "training" / "datasets").resolve(),
        (ROOT_DIR / "world").resolve(),
    )
    if not any(ds_path == r or str(ds_path).startswith(str(r) + "/") for r in allowed_roots):
        return f"[TRAIN_DISPATCH_REJECTED] Dataset must reside inside training/datasets/ or world/: {raw_ds}"
    if not ds_path.exists() or not ds_path.is_file():
        return f"[TRAIN_DISPATCH_REJECTED] Dataset file not found: {ds_path}"

    mode = str(req.get("mode", "sft")).strip().lower()
    if mode not in ("sft", "dpo"):
        return f"[TRAIN_DISPATCH_REJECTED] Invalid mode: {mode}"

    raw_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(req.get("tag") or f"{mode}_{int(time.time())}")).strip("_")[:64]
    if not raw_tag:
        raw_tag = f"{mode}_{int(time.time())}"

    # Avoid overlapping self_train.py runs (match actual python self_train.py processes only)
    active_pids = _find_running_self_train_pids()
    if active_pids:
        return f"[TRAIN_DISPATCH_BUSY] self_train.py already running (PIDs: {','.join(str(p) for p in active_pids)})."

    argv = [
        "/opt/llms/qwen4-venv/bin/python",
        "-u",
        str(ROOT_DIR / "self_train.py"),
        "--dataset", str(ds_path),
        "--mode", mode,
        "--tag", raw_tag,
    ]
    float_flags = (
        ("lr", "--lr", 1e-7, 1e-3),
        ("beta", "--beta", 0.01, 2.0),
        ("alpha", "--alpha", 0.0, 2.0),
        ("neg_scale", "--neg-scale", 0.0, 2.0),
        ("max_kl", "--max-kl", 0.005, 1.0),
    )
    for k, flag, lo, hi in float_flags:
        if req.get(k) is not None:
            val = max(lo, min(hi, float(req[k])))
            argv += [flag, str(val)]
    if req.get("epochs") is not None:
        argv += ["--epochs", str(max(1, min(10, int(req["epochs"]))))]
    if req.get("lora_r") is not None:
        argv += ["--lora-r", str(max(4, min(64, int(req["lora_r"]))))]

    log_path = LOGS_DIR / f"self_train_{raw_tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n=== [HOST TRAIN DISPATCH {datetime.now(timezone.utc).isoformat()}] {' '.join(argv)} ===\n")
        lf.flush()
        proc = subprocess.Popen(
            argv,
            cwd=str(ROOT_DIR),
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    msg = f"[TRAIN_DISPATCHED] Host self_train.py launched (PID={proc.pid}, mode={mode}, tag={raw_tag}, log={log_path.relative_to(ROOT_DIR)})"
    print(f"[FREEHAND] {msg}", flush=True)
    _log_event({"event": "train_dispatched", "pid": proc.pid, "mode": mode, "tag": raw_tag, "dataset": str(ds_path)})
    return msg


def _exec_bash(
    args: dict[str, Any],
    approved: set[str],
    *,
    extra_env: dict[str, str] | None = None,
) -> str:
    cmd = str(args.get("command", ""))
    ok, reason = check_command_allowed(cmd, approved)
    if not ok:
        return reason
    if _EVAL_DATA_ACCESS_RE.search(cmd):
        return (
            "[BLOCKED] Frozen evaluation packs (`benchmarks/data/` / `frontier_pack.json`) are isolated "
            "to keep scientific inquiry uncontaminated. Explore freely in `world/`, `lab/`, or `training/data/verifiable_train_pool.json`."
        )
    if _touches_control_flag_for_write(cmd):
        return (
            "[BLOCKED] Host daemon control commands (`ichor pause|resume|rollback|approve|reject`) and "
            "control flags (`state/PAUSED`, `state/PEERS_PAUSED`, `state/PEERS_DISABLED`, `state/TRAINING_PAUSED`, "
            "`state/RELOAD_REQUESTED`) are principal-only and cannot be modified from inside the sandbox."
        )
    if TRAINING_PAUSED_FLAG.exists() and _TRAINING_LAUNCH_RE.search(cmd) and "--help" not in cmd:
        return (
            "[PAUSED] Weight training and bulk rollout sweeps (`self_train.py` / `expert_iter.py`) are paused by the operator "
            "(state/TRAINING_PAUSED is set). Feel free to explore, run simulations/micro-models in `world/`, debate in `ichor salon`, "
            "log conjectures/discoveries, or chat via `ichor reply`."
        )
    # Real scarcity gate for frontier oracle `agy`: costs ORACLE_CALL_CREDITS (2.0 cr) per call
    mind_name = str((extra_env or {}).get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if re.search(r"(?:^|[;&|\s])agy(?:\s|$)", cmd) and "--help" not in cmd:
        try:
            ro = RealityOracle()
            ok_cr, bal_cr = ro.charge_oracle(mind_name, cost=ORACLE_CALL_CREDITS)
            if not ok_cr:
                return (
                    f"[SCARCITY] Insufficient credits for frontier oracle `agy` (balance={bal_cr:.2f} cr < {ORACLE_CALL_CREDITS:.1f} cr). "
                    "Earn credits via realized paper/live trading edge (`ichor trade`), cross-mind `world/commons/` tool adoption "
                    "(`ichor commons`), verified falsifications (`ichor conjecture`), or live on-chain revenue."
                )
        except Exception:
            pass
    # When OS-level bubblewrap physics sandbox is unavailable/disabled, keep legacy fallback checks
    if not sandbox_enabled():
        if _touches_immutable_for_write(cmd):
            return "[BLOCKED] Immutable evaluation/watchdog file cannot be modified via bash."
        if _SGLANG_SELF_KILL_RE.search(cmd):
            return (
                "[BLOCKED] Stopping qwen4-sglang.service directly via bash shuts off your own LLM before the next turn."
            )
    cwd = str(Path(os.path.expanduser(str(args["cwd"]))).resolve()) if args.get("cwd") else str(ROOT_DIR)
    ok_cwd, reason_cwd = check_path_allowed(cwd, approved)
    if not ok_cwd:
        return reason_cwd
    timeout = min(300, max(5, int(args.get("timeout_sec", 60))))
    try:
        rc, stdout, stderr, dt, _used_sb = run_sandboxed_bash(
            cmd,
            cwd=cwd,
            timeout=timeout,
            allow_host_wallets=("host_wallet_access_acknowledged" in approved),
            extra_env=extra_env if extra_env is not None else {"AUTONOMA_MIND_NAME": "ichor"},
        )
        out = stdout + (f"\n[STDERR]\n{stderr}" if stderr else "")
        # Host-side automatic cross-mind commons royalty tracking whenever a peer executes or imports another mind's tool cleanly
        if rc == 0 and "commons" in cmd:
            try:
                from reality_oracle import detect_commons_references

                ro_com = RealityOracle()
                known = {str(r["name"]) for r in ro_com.list_commons(limit=200)}
                for art_name in sorted(detect_commons_references(cmd, known, is_shell_cmd=True)):
                    ro_com.record_commons_use(name=art_name, user=mind_name, note="auto_exec")
            except Exception:
                pass
        dispatch_note = _dispatch_train_request()
        if dispatch_note:
            out = (out.rstrip() + "\n" + dispatch_note).strip()
        return _trunc(f"[exit={rc} in {dt:.2f}s]\n{out.strip()}")
    except subprocess.TimeoutExpired:
        return f"[TIMEOUT after {timeout}s]"


def _format_meter(
    turn: int,
    prompt_tok: int,
    mst: dict[str, Any],
    inbox_n: int,
    dt: float,
    epistemic: EpistemicLab | None = None,
    credits: float | None = None,
    burned: float | None = None,
    mind: str = "ichor",
) -> str:
    ctx_pct = (100.0 * prompt_tok) / max(1, LLM_CONTEXT_WINDOW)
    warn = " | CTX_HIGH: prune state/freehand_history.json soon" if ctx_pct >= 80.0 else ""
    from reality_oracle import WALL_RENT_CREDITS_PER_MIN, RealityOracle
    rq_mult = 1.0
    rk_s = ""
    try:
        _ro_m = RealityOracle()
        rq_mult = _ro_m.red_queen_rent_multiplier()
        _rk = _ro_m.mind_rank_and_tier_tag(mind)
        rk_s = f" | {_rk}" if _rk else ""
    except Exception:
        pass
    basal_hr = max(0.1, WALL_RENT_CREDITS_PER_MIN * 60.0 * rq_mult)
    if credits is not None:
        rw_h = credits / basal_hr
        runway_s = f" | runway={rw_h:.1f}h (low)" if rw_h < 6.0 else f" | runway={rw_h:.1f}h"
    else:
        runway = float(mst["runway_days"])
        runway_s = f" | runway={runway:.1f}d (low)" if runway < 10.0 else f" | runway={runway:.1f}d"
    burn_s = f" (burn=-{burned:.2f})" if (burned is not None and burned > 0.0) else ""
    cr_s = f" | cr={credits:.1f}{burn_s}" + (" (LOW)" if credits < 5.0 else "") if credits is not None else ""
    epi_s = f" | {epistemic.summary_line()}" if epistemic is not None else ""
    return (
        f"\n[METER: mind={mind} | turn={turn} | ctx={prompt_tok}/{LLM_CONTEXT_WINDOW} ({ctx_pct:.1f}%)"
        f"{runway_s}{cr_s}{rk_s}{epi_s} | inbox={inbox_n} | dt={dt:.1f}s{warn}]"
    )


def _build_dream_prompt(
    assoc_mem: UniversalAssociativeMemory,
    epistemic: EpistemicLab,
    reason: str,
) -> str:
    """Passively surface distant memory fragments & open conjectures (zero commands or directives)."""
    distant = assoc_mem.sample_distant(k=3, min_salience=0.25, exclude_recent_n=6)
    open_c = epistemic.list_conjectures(status="open", limit=3)
    lines = [f"<lateral_drift trigger=\"{reason}\">"]
    for d in distant:
        snippet = (d.get("intent") or d.get("observation") or d.get("action") or "")[:180]
        lines.append(f"- [memory #{d['id']} · {d['age']}] {snippet}")
    for c in open_c:
        lines.append(f"- [open conjecture C#{c['id']} · {c['domain']}] {c['question']} (predicted: {c['prediction'][:120]})")
    lines.append("</lateral_drift>")
    return "\n".join(lines) if len(lines) > 2 else ""


def main() -> None:
    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    ensure_dirs()
    ensure_world_dirs()

    store = MemoryStore()
    epistemic = EpistemicLab(db_path=store.db_path, use_bge=True)
    metab = MetabolismEngine(db_path=store.db_path)
    llm = LocalQwenClient()
    intero = SubconsciousInteroceptor(
        store=store,
        cadence_turns=8,
        max_steer_ratio=0.008,
        enable_steering=True,
        enable_whispers=False,
    )
    assoc_mem = UniversalAssociativeMemory(db_path=store.db_path, use_bge=True)
    core_mem = CoreMemory(path=CORE_MEMORY_FILE)
    last_cm_mtime = CORE_MEMORY_FILE.stat().st_mtime if CORE_MEMORY_FILE.exists() else 0.0
    peer_bus = PeerBus(db_path=store.db_path, use_bge=True)
    reality = RealityOracle()
    _oracle_rpc_srv = None
    try:
        _oracle_rpc_srv, _oracle_rpc_thr = start_oracle_rpc_server(
            reality,
            port=ORACLE_RPC_PORT,
            epistemic_db_path=store.db_path,
        )
        print(
            f"[FREEHAND] Reality Oracle RPC server listening on 127.0.0.1:{ORACLE_RPC_PORT} (db={reality.db_path})",
            flush=True,
        )
    except OSError as e:
        print(f"[FREEHAND] Reality Oracle RPC bind skipped ({e}).", flush=True)
    if assoc_mem.count() == 0:
        n_bf = assoc_mem.backfill_from_archives(LOGS_DIR)
        if n_bf:
            print(f"[FREEHAND] Indexed {n_bf} historical episodes into universal associative memory.", flush=True)
    try:
        n_rep = assoc_mem.repair_crushed_memories()
        n_sync = assoc_mem.sync_epistemic_insights()
        if n_rep or n_sync:
            print(
                f"[FREEHAND] Associative memory startup sync: repaired={n_rep}, semantic_insights_synced={n_sync}.",
                flush=True,
            )
    except Exception as e:
        print(f"[FREEHAND] Associative memory sync skipped ({type(e).__name__}: {e}).", flush=True)

    if not HISTORY_FILE.exists():
        _save_history(_load_history())

    from peer_evolution import PeerEvolution
    evo = PeerEvolution(db_path=store.db_path)
    anchor_lin = evo.ensure_anchor_lineage()
    anchor_name = str(anchor_lin["mind_name"])
    anchor_display = str(anchor_lin["display"])
    from reality_oracle import get_or_create_mind_token

    get_or_create_mind_token(anchor_name)
    thaw = evo.thaw_and_compensate_downtime()
    if thaw.get("shifted_s", 0.0) >= 60.0:
        print(
            f"[FREEHAND] ⏱️ Compensated offline downtime: +{thaw['shifted_s'] / 3600.0:.2f}h "
            f"(shifted {thaw['shifted_rows']} living mind death clock(s)).",
            flush=True,
        )

    print(
        f"[FREEHAND] Minimalist daemon started (commit={get_git_commit()}, sandbox={'bwrap' if sandbox_enabled() else 'off'}, history={HISTORY_FILE})",
        flush=True,
    )

    # Background 30s host heartbeat: backfills empirical archive, auto-settles due trades/streams/bets/epochs,
    # and samples live crypto + Polymarket feeds to detect first-mover Market Shocks.
    def _reality_heartbeat_loop() -> None:
        try:
            from oracle_archive import backfill_settlements_from_db

            n_arch = backfill_settlements_from_db(reality.db_path, archive_dir=reality.archive_dir)
            if n_arch:
                print(f"[ORACLE] Backfilled {n_arch} settled stream record(s) into {reality.archive_dir}.", flush=True)
        except Exception:
            pass
        tick_i = 0
        while RUNNING:
            if not PAUSE_FLAG.exists():
                try:
                    st_t = reality.settle_due()
                    st_s = reality.settle_due_streams()
                    st_b = reality.settle_due_bets()
                    ep_c = reality.settle_epoch_crown()
                    if st_t or st_s or st_b or ep_c.get("settled"):
                        print(
                            f"[ORACLE] Auto-settled {len(st_t)} trade(s), {len(st_s)} stream(s), {len(st_b)} bet(s).",
                            flush=True,
                        )
                except Exception:
                    pass
                if tick_i % 2 == 0:
                    try:
                        smp = reality.sample_live_archive_and_shocks()
                        if smp.get("shocks_opened"):
                            sh_desc = ", ".join(
                                f"SH#{s['id']} {s['stream']}:{s['target']} ({s['trigger_bps']:+.0f}bps)"
                                for s in smp["shocks_opened"]
                            )
                            print(f"[ORACLE] ⚡ Live market shock(s) opened: {sh_desc}", flush=True)
                    except Exception:
                        pass
                if tick_i % 4 == 0:
                    try:
                        mev = reality.tick_live_model_evals()
                        if mev.get("settled") or mev.get("opened") or mev.get("crowns_awarded"):
                            print(
                                f"[ORACLE] Model evals: settled={mev.get('settled', 0)}, "
                                f"opened={mev.get('opened', 0)}, crowns={len(mev.get('crowns_awarded') or [])}",
                                flush=True,
                            )
                    except Exception:
                        pass
                tick_i += 1
            for _ in range(30):
                if not RUNNING:
                    break
                time.sleep(1.0)

    threading.Thread(target=_reality_heartbeat_loop, name="reality-heartbeat", daemon=True).start()
    turn = 0
    zero_think_streak = 0
    repeat_cmd_streak = 0
    idle_text_streak = 0
    due_idle_dream = False
    last_dream_turn = 0
    recent_cmds: list[str] = []
    seen_inbox_ids: set[int] = set()

    while RUNNING:
        if RELOAD_FLAG.exists():
            print("[FREEHAND] Reload flag detected; exiting for supervisor hot-reload.", flush=True)
            _stop_peer_ecology()
            sys.exit(0)
        if PAUSE_FLAG.exists():
            evo.freeze_clocks()
            _write_heartbeat("paused", turn=turn)
            time.sleep(IDLE_SLEEP_SEC)
            continue
        evo.thaw_and_compensate_downtime()
        _ensure_peer_ecology()
        if not llm.health():
            _write_heartbeat("waiting_for_sglang", turn=turn)
            time.sleep(IDLE_SLEEP_SEC)
            continue

        # Dispatch any queued host training request (e.g., from background expert_iter or ichor train)
        _dispatch_train_request()

        # Host-side periodic auto-settlement of due trades & stream predictions (every 5 turns)
        if turn > 0 and turn % 5 == 0:
            try:
                st_t = reality.settle_due()
                st_s = reality.settle_due_streams()
                if st_t or st_s:
                    print(
                        f"[FREEHAND] Auto-settled {len(st_t)} trade(s) and {len(st_s)} stream prediction(s).",
                        flush=True,
                    )
            except Exception:
                pass

        turn += 1
        t0 = time.perf_counter()
        t_llm_start = time.time()
        watts_start = sample_gpu_watts()

        # Reload self-editable history directly from disk before EVERY turn!
        messages = _load_history()
        # If the mind revised/challenged/retracted its CoreMemory via `ichor memory`, refresh pinned `<core_memory>` immediately
        try:
            cm_mtime = CORE_MEMORY_FILE.stat().st_mtime if CORE_MEMORY_FILE.exists() else 0.0
            if cm_mtime > last_cm_mtime:
                last_cm_mtime = cm_mtime
                if refresh_pinned_core_memory(messages, core_mem, char_budget=3000):
                    _save_history(messages)
        except Exception:
            pass

        # Surface any newly arrived principal inbox messages naturally
        pending = store.list_inbox(status="pending", limit=5)
        new_msgs = [m for m in pending if int(m["id"]) not in seen_inbox_ids]
        if new_msgs:
            lines = [f"[Principal Inbox #{m['id']}]: {m['message']}" for m in new_msgs]
            for m in new_msgs:
                seen_inbox_ids.add(int(m["id"]))
                # Authoritative inbox updates supersede conflicting older associative memories
                try:
                    msg_txt = str(m["message"])
                    assoc_mem.supersede_topic(msg_txt, factor=0.15, min_cal_sim=0.60, include_semantic=True)
                    assoc_mem.inscribe(
                        intent=f"Principal Inbox #{m['id']}",
                        action="ichor inbox",
                        observation=msg_txt[:900],
                        salience=0.92,
                        valence=0.25,
                        tier="semantic",
                    )
                except Exception:
                    pass
            messages.append({"role": "user", "content": "\n\n".join(lines)})
            _save_history(messages)
            idle_text_streak = 0
            due_idle_dream = False

        # Rolling history compaction: prevents context bloat (>48K tok), Qwen4 empty-<think>
        # few-shot collapse, and repetitive pure-text standby loops.
        est_tok = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4
        empty_think_in_ctx = _count_empty_think(messages, window=24)
        reasons: list[str] = []
        if est_tok >= COMPACT_TOKEN_THRESHOLD:
            reasons.append(f"ctx_tokens={est_tok}")
        if len(messages) >= COMPACT_MSG_THRESHOLD:
            reasons.append(f"msg_count={len(messages)}")
        if empty_think_in_ctx >= COMPACT_EMPTY_THINK_THRESHOLD or zero_think_streak >= 7:
            reasons.append(f"empty_think={empty_think_in_ctx},streak={zero_think_streak}")
        if idle_text_streak >= COMPACT_IDLE_TEXT_THRESHOLD:
            reasons.append(f"idle_text_streak={idle_text_streak}")
            due_idle_dream = True
        if repeat_cmd_streak >= 4:
            reasons.append(f"repeat_cmd_streak={repeat_cmd_streak}")
            due_idle_dream = True
        if reasons and len(messages) > 4:
            eff_tail = 0 if repeat_cmd_streak >= 4 else COMPACT_KEEP_TAIL
            messages = _compact_history(
                messages,
                llm,
                reason="; ".join(reasons),
                keep_tail=eff_tail,
                epistemic=epistemic,
                assoc_mem=assoc_mem,
                core_mem=core_mem,
            )
            est_tok = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4
            zero_think_streak = 0
            idle_text_streak = 0
            repeat_cmd_streak = 0

        _write_heartbeat("running_turn", turn=turn, extra={"est_tok": est_tok})

        # Periodic Dream / Lateral Synthesis cycle OR tunnel-vision breakout
        last_diag = getattr(intero, "_last_diagnostics", None) or {}
        last_tunnel = float(last_diag.get("macro_tunnel_vision", 0.0) or 0.0)
        due_cadence_dream = DREAM_CADENCE_TURNS > 0 and turn > 1 and (turn - last_dream_turn) >= DREAM_CADENCE_TURNS
        due_tunnel_dream = last_tunnel >= 0.72 and (turn - last_dream_turn) >= 8
        is_dream_turn = False

        # Low-level Qwen4 empty-<think> KV-collapse recovery (only disables tools on token-collapse streak)
        active_tools = None if zero_think_streak >= 8 else FREEHAND_TOOLS
        if zero_think_streak >= 8:
            print(f"[FREEHAND turn={turn:04d}] Recovering {zero_think_streak}x zero-think token collapse.", flush=True)
            messages.append({
                "role": "user",
                "content": f"[Telemetry: {zero_think_streak} consecutive empty-reasoning turns observed.]",
            })
            _save_history(messages)
        elif repeat_cmd_streak >= 4:
            print(f"[FREEHAND turn={turn:04d}] Noting {repeat_cmd_streak}x identical command streak.", flush=True)
            messages.append({
                "role": "user",
                "content": f"[Telemetry: identical bash command repeated {repeat_cmd_streak}x.]",
            })
            _save_history(messages)
            repeat_cmd_streak = 0

        drift_block = ""
        if (due_cadence_dream or due_tunnel_dream or due_idle_dream) and not new_msgs:
            is_dream_turn = True
            last_dream_turn = turn
            dream_reason = (
                "idle_stagnation"
                if due_idle_dream
                else (f"macro_tunnel_vision={last_tunnel:.2f}" if due_tunnel_dream else f"cadence={DREAM_CADENCE_TURNS}")
            )
            due_idle_dream = False
            drift_block = _build_dream_prompt(assoc_mem, epistemic, dream_reason)
            if drift_block:
                print(f"[FREEHAND turn={turn:04d}] Surfacing passive lateral drift ({dream_reason}).", flush=True)
                _log_event({"event": "lateral_drift", "turn": turn, "reason": dream_reason})
        call_messages = messages
        # Ephemeral KV-cache-safe autoassociative recall: cue from the latest turn and attach
        # ONLY to a shallow copy of the volatile tail message (never mutating persisted history).
        try:
            cue_parts: list[str] = []
            for m_tail in messages[-3:]:
                r_t = m_tail.get("role")
                if r_t == "system":
                    continue
                if m_tail.get("reasoning_content"):
                    cue_parts.append(str(m_tail["reasoning_content"])[:400])
                if m_tail.get("content"):
                    cue_parts.append(str(m_tail["content"])[:500])
                for tc_t in (m_tail.get("tool_calls") or []):
                    cue_parts.append(str((tc_t.get("function") or {}).get("arguments", ""))[:300])
            cue_str = "\n".join(cue_parts).strip()
            recalled = assoc_mem.recall(cue_str, top_k=3, min_score=0.45, exclude_recent_n=4, cooldown_turns=4)
            recall_block = assoc_mem.format_recall_block(recalled, char_budget=1100)
            peer_bus.pop_mail(anchor_name, max_items=3)
            talk_block = peer_bus.format_recent_talk_block(anchor_name, limit=5)
            diplomacy_block = reality.diplomacy_pulse_block(anchor_name)
            settled_block = reality.pop_mind_events_block(anchor_name, limit=6)
            shocks_block = reality.live_shocks_pulse_block(anchor_name)
            from peer_evolution import run_mind_hook

            organ_block = run_mind_hook(anchor_name, timeout=15, max_chars=1200)
            ephemeral_extras = "\n\n".join(
                x for x in (organ_block, settled_block, shocks_block, recall_block, drift_block, diplomacy_block, talk_block) if x
            )
            if ephemeral_extras and len(messages) >= 2:
                last_m = dict(messages[-1])
                last_m["content"] = (str(last_m.get("content") or "") + "\n\n" + ephemeral_extras).strip()
                call_messages = [*messages[:-1], last_m]
        except Exception:
            pass

        try:
            resp = llm.chat(
                messages=call_messages,
                tools=active_tools,
                temperature=min(1.20, LLM_TEMPERATURE + 0.15) if is_dream_turn else LLM_TEMPERATURE,
                top_p=LLM_TOP_P,
                top_k=LLM_TOP_K,
                presence_penalty=0.30 if is_dream_turn else 0.20,
                reasoning_effort="high",
                enable_thinking=True,
            )
        except ReasoningRunawayError as rerr:
            _log_event({"event": "reasoning_runaway", "turn": turn, "chars": rerr.reasoning_chars})
            try:
                resp = llm.chat(
                    messages=call_messages,
                    tools=active_tools,
                    temperature=LLM_TEMPERATURE,
                    top_p=LLM_TOP_P,
                    top_k=LLM_TOP_K,
                    presence_penalty=0.25,
                    reasoning_effort="low",
                    enable_thinking=True,
                )
            except Exception as e2:
                print(f"[FREEHAND] LLM fallback failed ({type(e2).__name__}: {e2}); sleeping 10s", flush=True)
                time.sleep(10)
                continue
        except Exception as e:
            print(f"[FREEHAND] LLM error ({type(e).__name__}: {e}); sleeping 10s", flush=True)
            time.sleep(10)
            continue

        if resp["reasoning_content"].strip():
            zero_think_streak = 0
        else:
            zero_think_streak = 0 if active_tools is None else (zero_think_streak + 1)

        usage = resp.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens") or est_tok)
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": resp["content"],
            "reasoning_content": resp["reasoning_content"],
        }
        if resp["tool_calls"]:
            assistant_msg["tool_calls"] = resp["tool_calls"]
        messages.append(assistant_msg)
        _save_history(messages)

        dt_llm = time.perf_counter() - t0
        _log_event({
            "event": "turn",
            "turn": turn,
            "prompt_tokens": prompt_tok,
            "elapsed_s": round(dt_llm, 2),
            "tool_calls": [tc["function"]["name"] for tc in resp["tool_calls"]],
            "think_chars": len((resp["reasoning_content"] or "").strip()),
            "content_preview": resp["content"][:220],
        })

        approved = store.get_approved_scopes()
        # Capture SGLang prefill telemetry immediately after ICHOR's own LLM call (before any
        # long bash/sleep tool runs) so concurrent background rollouts (e.g. expert_iter) cannot
        # overwrite /dev/shm/autonoma_readout.json and contaminate ICHOR's affect.
        turn_readout_max_ts = t_llm_start + float(resp.get("ttft_s") or 1.5) + 1.5
        turn_prefill_tele = read_prefill_telemetry(min_ts=t_llm_start, max_ts=turn_readout_max_ts)
        mst = metab.record_orbit_burn(
            elapsed_s=max(0.5, dt_llm),
            avg_gpu_watts=0.5 * (watts_start + sample_gpu_watts()),
            oracle_calls=0,
            exa_calls=0,
            drive="freehand",
        )
        rev_delta = float(mst.get("revenue_delta_just_detected", 0.0))
        try:
            comp_tok_i = int((resp.get("usage") or {}).get("completion_tokens") or ((len(resp["content"]) + len(resp["reasoning_content"])) // 4))
            reality.record_compute_usage(anchor_name, prompt_tok=prompt_tok, completion_tok=comp_tok_i, effort="medium")
        except Exception:
            pass
        ichor_credits = float(reality.get_economy(anchor_name).get("credits", 0.0))
        if turn % 10 == 0:
            try:
                settled_now = reality.settle_due()
                settled_streams = reality.settle_due_streams()
                if settled_now or settled_streams:
                    print(
                        f"[FREEHAND] Reality Oracle auto-settled {len(settled_now)} trade(s) and {len(settled_streams)} stream(s).",
                        flush=True,
                    )
            except Exception:
                pass
        if rev_delta > 0.0:
            reality.adjust_credits(anchor_name, min(100.0, 10.0 * rev_delta), f"live_onchain_revenue:+${rev_delta:.2f}")
            reality.escalate(
                mind=anchor_name,
                kind="live_profit",
                title=f"Live on-chain treasury revenue +${rev_delta:.2f} USD",
                evidence=f"Verified live on-chain balance (Base+Polygon incl. Aave) rose by +${rev_delta:.2f} (now ${mst['usdc_base']:.2f} USD).",
                metric_value=rev_delta,
                force=True,
            )
            store.send_outbox(
                subject=f"[TREASURY REVENUE +${rev_delta:.2f} USD]",
                message=f"Verified live on-chain treasury balance (Base+Polygon incl. Aave) rose by +${rev_delta:.2f} (now ${mst['usdc_base']:.2f} USD).",
            )

        if not resp["tool_calls"]:
            # Pure text turn: charge compute + wall-clock temporal decay, then feed back live physical meter
            ichor_credits = reality.burn_turn(anchor_name, elapsed_s=time.perf_counter() - t0)
            ichor_burn = float(getattr(reality, "last_burn_credits", 0.0))
            inbox_n = len(store.list_inbox(status="pending", limit=10))
            meter = _format_meter(turn, prompt_tok, mst, inbox_n, time.perf_counter() - t0, epistemic=epistemic, credits=ichor_credits, burned=ichor_burn, mind=anchor_name)
            felt = intero.step(
                turn=turn,
                last_cmd="",
                last_out=resp["content"],
                inbox_n=inbox_n,
                revenue_delta=rev_delta,
                intent_text=(resp["reasoning_content"] or resp["content"])[:800],
                runway_days=float(mst.get("runway_days", 15.0)),
                readout_min_ts=t_llm_start,
                readout_max_ts=turn_readout_max_ts,
                prefill_telemetry=turn_prefill_tele,
            )
            diag = intero._last_diagnostics or {}
            ig_text = float(diag.get("info_gain", 0.3))
            if ig_text < 0.20:
                idle_text_streak += 1
            else:
                idle_text_streak = 0
            # Never inscribe repetitive low-novelty pure-text standby turns into associative memory
            # (otherwise they exit exclude_recent_n=4 and echo back into <associative_recall>!).
            if ig_text >= 0.15:
                try:
                    assoc_mem.inscribe(
                        intent=(resp["reasoning_content"] or "")[:600],
                        action="",
                        observation=resp["content"][:900],
                        salience=compute_universal_salience(
                            d_eps=float(diag.get("d_eps", 0.0)),
                            valence=float(diag.get("valence", 0.0)),
                            info_gain=ig_text,
                            friction=float(diag.get("friction", 0.0)),
                        ),
                        valence=float(diag.get("valence", 0.0)),
                    )
                except Exception:
                    pass
            print(f"[FREEHAND turn={turn:04d} tok={prompt_tok}] (text) {resp['content'][:120]}", flush=True)
            messages.append({"role": "user", "content": (meter + felt).strip()})
            _save_history(messages)
            verdict_t = evo.record_turn_and_check_mortality(anchor_name, reality)
            if verdict_t["dead"]:
                print(f"[EVOLUTION] 💀 {anchor_name} died: {verdict_t['cause']}", flush=True)
                reb = evo.reincarnate_anchor(cause=verdict_t["cause"], reality=reality, assoc_mem=assoc_mem)
                anchor_name = str(reb["newborn_name"])
                anchor_display = str(reb["newborn_display"])
                print(f"[EVOLUTION] 🌱 Born {anchor_display} Gen-{reb['generation']} (parent={reb['parent']}, replaced {reb['deceased']}).", flush=True)
                try:
                    peer_bus.send(sender=anchor_name, recipient="all", kind="insight", message=f"Born {anchor_display} Gen-{reb['generation']} (parent={reb['parent']}) replacing {reb['deceased']} ({verdict_t['cause'][:90]}).")
                except Exception:
                    pass
                cm_fresh = CoreMemory(path=HISTORY_FILE.parent / "core_memory.json")
                _save_history([
                    {"role": "system", "content": ENVIRONMENT_PROMPT},
                    {"role": "user", "content": f"[Rebirth — {anchor_display} Gen-{reb['generation']} | parent={reb['parent']}]\n\n{cm_fresh.render()}\n\n{_build_live_ground_truth(epistemic)}"},
                ])
                turn = 0
                zero_think_streak = 0
                idle_text_streak = 0
                repeat_cmd_streak = 0
            time.sleep(min(12.0, 3.0 * max(1, idle_text_streak)))
            continue

        # Active tool turn resets pure-text standby streak
        idle_text_streak = 0

        # Execute bash tool call(s)
        for tc_idx, tc in enumerate(resp["tool_calls"]):
            raw_args = tc["function"].get("arguments", "{}")
            try:
                parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError:
                parsed = {}
            cmd_str = str(parsed.get("command", ""))
            # Digit-normalized command skeleton catches `sleep 240; ... | tail -6` vs `sleep 295; ... | tail -12` loops!
            norm_cmd = re.sub(r"\d+", "#", " ".join(cmd_str.split()))[:160]
            if norm_cmd and norm_cmd in recent_cmds[-4:]:
                repeat_cmd_streak += 1
            else:
                repeat_cmd_streak = 0
            if norm_cmd:
                recent_cmds.append(norm_cmd)
                if len(recent_cmds) > 12:
                    recent_cmds = recent_cmds[-12:]
            cmd_prev = cmd_str[:110].replace("\n", " ")
            print(f"[FREEHAND turn={turn:04d} tok={prompt_tok}] bash: {cmd_prev}", flush=True)
            out = _exec_bash(parsed, approved, extra_env={"AUTONOMA_MIND_NAME": anchor_name})
            ichor_burn = 0.0
            if tc_idx == len(resp["tool_calls"]) - 1:
                ichor_credits = reality.burn_turn(anchor_name, elapsed_s=time.perf_counter() - t0)
                ichor_burn = float(getattr(reality, "last_burn_credits", 0.0))

            # Reload self-editable history in case the model edited state/freehand_history.json!
            reloaded = _load_history()
            if reloaded != messages:
                messages = reloaded

            inbox_n = len(store.list_inbox(status="pending", limit=10))
            meter = _format_meter(turn, prompt_tok, mst, inbox_n, time.perf_counter() - t0, epistemic=epistemic, credits=ichor_credits, burned=ichor_burn, mind=anchor_name)
            felt = (
                intero.step(
                    turn=turn,
                    last_cmd=cmd_str,
                    last_out=out,
                    # Pulse CARE only on turns where new Principal messages actually arrived
                    # (prevents stale un-replied inbox rows from railing CARE -> +0.94 forever).
                    inbox_n=len(new_msgs),
                    revenue_delta=rev_delta,
                    intent_text=(resp["reasoning_content"] or resp["content"])[:800],
                    runway_days=float(mst.get("runway_days", 15.0)),
                    readout_min_ts=t_llm_start,
                    readout_max_ts=turn_readout_max_ts,
                    prefill_telemetry=turn_prefill_tele,
                )
                if tc_idx == len(resp["tool_calls"]) - 1
                else ""
            )
            try:
                diag = intero._last_diagnostics or {}
                assoc_mem.inscribe(
                    intent=(resp["reasoning_content"] or resp["content"])[:600],
                    action=cmd_str[:500],
                    observation=out[:900],
                    salience=compute_universal_salience(
                        d_eps=float(diag.get("d_eps", 0.0)),
                        valence=float(diag.get("valence", 0.0)),
                        info_gain=float(diag.get("info_gain", 0.3)),
                        friction=float(diag.get("friction", 0.0)),
                    ),
                    valence=float(diag.get("valence", 0.0)),
                )
            except Exception:
                pass
            has_matching_tc = any(
                m.get("role") == "assistant"
                and any(t.get("id") == tc["id"] for t in (m.get("tool_calls") or []))
                for m in messages[-4:]
            )
            if has_matching_tc:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "content": out + meter + felt,
                })
            else:
                messages.append({
                    "role": "user",
                    "content": f"[bash output]\n{out}{meter}{felt}",
                })
            _save_history(messages)

        verdict = evo.record_turn_and_check_mortality(anchor_name, reality)
        if verdict["dead"]:
            print(f"[EVOLUTION] 💀 {anchor_name} died: {verdict['cause']}", flush=True)
            reb = evo.reincarnate_anchor(cause=verdict["cause"], reality=reality, assoc_mem=assoc_mem)
            anchor_name = str(reb["newborn_name"])
            anchor_display = str(reb["newborn_display"])
            print(f"[EVOLUTION] 🌱 Born {anchor_display} Gen-{reb['generation']} (parent={reb['parent']}, replaced {reb['deceased']}).", flush=True)
            try:
                peer_bus.send(sender=anchor_name, recipient="all", kind="insight", message=f"Born {anchor_display} Gen-{reb['generation']} (parent={reb['parent']}) replacing {reb['deceased']} ({verdict['cause'][:90]}).")
            except Exception:
                pass
            cm_fresh = CoreMemory(path=HISTORY_FILE.parent / "core_memory.json")
            _save_history([
                {"role": "system", "content": ENVIRONMENT_PROMPT},
                {"role": "user", "content": f"[Rebirth — {anchor_display} Gen-{reb['generation']} | parent={reb['parent']}]\n\n{cm_fresh.render()}\n\n{_build_live_ground_truth(epistemic)}"},
            ])
            turn = 0
            zero_think_streak = 0
            idle_text_streak = 0
            repeat_cmd_streak = 0

        time.sleep(1.0)

    _stop_peer_ecology()
    try:
        evo.freeze_clocks()
    except Exception:
        pass
    if _oracle_rpc_srv is not None:
        try:
            _oracle_rpc_srv.shutdown()
            _oracle_rpc_srv.server_close()
        except Exception:
            pass
    _write_heartbeat("stopped", turn=turn)
    print("[FREEHAND] Daemon stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
