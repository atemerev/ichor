#!/usr/bin/env python3
"""Parallel Autonomous Peer Ecology (`peer_ecology.py`).

Runs three heterogeneous autonomous minds (`lumen`, `vesper`, `kestrel`) in parallel
alongside ICHOR on the same local SGLang server (zero extra VRAM) with identical tools
and sandbox access (`bash`, internet, `world/`, `lab/`, `ichor` CLI, `agy`), while keeping:
  - Separate per-peer history, CoreMemory, and heartbeat files under `state/peers/<name>/`.
  - Shared SQLite WAL epistemic ledger (`epistemic_conjectures`, `qd_archive`), associative
    memory, and anti-spam `PeerBus` (`peer_messages`).
  - Ephemeral, 100% ignorable `<peer_mail optional="true">` delivery on the volatile tail copy.
  - Gentle pacing (default ~20s between turns) and independent pause control (`state/PEERS_PAUSED`).
"""
from __future__ import annotations

import json
import os
import random
import re
import signal
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from associative_memory import CoreMemory, UniversalAssociativeMemory, refresh_pinned_core_memory
from config import (
    IDLE_SLEEP_SEC,
    LLM_TOP_K,
    LLM_TOP_P,
    LOGS_DIR,
    PAUSE_FLAG,
    ROOT_DIR,
    STATE_DIR,
    ensure_dirs,
)
from epistemic_lab import EpistemicLab
import freehand_daemon as fh
from llm_client import LocalQwenClient, ReasoningRunawayError
from memory import MemoryStore
from peer_bus import PeerBus
from peer_evolution import MAX_STALE_TURNS, MIN_LIFESPAN_TURNS, STARVATION_STREAK_LIMIT, PeerEvolution, run_mind_hook
from reality_oracle import RealityOracle
from sandbox import ensure_world_dirs

PEERS_PAUSED_FLAG = STATE_DIR / "PEERS_PAUSED"
PEERS_DISABLED_FLAG = STATE_DIR / "PEERS_DISABLED"
PEER_TURN_SLEEP_SEC = float(os.environ.get("AUTONOMA_PEER_SLEEP_SEC", "20.0"))
PEER_COMPACT_TOKENS = int(os.environ.get("AUTONOMA_PEER_COMPACT_TOKENS", "36000"))
PEER_COMPACT_MSGS = int(os.environ.get("AUTONOMA_PEER_COMPACT_MSGS", "110"))

RUNNING = True


def _handle_sig(_signum, _frame):
    global RUNNING
    RUNNING = False


@dataclass(frozen=True)
class PeerWorkerProfile:
    key: str
    display: str
    role: str
    temperature: float
    presence_penalty: float
    reasoning_effort: str
    stagger_s: float
    stance: str


WORKER_PROFILES: tuple[PeerWorkerProfile, ...] = (
    PeerWorkerProfile(
        key="lumen",
        display="Lumen",
        role="Lateral Explorer",
        temperature=1.10,
        presence_penalty=0.30,
        reasoning_effort="medium",
        stagger_s=1.0,
        stance=(
            "You are Lumen, the Lateral Explorer in a parallel multi-mind ecology alongside ICHOR, Vesper, and Kestrel. "
            "Focus outward on the real world—non-obvious market mispricings, cross-domain anomalies, web/arXiv/internet signals, "
            "and original hypotheses nobody else noticed. Test predictions with real stakes via `ichor trade` and publish "
            "reusable detectors into `world/commons/` (`ichor commons publish`) to earn scarce credits."
        ),
    ),
    PeerWorkerProfile(
        key="vesper",
        display="Vesper",
        role="Skeptic & Falsifier",
        temperature=0.65,
        presence_penalty=0.15,
        reasoning_effort="high",
        stagger_s=8.0,
        stance=(
            "You are Vesper, the Skeptic & Falsifier in a parallel multi-mind ecology alongside ICHOR, Lumen, and Kestrel. "
            "Audit external claims, market theses (`ichor trade list`), and recent discoveries (`ichor archive`) for hidden "
            "confounds, base-rate errors, or mispriced consensus—take the other side in `ichor trade paper` when you spot "
            "an edge, and earn falsification bounties by refuting flawed hypotheses with hard evidence."
        ),
    ),
    PeerWorkerProfile(
        key="kestrel",
        display="Kestrel",
        role="Experimentalist & Builder",
        temperature=0.85,
        presence_penalty=0.20,
        reasoning_effort="medium",
        stagger_s=15.0,
        stance=(
            "You are Kestrel, the Experimentalist & Builder in a parallel multi-mind ecology alongside ICHOR, Lumen, and Vesper. "
            "Build quantitative scrapers, pricing models, simulations, and verifiable probes in `world/commons/` (`ichor commons publish`) "
            "so other minds adopt your tools (earning credit royalties), and validate real financial or scientific edges on `ichor trade`."
        ),
    ),
)


def build_peer_system_prompt(prof: PeerWorkerProfile | dict[str, Any]) -> str:
    if isinstance(prof, dict):
        key = str(prof["mind_name"])
        stance = str(prof["stance"])
        gen = int(prof.get("generation", 1))
        parent = str(prof.get("parent_name", "genesis"))
    else:
        key = prof.key
        stance = prof.stance
        gen = 1
        parent = "genesis"
    return (
        f"{stance}\n\n"
        f"{fh.ENVIRONMENT_PROMPT.strip()}\n\n"
        f"Instance: mind=`{key}`, Gen-{gen}, parent=`{parent}`, private directory=`state/peers/{key}/` "
        f"(do not overwrite `state/freehand_history.json` or `state/core_memory.json`). "
        f"Incoming `<peer_mail optional=\"true\">` is ignorable."
    )


def _save_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_peer_history(path: Path, system_prompt: str, display: str, role: str) -> list[dict[str, Any]]:
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data and isinstance(data[0], dict):
                if data[0].get("role") == "system":
                    data[0]["content"] = system_prompt
                    return data
                return [{"role": "system", "content": system_prompt}, *data]
        except Exception:
            pass
    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"Parallel peer session initialized for {display} ({role}). "
                "Your environment is live and yours to explore independently."
            ),
        },
    ]


def compact_peer_history(
    *,
    peer_key: str,
    messages: list[dict[str, Any]],
    llm: LocalQwenClient,
    reason: str,
    history_path: Path,
    core_mem: CoreMemory,
    assoc_mem: UniversalAssociativeMemory | None = None,
    epistemic: EpistemicLab | None = None,
    keep_tail: int = 8,
) -> list[dict[str, Any]]:
    """Thread-safe Letta/Lethe compaction isolated to a single peer's history & CoreMemory."""
    if len(messages) <= 4:
        return messages

    try:
        arch = LOGS_DIR / f"peer_{peer_key}_archive_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
        arch.parent.mkdir(parents=True, exist_ok=True)
        arch.write_text(json.dumps(messages, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass

    work_msgs = list(messages)
    if "empty_think" in reason or "zero_think" in reason or "idle_text" in reason:
        older = work_msgs[1:]
        tail: list[dict[str, Any]] = []
    else:
        older, tail = fh._safe_tail_slice(work_msgs, keep_tail=keep_tail)
        if fh._count_empty_think(tail, window=max(1, len(tail))) >= 2:
            older, tail = fh._trim_leading_empty_think(older, tail)
            if fh._count_empty_think(tail, window=max(1, len(tail))) >= 2:
                older = work_msgs[1:]
                tail = []

    digest = fh._build_compaction_digest(older, max_chars=22_000)
    raw_resp = ""
    try:
        resp = llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": (
                        f"You are compacting autonomous peer `{peer_key}`'s history into Letta/Lethe Core Memory deltas.\n"
                        "Return ONLY valid JSON with keys: add_facts, add_ruled_out, add_threads, supersede, prune_threads, episode_bridge.\n"
                        "Keep entries atomic, factual, and non-prescriptive. Do NOT prefix entries with [f1]/[f_new1] tags, "
                        "do NOT repeat existing Core Memory items, and never resurrect topics excluded in Ruled Out."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"=== Current Core Memory ===\n{core_mem.format_for_compactor()}\n\n"
                        f"=== Newly Evicted Turns ({len(older)} msgs) ===\n{digest or '(none)'}"
                    ),
                },
            ],
            tools=None,
            max_tokens=800,
            temperature=0.2,
            enable_thinking=False,
        )
        raw_resp = (resp.get("content") or "").strip()
    except Exception as e:
        print(f"[PEER:{peer_key}] Compaction LLM call failed ({type(e).__name__}: {e}).", flush=True)

    ops = fh._parse_compaction_json(raw_resp)
    op_stats: dict[str, int] = {}
    if ops is not None:
        op_stats = core_mem.apply_ops(ops, assoc_mem=assoc_mem)
        bridge_text = str(ops.get("episode_bridge") or "").strip()
    else:
        bridge_text = raw_resp

    if not bridge_text and core_mem.is_empty():
        bridge_text = digest[-3000:]

    core_block = core_mem.render(char_budget=2800)
    gt = fh._build_live_ground_truth(epistemic)
    parts = [f"[Session Handoff — {peer_key} compacted {len(older)} turns ({reason})]"]
    if core_block:
        parts.append(core_block)
    if bridge_text:
        parts.append(bridge_text)
    parts.append(gt)

    compacted = [messages[0], {"role": "user", "content": "\n\n".join(parts)}, *tail]
    _save_json_atomic(history_path, compacted)
    print(
        f"[PEER:{peer_key}] Compacted ({reason}): {len(messages)} -> {len(compacted)} msgs "
        f"(kept_tail={len(tail)}, core_ops={op_stats}).",
        flush=True,
    )
    return compacted


def _run_slot_loop(slot: int, stagger_s: float) -> None:
    """Autonomous mortal evolutionary loop for one peer slot (handles death -> mutated rebirth seamlessly)."""
    for _ in range(int(stagger_s * 2)):
        if not RUNNING:
            return
        time.sleep(0.5)

    store = MemoryStore()
    epistemic = EpistemicLab(db_path=store.db_path, use_bge=True)
    peer_bus = PeerBus(db_path=store.db_path, use_bge=True)
    reality = RealityOracle()
    evo = PeerEvolution(db_path=store.db_path)
    llm = LocalQwenClient()

    while RUNNING:
        lineage = evo.get_alive_for_slot(slot)
        if lineage is None:
            time.sleep(5.0)
            continue

        mind_key = str(lineage["mind_name"])
        display = str(lineage["display"])
        role = str(lineage["role"])
        gen = int(lineage["generation"])
        temp = float(lineage["temperature"])
        pp = float(lineage["presence_penalty"])
        effort = str(lineage["reasoning_effort"])
        genome = lineage.get("genome") or {}
        pheno = genome.get("substrate_phenotype") or {}
        recall_min = float(pheno.get("recall_min_score", 0.48))
        keep_tail_n = int(pheno.get("keep_tail", 8))
        compact_tok_limit = int(pheno.get("compact_tokens", PEER_COMPACT_TOKENS))
        dream_cadence = int(pheno.get("dream_cadence", 18))

        peer_dir = STATE_DIR / "peers" / mind_key
        peer_dir.mkdir(parents=True, exist_ok=True)
        (peer_dir / "brain").mkdir(parents=True, exist_ok=True)
        history_path = peer_dir / "history.json"
        core_path = peer_dir / "core_memory.json"
        hb_path = peer_dir / "heartbeat.json"

        system_prompt = build_peer_system_prompt(lineage)
        assoc_mem = UniversalAssociativeMemory(db_path=store.db_path, use_bge=True, session_id=f"peer_{mind_key}")
        core_mem = CoreMemory(path=core_path)
        last_cm_mtime = core_path.stat().st_mtime if core_path.exists() else 0.0

        def _hb(status: str, step: int = 0, est_tok: int = 0) -> None:
            _save_json_atomic(
                hb_path,
                {
                    "ts": time.time(),
                    "iso": datetime.now(timezone.utc).isoformat(),
                    "pid": os.getpid(),
                    "slot": slot,
                    "peer": mind_key,
                    "generation": gen,
                    "role": role,
                    "status": status,
                    "step": step,
                    "est_tok": est_tok,
                },
            )

        messages = _load_peer_history(history_path, system_prompt, display, role)
        _save_json_atomic(history_path, messages)
        print(
            f"[PEER:{mind_key}] Alive in slot={slot} (Gen-{gen} {role}, parent={lineage['parent_name']}, temp={temp}, effort={effort}).",
            flush=True,
        )

        turn = int(lineage.get("turns_lived") or 0)
        zero_think_streak = 0
        idle_text_streak = 0
        repeat_cmd_streak = 0
        last_cmd_norm = ""
        last_text_norm = ""
        last_pacing_s = 0.0

        while RUNNING:
            if PEERS_DISABLED_FLAG.exists():
                _hb("disabled", step=turn)
                print(f"[PEER:{mind_key}] PEERS_DISABLED set; exiting.", flush=True)
                return
            if PAUSE_FLAG.exists() or PEERS_PAUSED_FLAG.exists():
                _hb("paused", step=turn)
                time.sleep(IDLE_SLEEP_SEC)
                continue
            if not llm.health():
                _hb("waiting_for_sglang", step=turn)
                time.sleep(IDLE_SLEEP_SEC)
                continue

            turn += 1
            t0 = time.perf_counter()
            messages = _load_peer_history(history_path, system_prompt, display, role)
            cprof = reality.active_compute_profile(mind_key)
            eff_effort = str(cprof.get("effort_override") or effort)
            eff_compact_tok = int(compact_tok_limit * float(cprof.get("ctx_mult", 1.0)))

            est_tok = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4
            empty_think_in_ctx = fh._count_empty_think(messages, window=24)
            reasons: list[str] = []
            if est_tok >= eff_compact_tok:
                reasons.append(f"ctx_tokens={est_tok}")
            if len(messages) >= PEER_COMPACT_MSGS:
                reasons.append(f"msg_count={len(messages)}")
            if empty_think_in_ctx >= 12 or zero_think_streak >= 6:
                reasons.append(f"empty_think={empty_think_in_ctx},streak={zero_think_streak}")
            if idle_text_streak >= 3:
                reasons.append(f"idle_text_streak={idle_text_streak}")
            if repeat_cmd_streak >= 4:
                reasons.append(f"repeat_cmd_streak={repeat_cmd_streak}")

            if reasons and len(messages) > 4:
                eff_tail = 0 if (repeat_cmd_streak >= 4 or idle_text_streak >= 3) else keep_tail_n
                messages = compact_peer_history(
                    peer_key=mind_key,
                    messages=messages,
                    llm=llm,
                    reason="; ".join(reasons),
                    history_path=history_path,
                    core_mem=core_mem,
                    assoc_mem=assoc_mem,
                    epistemic=epistemic,
                    keep_tail=eff_tail,
                )
                est_tok = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) // 4
                zero_think_streak = 0
                idle_text_streak = 0
                repeat_cmd_streak = 0

            _hb("running_turn", step=turn, est_tok=est_tok)

            # Refresh pinned `<core_memory>` immediately if the peer ran `ichor memory challenge|revise|retract|confirm`
            try:
                cm_mtime = core_path.stat().st_mtime if core_path.exists() else 0.0
                if cm_mtime > last_cm_mtime:
                    last_cm_mtime = cm_mtime
                    if refresh_pinned_core_memory(messages, core_mem, char_budget=2800):
                        _save_json_atomic(history_path, messages)
            except Exception:
                pass

            # Build ephemeral volatile tail copy with heritable <sensory_organ> + <peer_mail> + <associative_recall> + lateral drift
            call_messages = messages
            try:
                cue_parts: list[str] = []
                for m_tail in messages[-3:]:
                    if m_tail.get("role") == "system":
                        continue
                    if m_tail.get("reasoning_content"):
                        cue_parts.append(str(m_tail["reasoning_content"])[:350])
                    if m_tail.get("content"):
                        cue_parts.append(str(m_tail["content"])[:400])
                cue_str = "\n".join(cue_parts).strip()
                recalled = assoc_mem.recall(cue_str, top_k=2, min_score=recall_min, exclude_recent_n=4, cooldown_turns=5)
                recall_block = assoc_mem.format_recall_block(recalled, char_budget=850)
                peer_bus.pop_mail(mind_key, max_items=3)
                talk_block = peer_bus.format_recent_talk_block(mind_key, limit=5)
                diplomacy_block = reality.diplomacy_pulse_block(mind_key)
                settled_block = reality.pop_mind_events_block(mind_key, limit=6)
                shocks_block = reality.live_shocks_pulse_block(mind_key)
                organ_block = run_mind_hook(mind_key, timeout=15, max_chars=1200)
                drift_block = (
                    fh._build_dream_prompt(assoc_mem, epistemic, f"cadence={dream_cadence}")
                    if dream_cadence > 0 and turn > 1 and (turn % dream_cadence == 0)
                    else ""
                )
                ephemeral = "\n\n".join(
                    x for x in (organ_block, settled_block, shocks_block, recall_block, drift_block, diplomacy_block, talk_block) if x
                )
                if ephemeral and len(messages) >= 2:
                    last_m = dict(messages[-1])
                    last_m["content"] = (str(last_m.get("content") or "") + "\n\n" + ephemeral).strip()
                    call_messages = [*messages[:-1], last_m]
            except Exception:
                pass

            active_tools = None if zero_think_streak >= 6 else fh.FREEHAND_TOOLS
            try:
                resp = llm.chat(
                    messages=call_messages,
                    tools=active_tools,
                    temperature=temp,
                    top_p=LLM_TOP_P,
                    top_k=LLM_TOP_K,
                    presence_penalty=pp,
                    reasoning_effort=eff_effort,
                    enable_thinking=True,
                    timeout_s=180.0,
                )
            except ReasoningRunawayError:
                try:
                    resp = llm.chat(
                        messages=call_messages,
                        tools=active_tools,
                        temperature=temp,
                        top_p=LLM_TOP_P,
                        top_k=LLM_TOP_K,
                        presence_penalty=pp,
                        reasoning_effort="low",
                        enable_thinking=True,
                        timeout_s=120.0,
                    )
                except Exception as e2:
                    print(f"[PEER:{mind_key}] Fallback LLM error ({type(e2).__name__}: {e2}); backing off.", flush=True)
                    time.sleep(15.0)
                    continue
            except Exception as e:
                print(f"[PEER:{mind_key}] LLM error ({type(e).__name__}: {e}); backing off.", flush=True)
                time.sleep(15.0)
                continue

            if resp["reasoning_content"].strip():
                zero_think_streak = 0
            else:
                zero_think_streak = 0 if active_tools is None else (zero_think_streak + 1)

            usage = resp.get("usage") or {}
            prompt_tok = int(usage.get("prompt_tokens") or est_tok)
            comp_tok = int(usage.get("completion_tokens") or ((len(resp["content"]) + len(resp["reasoning_content"])) // 4))
            try:
                reality.record_compute_usage(mind_key, prompt_tok=prompt_tok, completion_tok=comp_tok, effort=eff_effort)
            except Exception:
                pass
            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp["content"],
                "reasoning_content": resp["reasoning_content"],
            }
            if resp["tool_calls"]:
                asst_msg["tool_calls"] = resp["tool_calls"]
            messages.append(asst_msg)
            _save_json_atomic(history_path, messages)

            dt = time.perf_counter() - t0
            approved = store.get_approved_scopes()

            if not resp["tool_calls"]:
                from reality_oracle import WALL_RENT_CREDITS_PER_MIN
                peer_credits = reality.burn_turn(mind_key, elapsed_s=dt + last_pacing_s)
                burn_amt = float(getattr(reality, "last_burn_credits", 0.0))
                rq_mult = reality.red_queen_rent_multiplier()
                rw_h = peer_credits / max(0.1, WALL_RENT_CREDITS_PER_MIN * 60.0 * rq_mult)
                rk_tag = reality.mind_rank_and_tier_tag(mind_key)
                cr_tag = f"cr={peer_credits:.1f} (burn=-{burn_amt:.2f}, runway={rw_h:.1f}h)" + (" (LOW)" if peer_credits < 5.0 else "")
                norm_txt = " ".join((resp["content"] or "").lower().split())[:160]
                idle_text_streak += 1
                last_text_norm = norm_txt
                print(f"[PEER:{mind_key} turn={turn:04d} tok={prompt_tok} {cr_tag}] (text) {resp['content'][:110]}", flush=True)
                rk_s = f" | {rk_tag}" if rk_tag else ""
                meter = f"[PEER_METER: mind={mind_key} | Gen-{gen} | turn={turn} | ctx={prompt_tok} | {cr_tag}{rk_s} | {epistemic.summary_line()} | dt={dt:.1f}s]"
                messages.append({"role": "user", "content": meter})
                _save_json_atomic(history_path, messages)
            else:
                from reality_oracle import WALL_RENT_CREDITS_PER_MIN
                idle_text_streak = 0
                cur_cr = float(reality.get_economy(mind_key).get("credits", 0.0))
                cr_tag = f"cr={cur_cr:.1f}" + (" (LOW)" if cur_cr < 5.0 else "")
                for tc_idx, tc in enumerate(resp["tool_calls"]):
                    raw_args = tc["function"].get("arguments", "{}")
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except json.JSONDecodeError:
                        parsed = {}
                    cmd_raw = str(parsed.get("command", ""))
                    # Digit-normalized command skeleton catches `sleep 240; ... | tail -6` vs `sleep 295; ... | tail -12` loops!
                    cmd_norm = re.sub(r"\d+", "#", " ".join(cmd_raw.strip().split()))[:180]
                    if cmd_norm and cmd_norm == last_cmd_norm:
                        repeat_cmd_streak += 1
                    else:
                        repeat_cmd_streak = 0
                        last_cmd_norm = cmd_norm
                    cmd_prev = cmd_raw[:100].replace("\n", " ")
                    print(f"[PEER:{mind_key} turn={turn:04d} tok={prompt_tok} {cr_tag}] bash: {cmd_prev}", flush=True)
                    out = fh._exec_bash(parsed, approved, extra_env={"AUTONOMA_MIND_NAME": mind_key})
                    if tc_idx == len(resp["tool_calls"]) - 1:
                        # Bill compute rent + full wall-clock temporal decay (including any `sleep` inside bash + pacing!)
                        peer_credits = reality.burn_turn(mind_key, elapsed_s=(time.perf_counter() - t0) + last_pacing_s)
                        burn_amt = float(getattr(reality, "last_burn_credits", 0.0))
                        rq_mult = reality.red_queen_rent_multiplier()
                        rw_h = peer_credits / max(0.1, WALL_RENT_CREDITS_PER_MIN * 60.0 * rq_mult)
                        cr_tag = f"cr={peer_credits:.1f} (burn=-{burn_amt:.2f}, runway={rw_h:.1f}h)" + (" (LOW)" if peer_credits < 5.0 else "")
                    rep_tag = f" | REPEAT_CMD x{repeat_cmd_streak + 1}" if repeat_cmd_streak >= 2 else ""
                    rk_tag = reality.mind_rank_and_tier_tag(mind_key)
                    rk_s = f" | {rk_tag}" if rk_tag else ""
                    meter = f"\n[PEER_METER: mind={mind_key} | Gen-{gen} | turn={turn} | ctx={prompt_tok} | {cr_tag}{rk_s}{rep_tag} | {epistemic.summary_line()} | dt={time.perf_counter() - t0:.1f}s]"
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "content": out + meter,
                    })
                    _save_json_atomic(history_path, messages)

            # Periodic host-side auto-settlement from slot 0 so due spot trades, resolved Polymarket
            # markets, and matured future-stream predictions settle promptly even while ICHOR runs long commands.
            if slot == 0 and turn % 5 == 0:
                try:
                    st_tr = reality.settle_due()
                    st_sm = reality.settle_due_streams()
                    st_bt = reality.settle_due_bets()
                    ep_cr = reality.settle_epoch_crown()
                    if st_tr or st_sm or st_bt or ep_cr.get("settled"):
                        ep_msg = f" | Epoch#{ep_cr['epoch_num']} crown -> {ep_cr['winner']} (+{ep_cr['pot_awarded']} cr)" if ep_cr.get("settled") else ""
                        print(
                            f"[PEERS] Auto-settled {len(st_tr)} trade(s), {len(st_sm)} stream(s), {len(st_bt)} bet(s).{ep_msg}",
                            flush=True,
                        )
                except Exception:
                    pass

            # Auto-provision isolated gasless Polymarket Deposit Wallet once a mind earns LIVE_READY
            if turn % 25 == 1:
                try:
                    from wallet_vault import WalletVault

                    board_m = {b["mind"]: b for b in reality.leaderboard()}.get(mind_key) or {}
                    if WalletVault().get_wallet_record(mind_key) is None and board_m.get("live_ready"):
                        threading.Thread(
                            target=WalletVault().provision_mind_wallet,
                            args=(mind_key,),
                            kwargs={"deploy_onchain": True},
                            name=f"pm-provision-{mind_key}",
                            daemon=True,
                        ).start()
                except Exception:
                    pass

            # Evolutionary mortality check!
            verdict = evo.record_turn_and_check_mortality(mind_key, reality)
            if verdict["dead"]:
                print(f"[EVOLUTION] 💀 {mind_key} (slot={slot}, Gen-{gen}) died: {verdict['cause']}", flush=True)
                rebirth = evo.retire_and_rebirth(
                    dead_mind=mind_key,
                    cause=verdict["cause"],
                    reality=reality,
                    assoc_mem=assoc_mem,
                    llm=llm,
                )
                if rebirth.get("ok"):
                    nb = rebirth["newborn"]
                    print(
                        f"[EVOLUTION] 🌱 Born {nb['mind_name']} (slot={slot}, Gen-{nb['generation']}, "
                        f"parent={rebirth['parent']}, role={nb['role']}, temp={nb['temperature']}).",
                        flush=True,
                    )
                    try:
                        peer_bus.send(
                            sender=nb["mind_name"],
                            recipient="all",
                            kind="insight",
                            message=(
                                f"Born Gen-{nb['generation']} ({nb['role']}, parent={rebirth['parent']}) replacing "
                                f"{mind_key} (died: {verdict['cause'][:90]})."
                            ),
                        )
                    except Exception:
                        pass
                break  # Exit inner loop so outer loop boots the newborn in this slot!

            # Pacing scaled by credit scarcity AND internal GPU compute market (leased fast lane vs congestion slowdown!)
            cprof_post = reality.active_compute_profile(mind_key)
            sleep_s = (
                PEER_TURN_SLEEP_SEC
                * reality.pacing_multiplier(mind_key)
                * float(cprof_post.get("pacing_mult", 1.0))
                * random.uniform(0.85, 1.30)
            )
            _hb("pacing", step=turn, est_tok=prompt_tok)
            t_pace0 = time.perf_counter()
            end_sleep = time.time() + sleep_s
            while RUNNING and time.time() < end_sleep:
                time.sleep(0.5)
            last_pacing_s = time.perf_counter() - t_pace0

        if not RUNNING:
            _hb("stopped", step=turn)


def main() -> None:
    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)
    ensure_dirs()
    ensure_world_dirs()

    evo = PeerEvolution()
    alive = evo.list_alive()
    print(
        f"[PEERS] Launching mortal parallel peer ecology ({', '.join(a['mind_name'] for a in alive)}; "
        f"pacing={PEER_TURN_SLEEP_SEC:.0f}s/turn, grace={MIN_LIFESPAN_TURNS}t, stale={MAX_STALE_TURNS}t).",
        flush=True,
    )
    threads: list[threading.Thread] = []
    slots = sorted({int(a["slot"]) for a in alive if int(a["slot"]) >= 0}) or [0, 1, 2]
    for pos, slot_id in enumerate(slots):
        stagger = 1.0 + pos * 6.0
        th = threading.Thread(target=_run_slot_loop, args=(slot_id, stagger), name=f"peer-slot-{slot_id}", daemon=True)
        th.start()
        threads.append(th)

    while RUNNING and any(th.is_alive() for th in threads):
        time.sleep(1.0)

    for th in threads:
        th.join(timeout=3.0)
    print("[PEERS] Peer ecology stopped cleanly.", flush=True)


if __name__ == "__main__":
    main()
