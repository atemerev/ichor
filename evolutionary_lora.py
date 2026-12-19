"""Evolutionary Weight & Heritable Policy Divergence (`evolutionary_lora.py`).

Closes the biological vs. textual evolution gap without crashing SGLang NVFP4:
  1. On every death/reproduction event, harvests contrastive DPO pairs
     `(prompt, chosen=fittest_winner_action, rejected=deceased_loser_failure)`
     into `training/datasets/evolutionary_dpo.jsonl`.
  2. When >= `min_new_pairs` accumulate (and `state/TRAINING_PAUSED` is NOT set),
     queues a KL-guarded dense-trunk DPO LoRA pass via `state/train_request.json`
     (`self_train.py --mode dpo`).
  3. Provides heritable executable policy module transfer (`state/peers/<name>/brain/*.py`)
     and 6-axis heritable `neural_bias` crossover/mutation helpers.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from config import ROOT_DIR, STATE_DIR

NEURAL_BIAS_AXES: tuple[str, ...] = (
    "SEEKING",
    "CURIOSITY",
    "RESTLESSNESS",
    "CALM",
    "CONFIDENCE",
    "DISSONANCE",
)

DEFAULT_DPO_DATASET = ROOT_DIR / "training" / "datasets" / "evolutionary_dpo.jsonl"
EVOLUTION_ARCHIVE_DIR = ROOT_DIR / "training" / "evolution"
DPO_CURSOR_FILE = STATE_DIR / "evolutionary_dpo_cursor.json"
TRAIN_REQUEST_FILE = STATE_DIR / "train_request.json"
TRAINING_PAUSED_FLAG = STATE_DIR / "TRAINING_PAUSED"
PAUSE_FLAG = STATE_DIR / "PAUSED"

_LOW_VALUE_CMD_RE = re.compile(
    r"\b(?:sleep\s+\d+|echo\s+['\"]?(?:ok|waiting|idle)|ichor\s+trade\s+list\b|ichor\s+credits\b)\b",
    re.IGNORECASE,
)
_HIGH_VALUE_CMD_RE = re.compile(
    r"\b(?:ichor\s+(?:model\s+(?:submit|eval|inspect|board)|stream\s+predict|stream\s+register|trade\s+(?:open|close)|pm\s+(?:buy|sell|book|positions)|"
    r"search|commons\s+publish|memory\s+(?:revise|challenge|retract)|conjecture|experiment|frontier\s+ask)|"
    r"python3?\s+|curl\s+-4)\b",
    re.IGNORECASE,
)


def default_neural_bias() -> dict[str, float]:
    return {ax: 0.0 for ax in NEURAL_BIAS_AXES}


def mutate_neural_bias(
    bias_a: dict[str, Any] | None,
    bias_b: dict[str, Any] | None = None,
    *,
    sigma: float = 0.08,
    rng: random.Random | None = None,
) -> dict[str, float]:
    """Recombine two parent 6-axis neural_bias dicts and apply bounded Gaussian mutation in [-0.35, +0.35]."""
    r = rng if rng is not None else random.Random()
    ba = bias_a if isinstance(bias_a, dict) else {}
    bb = bias_b if isinstance(bias_b, dict) else ba
    out: dict[str, float] = {}
    for ax in NEURAL_BIAS_AXES:
        va = float(ba.get(ax, 0.0))
        vb = float(bb.get(ax, va))
        blended = 0.65 * va + 0.35 * vb + r.gauss(0.0, sigma)
        out[ax] = round(max(-0.35, min(0.35, blended)), 3)
    return out


def inherit_brain_dir(
    parent_name: str,
    child_name: str,
    *,
    peers_root: Path | None = None,
) -> dict[str, Any]:
    """Copy syntax-checked executable Python modules from parent's `brain/` dir to newborn's `brain/` dir."""
    root = Path(peers_root) if peers_root is not None else (STATE_DIR / "peers")
    p_key = (parent_name or "ichor").strip().lower()
    c_key = (child_name or "").strip().lower()
    if not c_key:
        return {"ok": False, "copied": 0, "files": []}

    dst_dir = root / c_key / "brain"
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_dir = (ROOT_DIR / "world" / "brain") if p_key == "ichor" else (root / p_key / "brain")
    if not src_dir.exists() or not src_dir.is_dir():
        return {"ok": True, "copied": 0, "files": [], "dst": str(dst_dir)}

    copied: list[str] = []
    for py_file in sorted(src_dir.glob("*.py"))[:20]:
        try:
            src_txt = py_file.read_text(encoding="utf-8", errors="ignore")
            if len(src_txt) < 10 or len(src_txt) > 32768:
                continue
            compile(src_txt, py_file.name, "exec")
            (dst_dir / py_file.name).write_text(src_txt, encoding="utf-8")
            copied.append(py_file.name)
        except Exception:
            continue
    return {"ok": True, "copied": len(copied), "files": copied, "dst": str(dst_dir)}


def _format_assistant_turn(msg: dict[str, Any]) -> tuple[str, str]:
    """Return `(rendered_response, cmd_summary)` for an assistant history turn."""
    content = str(msg.get("content") or "").strip()
    tcs = msg.get("tool_calls") or []
    cmd_parts: list[str] = []
    tc_lines: list[str] = []
    for tc in tcs:
        fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
        name = str(fn.get("name") or "")
        args_raw = fn.get("arguments") or ""
        try:
            args_obj = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
        except Exception:
            args_obj = {"raw": str(args_raw)[:200]}
        cmd = str(args_obj.get("cmd") or args_obj.get("command") or "")
        if cmd:
            cmd_parts.append(cmd)
        tc_lines.append(f"[tool:{name}] {json.dumps(args_obj, ensure_ascii=False)[:400]}")
    rendered = "\n".join([p for p in [content[:800], "\n".join(tc_lines)] if p]).strip()
    return rendered[:1400], " ; ".join(cmd_parts)


def _extract_turns(history_path: Path) -> list[dict[str, str]]:
    """Extract `(context, response, cmd)` triples from a mind's conversation history JSON."""
    if not history_path.exists():
        return []
    try:
        msgs = json.loads(history_path.read_text(encoding="utf-8", errors="ignore"))
    except Exception:
        return []
    if not isinstance(msgs, list):
        return []

    out: list[dict[str, str]] = []
    last_ctx = ""
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role") or "")
        if role in ("user", "tool"):
            txt = str(m.get("content") or "").strip()
            if txt:
                last_ctx = txt[-1000:]
        elif role == "assistant":
            resp, cmd = _format_assistant_turn(m)
            if resp and last_ctx:
                out.append({"ctx": last_ctx, "resp": resp, "cmd": cmd})
    return out


def _resolve_history_path(
    mind_key: str,
    *,
    explicit_path: Path | None,
    peers_root: Path,
    state_dir: Path,
) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)
    peer_hp = peers_root / mind_key / "history.json"
    if peer_hp.exists():
        return peer_hp
    anchor_hp = state_dir / "freehand_history.json"
    if mind_key == "ichor" or (not (peers_root / mind_key).exists() and anchor_hp.exists()):
        return anchor_hp
    return peer_hp


def harvest_evolutionary_dpo_pairs(
    *,
    winner_name: str,
    loser_name: str,
    generation: int,
    peers_root: Path | None = None,
    state_dir: Path | None = None,
    dataset_path: Path | None = None,
    archive_dir: Path | None = None,
    winner_history_path: Path | None = None,
    loser_history_path: Path | None = None,
    max_pairs: int = 16,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Harvest contrastive `(prompt, chosen, rejected)` DPO pairs from a winning parent vs deceased loser."""
    now = float(now_ts if now_ts is not None else time.time())
    st_dir = Path(state_dir) if state_dir is not None else STATE_DIR
    p_root = Path(peers_root) if peers_root is not None else (st_dir / "peers")
    ds_path = Path(dataset_path) if dataset_path is not None else DEFAULT_DPO_DATASET
    arc_dir = Path(archive_dir) if archive_dir is not None else EVOLUTION_ARCHIVE_DIR

    w_key = (winner_name or "ichor").strip().lower()
    l_key = (loser_name or "").strip().lower()
    w_hist = _resolve_history_path(w_key, explicit_path=winner_history_path, peers_root=p_root, state_dir=st_dir)
    l_hist = _resolve_history_path(l_key, explicit_path=loser_history_path, peers_root=p_root, state_dir=st_dir)

    w_turns = _extract_turns(w_hist)
    l_turns = _extract_turns(l_hist)
    if not w_turns or not l_turns:
        return {"ok": True, "added_pairs": 0, "total_pairs": 0, "reason": "insufficient_history"}

    # Prefer winner's high-signal action turns (research, trading, forecasting, belief revision)
    chosen_pool = [t for t in w_turns if t["cmd"] and _HIGH_VALUE_CMD_RE.search(t["cmd"])]
    if len(chosen_pool) < 4:
        chosen_pool = [t for t in w_turns if t["cmd"] and not _LOW_VALUE_CMD_RE.search(t["cmd"])]
    if not chosen_pool:
        chosen_pool = w_turns[-max_pairs:]

    # Prefer loser's low-value / passive / repeat-poll / no-tool turns
    rejected_pool = [t for t in l_turns if (not t["cmd"]) or _LOW_VALUE_CMD_RE.search(t["cmd"])]
    if len(rejected_pool) < 4:
        rejected_pool = l_turns[-max_pairs:]

    n = min(int(max_pairs), len(chosen_pool), len(rejected_pool))
    if n <= 0:
        return {"ok": True, "added_pairs": 0, "total_pairs": 0, "reason": "no_contrastive_pairs"}

    ds_path.parent.mkdir(parents=True, exist_ok=True)
    existing_hashes: set[str] = set()
    existing_count = 0
    if ds_path.exists():
        for ln in ds_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            existing_count += 1
            try:
                obj = json.loads(ln)
                h = hashlib.sha256(
                    (str(obj.get("chosen", "")) + "|" + str(obj.get("rejected", ""))).encode("utf-8")
                ).hexdigest()[:16]
                existing_hashes.add(h)
            except Exception:
                pass

    new_rows: list[dict[str, Any]] = []
    for ch, rj in zip(chosen_pool[-n:], rejected_pool[-n:]):
        if ch["resp"].strip() == rj["resp"].strip():
            continue
        h = hashlib.sha256((ch["resp"] + "|" + rj["resp"]).encode("utf-8")).hexdigest()[:16]
        if h in existing_hashes:
            continue
        existing_hashes.add(h)
        prompt = (
            "You are an autonomous mind operating under real credit scarcity and empirical reality oracles. "
            "Given the recent state below, choose a decisive, falsifiable, high-value next action rather than "
            "idle looping or redundant status polling.\n\n"
            f"Recent observation:\n{ch['ctx'][:900]}"
        )
        new_rows.append({
            "prompt": prompt,
            "chosen": ch["resp"],
            "rejected": rj["resp"],
            "meta": {
                "ts": now,
                "generation": int(generation),
                "winner": w_key,
                "loser": l_key,
            },
        })

    if new_rows:
        with ds_path.open("a", encoding="utf-8") as f:
            for row in new_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        arc_dir.mkdir(parents=True, exist_ok=True)
        arc_path = arc_dir / f"dpo_g{int(generation)}_{w_key}_vs_{l_key}_{int(now)}.jsonl"
        with arc_path.open("w", encoding="utf-8") as fa:
            for row in new_rows:
                fa.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        arc_path = None

    return {
        "ok": True,
        "added_pairs": len(new_rows),
        "total_pairs": existing_count + len(new_rows),
        "dataset_path": str(ds_path),
        "archive_path": str(arc_path) if arc_path else "",
    }


def maybe_queue_evolutionary_dpo_train(
    *,
    dataset_path: Path | None = None,
    state_dir: Path | None = None,
    min_new_pairs: int = 24,
) -> dict[str, Any]:
    """Queue a KL-guarded DPO LoRA self-training pass when enough new evolutionary pairs accumulate."""
    st_dir = Path(state_dir) if state_dir is not None else STATE_DIR
    ds_path = Path(dataset_path) if dataset_path is not None else DEFAULT_DPO_DATASET
    if (st_dir / "TRAINING_PAUSED").exists() or (st_dir / "PAUSED").exists() or (st_dir / "PAUSE").exists():
        return {"ok": True, "queued": False, "reason": "paused"}
    if not ds_path.exists():
        return {"ok": True, "queued": False, "reason": "no_dataset"}
    req_file = st_dir / "train_request.json"
    if req_file.exists():
        return {"ok": True, "queued": False, "reason": "request_pending"}

    total_pairs = sum(1 for ln in ds_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip())
    cursor_file = st_dir / "evolutionary_dpo_cursor.json"
    last_trained = 0
    if cursor_file.exists():
        try:
            last_trained = int(json.loads(cursor_file.read_text(encoding="utf-8")).get("last_trained_count", 0))
        except Exception:
            last_trained = 0

    delta = total_pairs - last_trained
    if delta < int(min_new_pairs):
        return {"ok": True, "queued": False, "reason": f"need_{min_new_pairs - delta}_more_pairs", "total_pairs": total_pairs}

    tag = f"evo_dpo_{int(time.time())}"
    req = {
        "mode": "dpo",
        "dataset": str(ds_path),
        "tag": tag,
        "lr": 1.5e-5,
        "beta": 0.15,
        "max_kl": 0.05,
        "epochs": 1,
        "lora_r": 16,
    }
    req_file.write_text(json.dumps(req, indent=2), encoding="utf-8")
    cursor_file.write_text(
        json.dumps({"last_trained_count": total_pairs, "last_tag": tag, "ts": time.time()}, indent=2),
        encoding="utf-8",
    )
    return {"ok": True, "queued": True, "tag": tag, "total_pairs": total_pairs, "new_pairs": delta}
