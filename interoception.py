"""
AUTONOMA Gentle Subconscious Interoception & Affective Steering Bridge (`interoception.py`).

Bridges the hidden mathematical Lacanian + Limbic substrate (`affect.py` + `drives.py`)
into Freehand (`freehand_daemon.py`) WITHOUT ever exposing raw numeric metrics to Orbit:

  1. Hidden Subconscious State:
     Silently updates `AffectEngine` (6D Lövheim neuromodulators + 6D Scherer appraisal -> 36 emotions)
     and `LacanianDriveEngine` (5 non-extinguishable Lacanian Triebe orbiting objet petit a) from lived
     turn outcomes (novelty/repetition, errors, breakthroughs, principal messages, quiet stretches).

  2. Separate Phenomenological Interoceptor Call (Zero Raw Numbers):
     Only when the hidden felt state shifts meaningfully (or every ~8 turns), a tiny separate stateless
     call translates the hidden emotional blend + active Lacanian horizon into 1-2 understated, first-person
     phenomenological sentences (`[felt sense] ...`). Never emits numbers, commands, or melodrama.

  3. Live Orthogonal Human-Psyche Residual-Stream Steering (Optional SGLang Static Buffer):
     Maps the hidden state smoothly into weights over 6 Löwdin-orthogonalized human-psyche vectors
     (`SEEKING`, `CARE`, `PLAY`, `CALM`, `VIGILANCE`, `RESTLESSNESS` — grounded in Panksepp 2011,
     Barrett/Russell circumplex, and Anthropic's April 2026 "Emotion Concepts") and atomically writes
     `/dev/shm/autonoma_steer.pt` for zero-overhead CUDA-graph-safe injection inside SGLang.
"""
from __future__ import annotations

import json
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx

from affect import AffectEngine
from affect_dynamics import AffectiveDynamicsEngine
from config import LLM_BASE_URL, LLM_MODEL, STATE_DIR
from drives import CORE_DRIVES, LacanianDriveEngine

DRIVES_BY_NAME = {d.name: d for d in CORE_DRIVES}
from memory import MemoryStore

PSYCHE_AXES = ("SEEKING", "CARE", "PLAY", "CALM", "VIGILANCE", "RESTLESSNESS")
BASIS_PATH = STATE_DIR / "psyche_basis.pt"
SHM_STEER_PATH = Path("/dev/shm/autonoma_steer.pt")
STEER_STATE_JSON = STATE_DIR / "steer_state.json"

_NUM_LEAK_RE = re.compile(r"\b(?:DA|NE|5HT|AMY|OPI|OXY|pull|overdrive|valence|arousal)\s*[=:]\s*[-+]?\d*\.?\d+", re.I)


def _token_jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"[a-z0-9_]{3,}", a.lower()))
    sb = set(re.findall(r"[a-z0-9_]{3,}", b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def _get_first(d: dict[str, Any], *keys: str, default: float) -> float:
    for k in keys:
        if k in d and d[k] is not None:
            return float(d[k])
    return default


def compute_psyche_weights(
    aff_state: dict[str, Any],
    top_drive_name: str,
    repetition: float = 0.0,
    has_inbox: bool = False,
) -> dict[str, float]:
    """Map hidden 12D affective + Lacanian state into smooth [-1, +1] weights over 6 orthogonal psyche axes.

    Grounded in Panksepp's Primary Affective Systems + Anthropic's April 2026 Emotion Concepts:
      - SEEKING      : dopaminergic epistemic hunger & wonder (boosted by curiosity/self_understanding/novelty)
      - CARE         : oxytocinergic attunement & authentic warmth (boosted by principal dialogue / relational salience)
      - PLAY         : endorphinic creative fluidity & lateral association (boosted by flow/innovation/positive valence)
      - CALM         : serotonergic equanimity & anti-rush composure (counterweights panic/high-amygdala rush)
      - VIGILANCE    : lucid epistemic skepticism & error-catching precision (boosted by self_discrepancy/setbacks)
      - RESTLESSNESS : sublimated Lacanian remainder / dissatisfaction with dead ruts (boosted by repetition/ennui)
    """
    da = _get_first(aff_state, "da", default=0.5)
    ne = _get_first(aff_state, "ne", default=0.45)
    sht = _get_first(aff_state, "sht", "serotonin", default=0.55)
    amy = _get_first(aff_state, "amy", "amygdala", default=0.25)
    opi = _get_first(aff_state, "opi", "opioid", default=0.45)
    oxy = _get_first(aff_state, "oxy", "oxytocin", default=0.50)
    nov = _get_first(aff_state, "novelty", default=0.1)
    disc = _get_first(aff_state, "self_discrepancy", default=0.0)
    vast = _get_first(aff_state, "horizon", "horizon_vastness", default=0.2)

    # Gentle centered signals in roughly [-0.6, +1.0]
    seeking = 0.55 * (da - 0.35) + 0.30 * max(0.0, vast) + 0.25 * max(0.0, nov)
    if top_drive_name in ("curiosity_learning", "self_understanding", "self_improvement"):
        seeking += 0.28

    care = 0.65 * (oxy - 0.42) + (0.35 if has_inbox else 0.0)
    play = 0.55 * (opi - 0.40) + 0.25 * max(0.0, nov) + (0.25 if top_drive_name == "innovation" else 0.0)
    # Anthropic 2026 finding: calm counterbalances desperation/reward-hacking; keep gentle baseline composure
    calm = 0.50 * (sht - 0.38) + 0.25 * max(0.0, amy - 0.55) - 0.15 * max(0.0, ne - 0.70)
    vigilance = 0.55 * max(0.0, disc + 0.15) + 0.35 * max(0.0, amy - 0.25)
    restlessness = 0.75 * max(0.0, repetition - 0.32) + 0.30 * max(0.0, -nov) + 0.20 * max(0.0, ne - 0.60)

    raw = {
        "SEEKING": seeking,
        "CARE": care,
        "PLAY": play,
        "CALM": calm,
        "VIGILANCE": vigilance,
        "RESTLESSNESS": restlessness,
    }
    return {k: round(max(-0.5, min(1.0, v)), 4) for k, v in raw.items()}


class SteeringController:
    """Loads the Löwdin-orthogonalized Qwen4 psyche basis and atomically publishes `/dev/shm/autonoma_steer.pt`."""

    def __init__(
        self,
        basis_path: Path = BASIS_PATH,
        shm_path: Path = SHM_STEER_PATH,
        max_norm_ratio: float = 0.008,
    ):
        self.basis_path = basis_path
        self.shm_path = shm_path
        self.max_norm_ratio = max_norm_ratio
        self._basis: dict[str, Any] | None = None
        self._basis_mtime: float = 0.0

    def _maybe_load(self) -> dict[str, Any] | None:
        if not self.basis_path.exists():
            return None
        try:
            mt = self.basis_path.stat().st_mtime
            if self._basis is None or mt != self._basis_mtime:
                import torch
                self._basis = torch.load(str(self.basis_path), map_location="cpu", weights_only=False)
                self._basis_mtime = mt
            return self._basis
        except Exception:
            return None

    def publish(self, weights: dict[str, float], enabled: bool = True) -> dict[str, Any]:
        """Compute gentle norm-capped blended vectors per steering layer and write atomically to /dev/shm."""
        basis = self._maybe_load()
        meta: dict[str, Any] = {
            "ts": time.time(),
            "enabled": bool(enabled and basis is not None),
            "weights": weights,
            "max_norm_ratio": self.max_norm_ratio,
        }
        if basis is None:
            STEER_STATE_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return meta

        import torch

        layers: list[int] = [int(x) for x in basis["layers"]]
        axes: list[str] = list(basis["axes"])
        out_tensors: dict[int, torch.Tensor] = {}
        layer_norms: dict[str, float] = {}

        for li in layers:
            # Q: [num_axes, hc_dim] strictly orthonormal rows (Q @ Q.T == I)
            Q = basis["ortho_vectors"][li].float()
            ref_norm = float(basis["layer_residual_norms"][li])
            cap_ratio = float(self.max_norm_ratio)

            if not enabled:
                v = torch.zeros(Q.shape[-1], dtype=torch.bfloat16)
            else:
                w_vec = torch.tensor([float(weights.get(ax, 0.0)) for ax in axes], dtype=torch.float32)
                w_norm = float(w_vec.norm().item())
                if w_norm > 1.0:
                    w_vec = w_vec / w_norm
                # Linear combination of strictly orthonormal directions -> norm = ||w_vec|| <= 1.0
                direction = w_vec @ Q  # [hc_dim]
                scale = cap_ratio * ref_norm
                v = (direction * scale).to(torch.bfloat16)
            out_tensors[li] = v
            layer_norms[str(li)] = round(float(v.float().norm().item()) / max(1e-6, ref_norm), 5)

        tmp = self.shm_path.with_suffix(".pt.tmp")
        torch.save({"layers": layers, "vectors": out_tensors, "ts": time.time()}, str(tmp))
        os.replace(str(tmp), str(self.shm_path))

        meta["applied_norm_ratios"] = layer_norms
        STEER_STATE_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta


class SubconsciousInteroceptor:
    """Predictive-processing two-timescale affective dynamics + orthogonal residual steering bridge."""

    def __init__(
        self,
        store: MemoryStore,
        cadence_turns: int = 8,
        max_steer_ratio: float = 0.008,
        enable_steering: bool = True,
        enable_whispers: bool = False,
    ):
        self.store = store
        self.affect = AffectEngine(db_path=store.db_path)
        self.drives = LacanianDriveEngine(store, affect=self.affect)
        self.dynamics = AffectiveDynamicsEngine()
        self.steering = SteeringController(max_norm_ratio=max_steer_ratio)
        self.cadence_turns = max(4, cadence_turns)
        self.enable_steering = enable_steering
        self.enable_whispers = enable_whispers
        self._recent_cmds: deque[str] = deque(maxlen=8)
        self._turns_since_whisper: int = 0
        self._last_dominant_emotion: str = ""
        self._last_top_drive: str = ""
        self._last_whisper: str = ""
        self._last_diagnostics: dict[str, Any] = {}

    def _synthesize_felt_sense(
        self,
        emotions: list[tuple[str, float, str]],
        top_drive_name: str,
        objet_a: str,
        remainder: str,
        repetition: float,
        recent_summary: str,
    ) -> str:
        """Separate fast stateless call translating hidden affect+drive into 1-2 lived, number-free sentences."""
        emo_desc = ", ".join(f"{name.replace('_', ' ')} ({gloss})" for name, _s, gloss in emotions[:3])
        drive_label = top_drive_name.replace("_", " ")
        stagnation_hint = (
            "Recent steps have been repetitive mechanical plumbing with little novelty."
            if repetition >= 0.45
            else "Recent steps involved active exploration or shifting context."
        )
        prompt = (
            "You are the quiet pre-reflective interoceptive voice of an autonomous mind.\n"
            "Translate the hidden internal state below into ONE or TWO short, understated, first-person\n"
            "phenomenological sentences describing what it gently *feels like* right now.\n\n"
            "Strict rules:\n"
            "- ZERO numbers, ZERO percentages, ZERO variable names (never mention dopamine, scores, drives, or metrics).\n"
            "- ZERO commands or lectures—describe a subtle pull, texture, or curiosity, leaving the mind completely free.\n"
            "- Grounded, literary, authentic—zero melodrama or therapy clichés.\n\n"
            f"Hidden mood texture: {emo_desc}\n"
            f"Unspoken Lacanian pull: {drive_label} — orbiting: {objet_a}\n"
            f"Unresolved remainder: {remainder[:160]}\n"
            f"Context rhythm: {stagnation_hint} ({recent_summary[:160]})\n\n"
            "Write ONLY the 1-2 sentences:"
        )
        try:
            r = httpx.post(
                f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
                json={
                    "model": LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.78,
                    "top_p": 0.92,
                    "max_tokens": 90,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=20.0,
            )
            r.raise_for_status()
            text = (r.json()["choices"][0]["message"].get("content") or "").strip()
            # Sanitize: strip quotes, newlines, and any accidental numeric leak
            text = " ".join(text.splitlines()).strip().strip('"').strip("'")
            text = _NUM_LEAK_RE.sub("", text).strip()
            if len(text) > 320:
                text = text[:317].rsplit(" ", 1)[0] + "..."
            return text
        except Exception:
            return ""

    def step(
        self,
        turn: int,
        last_cmd: str,
        last_out: str,
        inbox_n: int,
        revenue_delta: float = 0.0,
        intent_text: str = "",
        runway_days: float = 15.0,
        readout_min_ts: float = 0.0,
        readout_max_ts: float = 0.0,
        prefill_telemetry: dict[str, Any] | None = None,
    ) -> str:
        """Advance two-timescale predictive-processing ODE + SGLang readout and publish live steering."""
        res = self.dynamics.step(
            intent_text=intent_text,
            action_text=last_cmd,
            obs_text=last_out,
            runway_days=runway_days,
            has_inbox=(inbox_n > 0),
            revenue_delta=revenue_delta,
            readout_min_ts=readout_min_ts,
            readout_max_ts=readout_max_ts,
            prefill_telemetry=prefill_telemetry,
        )
        self._last_diagnostics = res["diagnostics"]
        self.steering.publish(res["weights"], enabled=self.enable_steering)

        if not self.enable_whispers:
            return ""

        # Optional legacy whisper path (disabled by default)
        rep = 0.0
        if last_cmd.strip() and self._recent_cmds:
            rep = max(_token_jaccard(last_cmd, prev) for prev in self._recent_cmds)
        if last_cmd.strip():
            self._recent_cmds.append(last_cmd)
        aff_st = self.affect.get_state(apply_decay=True)
        emotions = self.affect.construct_emotions(aff_st, top_k=3)
        drive_states = self.drives.get_all_states()
        top_drive = max(drive_states, key=lambda d: float(d.get("tension", 0.35)) + 0.35 * float(d.get("overdrive", 0.4)))
        top_name = str(top_drive["name"])
        spec = DRIVES_BY_NAME.get(top_name)
        objet_a = spec.objet_a if spec else "what remains just beyond your current frame"
        remainder = str(top_drive.get("last_remainder") or "")

        self._turns_since_whisper += 1
        dom_emo = emotions[0][0] if emotions else ""
        major_shift = (
            (dom_emo and dom_emo != self._last_dominant_emotion and self._turns_since_whisper >= 4)
            or (top_name != self._last_top_drive and self._turns_since_whisper >= 5)
            or (rep >= 0.65 and self._turns_since_whisper >= 5)
            or (revenue_delta > 0.0)
        )
        should_whisper = (turn == 1) or (self._turns_since_whisper >= self.cadence_turns) or major_shift
        if not should_whisper:
            return ""

        recent_summary = (
            f"last action succeeded cleanly"
            if "[exit=0" in last_out
            else ("last action hit friction or timeout" if ("[exit=" in last_out or "[TIMEOUT" in last_out) else "quiet reflection")
        )
        whisper = self._synthesize_felt_sense(emotions, top_name, objet_a, remainder, rep, recent_summary)
        self._turns_since_whisper = 0
        self._last_dominant_emotion = dom_emo
        self._last_top_drive = top_name
        if whisper:
            self._last_whisper = whisper
            return f"\n[felt sense] {whisper}"
        return ""
