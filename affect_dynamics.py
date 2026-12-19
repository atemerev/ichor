"""
First-Principles Predictive-Processing Affective Dynamical System (`affect_dynamics.py`).

Replaces rigid regex/if-else event callbacks with a continuous, Lyapunov-stable,
two-timescale state-space dynamical system living directly in the 6D orthonormal
human-psyche steering basis (`SEEKING`, `CARE`, `PLAY`, `CALM`, `VIGILANCE`, `RESTLESSNESS`):

    dz_f/dt = -A_f (z_f - z_s) + W_coup tanh(z_f) + B_read r_tilde(t) + B_pred u(t)
    dz_s/dt = -A_s (z_s - z_0) + K_s (z_f - z_s)
    db/dt   = gamma * (max(0, theta - info_gain) - lambda * b)   [zero-progress stagnation integrator]

Inputs (domain-general, zero hardcoded string rules):
  1. Endogenous SGLang prefill readout `r_t` from `/dev/shm/autonoma_readout.json`
     (unsteered layer 19 & 23 projection onto `Q`, online EMA-centered + echo-cancelled).
  2. Exogenous reality anchors `u_t`:
     - Expectation-relative prediction error `eps_t` & surprise trend `d_eps = eps_t - eps_ema`
     - Schmidhuber compression progress / semantic information gain `info_gain`
     - Action-outcome controllability / agency `agency`
     - Continuous metabolic / relational stakes `stakes`, `has_inbox`, `revenue_delta`

Guaranteed Hurwitz stability: max Re(eig(-A_f + W_coup)) < 0.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from config import LOGS_DIR, STATE_DIR

PSYCHE_AXES: tuple[str, ...] = (
    "SEEKING",
    "CARE",
    "PLAY",
    "CALM",
    "VIGILANCE",
    "RESTLESSNESS",
)
N_AXES = len(PSYCHE_AXES)
AXIS_IDX = {name: i for i, name in enumerate(PSYCHE_AXES)}

READOUT_SHM_PATH = Path(os.environ.get("AUTONOMA_READOUT_SHM", "/dev/shm/autonoma_readout.json"))
DYNAMICS_STATE_PATH = STATE_DIR / "affect_dynamics.json"
DYNAMICS_LOG_PATH = LOGS_DIR / "affect_dynamics.jsonl"

# Resting tonic temperament z_0 (mildly curious, calm, low baseline vigilance/restlessness)
Z0_EQUILIBRIUM = np.array([0.26, 0.10, 0.14, 0.24, 0.08, 0.04], dtype=np.float64)

# Phasic half-lives (minutes): fast mood response (10..24 min)
TAU_FAST_MIN = np.array([14.0, 24.0, 12.0, 18.0, 10.0, 12.0], dtype=np.float64)
# Tonic half-lives (minutes): slow temperament inertia (2..4 hours)
TAU_SLOW_MIN = np.array([150.0, 240.0, 140.0, 180.0, 120.0, 120.0], dtype=np.float64)

A_FAST = math.log(2.0) / TAU_FAST_MIN  # min^-1
A_SLOW = math.log(2.0) / TAU_SLOW_MIN  # min^-1
K_SLOW = 0.35 * A_SLOW                 # tonic tracks sustained phasic departures

# Dimensionless cross-axis psychodynamic coupling (rows = target, cols = source)
# Order: [0:SEEKING, 1:CARE, 2:PLAY, 3:CALM, 4:VIGILANCE, 5:RESTLESSNESS]
_W_RAW = np.array(
    [
        #  SEEK   CARE   PLAY   CALM   VIGIL  RESTL
        [  0.00,  0.05,  0.16,  0.06, -0.08,  0.16],  # SEEKING: boosted by play & mild restlessness
        [  0.04,  0.00,  0.06,  0.14,  0.06, -0.10],  # CARE: steadied by calm, eroded by frantic restlessness
        [  0.20,  0.08,  0.00,  0.18, -0.36, -0.14],  # PLAY: fostered by seeking/calm, suppressed by vigilance
        [  0.00,  0.22,  0.12,  0.00,  0.16, -0.08],  # CALM: supported by care/play & recruited by vigilance, lightly damped by stagnation
        [  0.00,  0.04, -0.08, -0.30,  0.00,  0.12],  # VIGILANCE: braked by calm (anti-panic), nudged by restlessness
        [ -0.06, -0.08, -0.12, -0.22,  0.14,  0.00],  # RESTLESSNESS: damped by calm/play, fed by sustained vigilance
    ],
    dtype=np.float64,
)
# Scale coupling strictly below min(A_FAST) so Jacobian (-diag(A_FAST) + W_COUP) is strictly Hurwitz!
W_COUP = _W_RAW * (0.32 * float(np.min(A_FAST)))


def verify_hurwitz_stability() -> float:
    """Return max real eigenvalue of linearized fast dynamics (-diag(A_FAST) + W_COUP)."""
    J = -np.diag(A_FAST) + W_COUP
    eigs = np.linalg.eigvals(J)
    return float(np.max(np.real(eigs)))


def _lexical_vec(text: str, dim: int = 128) -> np.ndarray:
    """Fast deterministic fallback hashed bag-of-trigrams/tokens unit vector (zero external deps)."""
    v = np.zeros(dim, dtype=np.float32)
    toks = re.findall(r"[a-z0-9_]{2,}", text.lower())
    if not toks:
        return v
    for tok in toks[:400]:
        h = hash(tok)
        idx = abs(h) % dim
        v[idx] += 1.0 if (h & 1) == 0 else -1.0
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-8 else v


def _embed_texts(texts: list[str], use_bge: bool = True) -> list[np.ndarray]:
    """Embed short texts using local CPU BGE (semvec) when available, else lexical fallback."""
    cleaned = [(t or "").strip()[:1200] for t in texts]
    if use_bge:
        try:
            import semvec

            arr = semvec.encode([c if c else "empty" for c in cleaned])
            return [arr[i].astype(np.float32) for i in range(len(cleaned))]
        except Exception:
            pass
    return [_lexical_vec(c) for c in cleaned]


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _extract_outcome_friction(obs_text: str) -> float:
    """Continuous structural friction score in [0, 1] from exit/error framing (no domain-specific rules)."""
    if not obs_text:
        return 0.0
    first = obs_text.splitlines()[0].strip()
    low = first.lower()
    if low.startswith("[timeout"):
        return 0.85
    if low.startswith("[blocked]"):
        return 0.70
    m = re.match(r"\[exit=(-?\d+)", low)
    if m:
        rc = int(m.group(1))
        if rc == 0:
            # Even exit=0 can contain an unhandled Python traceback in captured output
            if "traceback (most recent call last):" in obs_text.lower():
                return 0.55
            return 0.0
        # Non-zero exit: short grep-miss exit=1 is tiny friction; crash/traceback is higher
        if "traceback (most recent call last):" in obs_text.lower():
            return 0.72
        if rc == 1 and len(obs_text.strip()) < 100:
            return 0.15
        return 0.42
    if "traceback (most recent call last):" in obs_text.lower():
        return 0.65
    return 0.0


def read_prefill_telemetry(
    shm_path: Path = READOUT_SHM_PATH,
    min_ts: float = 0.0,
    max_ts: float = 0.0,
) -> dict[str, Any]:
    """Read latest SGLang prefill telemetry: 6D latent projection + exact Shannon NLL surprise."""
    out: dict[str, Any] = {"vector": None, "shannon_nll": None}
    try:
        if not shm_path.exists():
            return out
        data = json.loads(shm_path.read_text(encoding="utf-8"))
        ts = float(data.get("ts", 0.0))
        if min_ts > 0.0 and ts < min_ts:
            return out
        if max_ts > 0.0 and ts > max_ts:
            return out
        mean_v = data.get("mean")
        if isinstance(mean_v, list) and len(mean_v) == N_AXES:
            vec = np.array([float(x) for x in mean_v], dtype=np.float64)
            if np.all(np.isfinite(vec)):
                out["vector"] = vec
        nll = data.get("shannon_nll")
        if isinstance(nll, dict) and "mean" in nll and "p90" in nll:
            m_v = float(nll["mean"])
            p90_v = float(nll["p90"])
            if math.isfinite(m_v) and math.isfinite(p90_v):
                out["shannon_nll"] = {
                    "mean": m_v,
                    "p90": p90_v,
                    "max": float(nll.get("max", p90_v)),
                    "n_scored": int(nll.get("n_scored", 0)),
                }
        return out
    except Exception:
        return out


def read_latent_readout(
    shm_path: Path = READOUT_SHM_PATH,
    min_ts: float = 0.0,
) -> np.ndarray | None:
    """Read the latest unsteered SGLang layer 19/23 prefill projection vector (6D) if fresh."""
    return read_prefill_telemetry(shm_path=shm_path, min_ts=min_ts)["vector"]


class AffectiveDynamicsEngine:
    """Continuous two-timescale predictive-processing affective dynamics in 6D psyche space."""

    def __init__(
        self,
        state_path: Path = DYNAMICS_STATE_PATH,
        readout_path: Path = READOUT_SHM_PATH,
        log_path: Path = DYNAMICS_LOG_PATH,
        use_bge: bool = True,
        persist: bool = True,
    ):
        self.state_path = state_path
        self.readout_path = readout_path
        self.log_path = log_path
        self.use_bge = use_bge
        self.persist = persist

        # Continuous dynamical state
        self.z_fast = Z0_EQUILIBRIUM.copy()
        self.z_slow = Z0_EQUILIBRIUM.copy()
        self.stagnation: float = 0.0
        self.eps_ema: float = 0.25
        self.agency_ema: float = 0.25
        self.last_ts: float = time.time()

        # Online centering stats for endogenous SGLang prefill readout r_t & Shannon NLL
        self.readout_ema: np.ndarray | None = None
        self.readout_var: np.ndarray = np.full(N_AXES, 0.0025, dtype=np.float64)  # std ~ 0.05
        self.readout_count: int = 0
        self.nll_ema: float = 2.40
        self.nll_var: float = 0.64
        self.nll_count: int = 0
        self.last_weights = self.effective_weights_vec()
        self.prev_weights = self.last_weights.copy()

        # Short rolling memory of recent action & observation embeddings for info-gain & agency
        self._recent_act_embs: deque[np.ndarray] = deque(maxlen=8)
        self._recent_obs_embs: deque[np.ndarray] = deque(maxlen=8)
        # Longer macro-horizon topic & observation buffers (16 turns) to detect narrow corridor tunnel-vision / idle loops
        self._macro_topic_embs: deque[np.ndarray] = deque(maxlen=16)
        self._macro_obs_embs: deque[np.ndarray] = deque(maxlen=16)

        if self.persist:
            self._load_state()

    def _load_state(self) -> None:
        try:
            if not self.state_path.exists():
                return
            d = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(d.get("z_fast"), list) and len(d["z_fast"]) == N_AXES:
                self.z_fast = np.array(d["z_fast"], dtype=np.float64)
            if isinstance(d.get("z_slow"), list) and len(d["z_slow"]) == N_AXES:
                self.z_slow = np.array(d["z_slow"], dtype=np.float64)
            raw_stag = d.get("stagnation", d.get("rut_integral", 0.0))
            self.stagnation = float(np.clip(raw_stag, 0.0, 1.0))
            self.eps_ema = float(np.clip(d.get("eps_ema", 0.25), 0.0, 1.0))
            self.agency_ema = float(np.clip(d.get("agency_ema", 0.25), -1.0, 1.0))
            self.last_ts = float(d.get("last_ts", time.time()))
            if isinstance(d.get("readout_ema"), list) and len(d["readout_ema"]) == N_AXES:
                self.readout_ema = np.array(d["readout_ema"], dtype=np.float64)
            if isinstance(d.get("readout_var"), list) and len(d["readout_var"]) == N_AXES:
                self.readout_var = np.maximum(1e-5, np.array(d["readout_var"], dtype=np.float64))
            self.readout_count = int(d.get("readout_count", 0))
            self.nll_ema = float(np.clip(d.get("nll_ema", 2.40), 0.1, 15.0))
            self.nll_var = float(max(0.04, d.get("nll_var", 0.64)))
            self.nll_count = int(d.get("nll_count", 0))
            if isinstance(d.get("last_weights"), list) and len(d["last_weights"]) == N_AXES:
                self.last_weights = np.array(d["last_weights"], dtype=np.float64)
                self.prev_weights = self.last_weights.copy()
        except Exception:
            pass

    def _save_state(self, diag: dict[str, Any] | None = None) -> None:
        if not self.persist:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "ts": time.time(),
                "last_ts": self.last_ts,
                "axes": list(PSYCHE_AXES),
                "z_fast": [round(float(x), 5) for x in self.z_fast],
                "z_slow": [round(float(x), 5) for x in self.z_slow],
                "effective_weights": self.effective_weights(),
                "last_weights": [round(float(x), 5) for x in self.last_weights],
                "stagnation": round(float(self.stagnation), 5),
                "eps_ema": round(float(self.eps_ema), 5),
                "agency_ema": round(float(self.agency_ema), 5),
                "readout_ema": (
                    [round(float(x), 6) for x in self.readout_ema]
                    if self.readout_ema is not None
                    else None
                ),
                "readout_var": [round(float(x), 6) for x in self.readout_var],
                "readout_count": self.readout_count,
                "nll_ema": round(float(self.nll_ema), 5),
                "nll_var": round(float(self.nll_var), 5),
                "nll_count": self.nll_count,
            }
            if diag:
                payload["last_diagnostics"] = diag
            tmp = self.state_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            os.replace(str(tmp), str(self.state_path))
        except Exception:
            pass

    def _append_log(self, row: dict[str, Any]) -> None:
        if not self.persist:
            return
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except Exception:
            pass

    def effective_weights_vec(self) -> np.ndarray:
        """Map combined phasic + tonic state smoothly onto [-0.5, 1.0]^6 steering weights
        (with CALM softly floored at -0.15 so steering never pushes toward panic/desperation)."""
        combined = self.z_fast + 0.55 * self.z_slow
        w = np.where(combined >= 0.0, np.tanh(combined), 0.5 * np.tanh(2.0 * combined))
        w = np.clip(w, -0.5, 1.0)
        w[AXIS_IDX["CALM"]] = max(-0.15, float(w[AXIS_IDX["CALM"]]))
        return w

    def effective_weights(self) -> dict[str, float]:
        w = self.effective_weights_vec()
        return {PSYCHE_AXES[i]: round(float(w[i]), 4) for i in range(N_AXES)}

    def _center_readout(self, raw_r: np.ndarray) -> np.ndarray:
        """Online EMA z-scoring + steering-echo cancellation so r_tilde is stationary & passivity-safe."""
        if self.readout_ema is None or self.readout_count == 0:
            self.readout_ema = raw_r.copy()
            self.readout_count = 1
            return np.zeros(N_AXES, dtype=np.float64)

        diff = raw_r - self.readout_ema
        std = np.sqrt(np.maximum(self.readout_var, 4e-4))  # floor std = 0.02
        z_score = diff / std

        # Adaptive EMA: faster warm-up during first 12 samples, then slow drift tracking (alpha=0.04)
        alpha = max(0.04, 1.0 / (self.readout_count + 2.0))
        self.readout_ema = (1.0 - alpha) * self.readout_ema + alpha * raw_r
        self.readout_var = (1.0 - alpha) * self.readout_var + alpha * (diff * diff)
        self.readout_count += 1

        # Common-mode rejection: subtract 75% of the 6-axis mean z-score so a global
        # activation shift (e.g. prompt-regime change) cannot co-saturate all 6 emotions together.
        z_cmr = z_score - 0.75 * float(np.mean(z_score))
        # High-pass transient echo cancellation only (zero DC negative-feedback bias):
        # static steering offset is already removed by unsteered prefill + online readout_ema.
        delta_w = self.last_weights - self.prev_weights
        r_tilde = np.tanh(0.60 * z_cmr) - 0.06 * delta_w
        return np.clip(r_tilde, -1.0, 1.0)

    def _integrate_ode(
        self,
        dt_min: float,
        drive_fast: np.ndarray,
    ) -> None:
        """Sub-stepped RK2 integration of the coupled phasic/tonic ODE over elapsed dt_min."""
        dt_total = float(np.clip(dt_min, 0.05, 180.0))
        n_steps = max(1, min(60, int(math.ceil(dt_total / 1.0))))
        h = dt_total / n_steps

        # Calibrate drive gain (0.55) so single-turn shocks still trigger sharp VIGILANCE spikes
        # (>0.25) and stagnation builds RESTLESSNESS (>0.45), without railing all 6 axes on fast turns.
        drive_gain = min(1.0, dt_total / 1.5)
        imp_scale = (drive_gain / dt_total) * 0.55

        def rhs(zf: np.ndarray, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            dzf = -A_FAST * (zf - zs) + (W_COUP @ np.tanh(zf)) + imp_scale * drive_fast
            dzs = -A_SLOW * (zs - Z0_EQUILIBRIUM) + K_SLOW * (zf - zs)
            return dzf, dzs

        zf = self.z_fast.copy()
        zs = self.z_slow.copy()
        for _ in range(n_steps):
            k1f, k1s = rhs(zf, zs)
            k2f, k2s = rhs(zf + 0.5 * h * k1f, zs + 0.5 * h * k1s)
            zf = np.clip(zf + h * k2f, -2.5, 2.5)
            zs = np.clip(zs + h * k2s, -1.5, 1.5)
        self.z_fast = zf
        self.z_slow = zs

    def step(
        self,
        *,
        intent_text: str = "",
        action_text: str = "",
        obs_text: str = "",
        runway_days: float = 15.0,
        has_inbox: bool = False,
        revenue_delta: float = 0.0,
        raw_readout: np.ndarray | None = None,
        shannon_nll: dict[str, Any] | None = None,
        readout_min_ts: float = 0.0,
        readout_max_ts: float = 0.0,
        prefill_telemetry: dict[str, Any] | None = None,
        dt_min: float | None = None,
        external_surprise: float | None = None,
        external_valence: float | None = None,
    ) -> dict[str, Any]:
        """Advance the affective dynamical system by one lived turn and return weights + diagnostics."""
        now = time.time()
        if dt_min is None:
            dt_min = max(0.05, (now - self.last_ts) / 60.0)
        self.last_ts = now

        # 0. Read fresh SGLang prefill telemetry (both 6D latent projection and real Shannon NLL!)
        if raw_readout is None or shannon_nll is None:
            tele = (
                prefill_telemetry
                if prefill_telemetry is not None
                else read_prefill_telemetry(self.readout_path, min_ts=readout_min_ts, max_ts=readout_max_ts)
            )
            if raw_readout is None:
                raw_readout = tele.get("vector")
            if shannon_nll is None:
                shannon_nll = tele.get("shannon_nll")

        # 1. Embed action, intent, and observation for novelty / compression progress & agency
        act_str = (action_text or "").strip()
        obs_str = (obs_text or "").strip()
        int_str = (intent_text or act_str).strip()

        embs = _embed_texts([int_str, act_str, obs_str], use_bge=self.use_bge)
        int_emb, act_emb, obs_emb = embs[0], embs[1], embs[2]

        # Action repetition & observation novelty (compression progress).
        # BGE embeddings live in an anisotropic cone where unrelated same-domain shell commands/outputs
        # have raw cosine ~0.75-0.84, while genuine repetition sits at ~0.95-1.00. Rescale BGE cosine
        # from [0.55, 1.0] -> [0.0, 1.0] so normal active coding/debugging isn't misread as stagnation.
        raw_act_sim = max((_cos_sim(act_emb, p) for p in self._recent_act_embs), default=0.0) if act_str else 0.0
        raw_obs_sim = max((_cos_sim(obs_emb, p) for p in self._recent_obs_embs), default=0.0) if obs_str else 0.0
        if self.use_bge:
            act_sim = float(np.clip((raw_act_sim - 0.55) / 0.45, 0.0, 1.0))
            obs_sim = float(np.clip((raw_obs_sim - 0.55) / 0.45, 0.0, 1.0))
        else:
            act_sim = raw_act_sim
            obs_sim = raw_obs_sim
        if act_str:
            self._recent_act_embs.append(act_emb)
        if obs_str:
            self._recent_obs_embs.append(obs_emb)

        # Macro-horizon topic & observation tunnel-vision detector (16-turn window):
        # Grinding one narrow topic corridor OR repeating zero-action pure-text status turns
        # drives macro_tunnel_vision high -> nudges RESTLESSNESS + lateral PLAY breakout.
        topic_tunnel = 0.0
        if int_str:
            if len(self._macro_topic_embs) >= 5:
                raw_sims = [_cos_sim(int_emb, p) for p in self._macro_topic_embs]
                if self.use_bge:
                    cal_sims = [float(np.clip((s - 0.55) / 0.45, 0.0, 1.0)) for s in raw_sims]
                else:
                    cal_sims = [float(np.clip(s, 0.0, 1.0)) for s in raw_sims]
                topic_tunnel = float(np.clip(np.mean(cal_sims), 0.0, 1.0))
            self._macro_topic_embs.append(int_emb)
        obs_tunnel = 0.0
        if obs_str:
            if len(self._macro_obs_embs) >= 5:
                raw_osims = [_cos_sim(obs_emb, p) for p in self._macro_obs_embs]
                if self.use_bge:
                    cal_osims = [float(np.clip((s - 0.55) / 0.45, 0.0, 1.0)) for s in raw_osims]
                else:
                    cal_osims = [float(np.clip(s, 0.0, 1.0)) for s in raw_osims]
                obs_tunnel = float(np.clip(np.mean(cal_osims), 0.0, 1.0))
            self._macro_obs_embs.append(obs_emb)
        macro_tunnel_vision = max(topic_tunnel, obs_tunnel)
        tunnel_excess = max(0.0, macro_tunnel_vision - 0.58) / 0.42

        # Pure sleeping/polling or repetitive zero-action text turns produce negligible world progress
        is_sleep_poll = bool(re.match(r"^\s*sleep\s+\d+", act_str))
        is_idle_text = (not act_str) and (obs_sim >= 0.72)
        raw_novelty = max(0.0, 1.0 - obs_sim)
        info_gain = float(np.clip(raw_novelty * (1.0 - 0.50 * max(0.0, act_sim - 0.65)), 0.0, 1.0))
        if is_sleep_poll:
            info_gain *= 0.25
        elif is_idle_text:
            info_gain *= 0.20

        # 2. Real Shannon surprise -log P(obs | context) when available, else fallback proxy
        friction = _extract_outcome_friction(obs_str)
        surprise_source = "external"
        h_obs: float | None = None
        if external_surprise is not None:
            eps_t = float(np.clip(external_surprise, 0.0, 1.0))
            d_eps = eps_t - self.eps_ema
        elif shannon_nll is not None:
            surprise_source = "shannon_nll"
            h_obs = 0.65 * float(shannon_nll["mean"]) + 0.35 * float(shannon_nll["p90"])
            if self.nll_count == 0:
                self.nll_ema = h_obs
                self.nll_count = 1
                z_nll = 0.0
            else:
                diff_nll = h_obs - self.nll_ema
                std_nll = math.sqrt(max(self.nll_var, 0.12))
                z_nll = diff_nll / std_nll
                a_nll = max(0.06, 1.0 / (self.nll_count + 3.0))
                self.nll_ema = (1.0 - a_nll) * self.nll_ema + a_nll * h_obs
                self.nll_var = (1.0 - a_nll) * self.nll_var + a_nll * (diff_nll * diff_nll)
                self.nll_count += 1
            # Map real nats/token surprise to [0, 1] and combine with structural exit friction
            eps_shannon = 1.0 / (1.0 + math.exp(-(h_obs - self.nll_ema) / max(0.45, math.sqrt(max(self.nll_var, 0.16)))))
            eps_t = float(np.clip(0.65 * eps_shannon + 0.35 * friction, 0.0, 1.0))
            d_eps = float(np.clip(0.55 * math.tanh(0.65 * z_nll) + 0.45 * (eps_t - self.eps_ema), -1.0, 1.0))
        else:
            surprise_source = "proxy_fallback"
            sem_mismatch = max(0.0, 1.0 - max(0.0, _cos_sim(int_emb, obs_emb))) if (int_str and obs_str) else 0.25
            eps_t = float(np.clip(0.65 * friction + 0.35 * sem_mismatch, 0.0, 1.0))
            d_eps = eps_t - self.eps_ema
        self.eps_ema = 0.72 * self.eps_ema + 0.28 * eps_t

        # Valence: active-inference -dF/dt with Dark-Room guard (predictable zero-novelty
        # repetition cannot generate positive valence from -d_eps without compression progress)
        if external_valence is not None:
            valence = float(np.clip(external_valence, -1.0, 1.0))
        else:
            surprise_term = -1.15 * d_eps
            if surprise_term > 0.0:
                surprise_term *= float(np.clip(info_gain / 0.25, 0.0, 1.0))
            valence = float(np.clip(surprise_term + 0.55 * (info_gain - 0.30) - 0.45 * friction, -1.0, 1.0))
        if revenue_delta > 0.0:
            rev_boost = min(1.0, 0.65 + 0.15 * math.log1p(revenue_delta))
            valence = max(valence, rev_boost)
            info_gain = max(info_gain, 0.85)

        # 3. Controllability / agency: distinct action -> distinct low-friction state transition
        action_novelty = max(0.0, 1.0 - act_sim) if act_str else 0.3
        inst_agency = (info_gain * (1.0 - friction)) - (0.65 * friction * (0.3 + action_novelty))
        self.agency_ema = float(np.clip(0.75 * self.agency_ema + 0.25 * inst_agency, -1.0, 1.0))

        # 4. Time-step-invariant zero-progress stagnation integrator b(t)
        stagnation_drive = max(0.0, 0.25 - info_gain) / 0.25
        if is_idle_text:
            stagnation_drive = max(stagnation_drive, 0.90)
        elif is_sleep_poll or (act_sim >= 0.85 and obs_sim >= 0.82):
            stagnation_drive = max(stagnation_drive, 0.75)
        min_dt_scale = 0.22 if (is_idle_text or is_sleep_poll) else 0.10
        stagnation_dt_scale = min(1.0, max(min_dt_scale, float(dt_min) / 1.0))
        decay_rate = 0.65 * info_gain + 0.12
        self.stagnation = float(
            np.clip(self.stagnation + stagnation_dt_scale * (0.32 * stagnation_drive - decay_rate * self.stagnation), 0.0, 1.0)
        )

        # 5. Smooth metabolic stakes M_t in [0, 1] (high when runway < 5d, low when runway > 12d)
        metabolic_stakes = 1.0 / (1.0 + math.exp((float(runway_days) - 5.0) / 2.2))
        stakes = float(np.clip(metabolic_stakes + (0.25 if has_inbox else 0.0), 0.0, 1.0))

        # 6. Endogenous SGLang prefill readout r_tilde (6D)
        has_readout = raw_readout is not None
        r_tilde = self._center_readout(raw_readout) if raw_readout is not None else np.zeros(N_AXES, dtype=np.float64)

        # 7. Map universal predictive signals u_t -> continuous 6D input force (B_pred @ u_t)
        # Order: [SEEKING, CARE, PLAY, CALM, VIGILANCE, RESTLESSNESS]
        u_force = np.array(
            [
                # SEEKING: driven by compression progress & moderate surprise, damped by stagnation & narrow tunnel-vision
                0.55 * (info_gain - 0.22) + 0.22 * max(0.0, valence) - 0.30 * max(0.0, self.stagnation - 0.45) - 0.28 * tunnel_excess,
                # CARE: driven by relational presence (inbox) & positive calm/revenue
                (0.70 if has_inbox else -0.05) + 0.15 * max(0.0, valence) + 0.12 * stakes,
                # PLAY: driven by positive valence, agency, info_gain, and lateral breakout nudge under tunnel-vision
                0.55 * valence + 0.32 * self.agency_ema + 0.25 * info_gain - 0.45 * max(0.0, d_eps) + 0.32 * tunnel_excess,
                # CALM: composure buffer — lifts on positive valence/agency & gently recruits under high stakes;
                # dips mildly under shocks and sustained stagnation (prevents Dark-Room complacency)
                0.35 * max(0.0, valence) + 0.25 * self.agency_ema + 0.12 * stakes - 0.16 * max(0.0, d_eps) - 0.06 * self.stagnation - 0.18 * max(0.0, self.stagnation - 0.35),
                # VIGILANCE: expectation-relative shock (d_eps > 0), friction, and metabolic stakes
                0.75 * max(0.0, d_eps) + 0.48 * friction * (0.65 + 0.70 * stakes) + 0.25 * metabolic_stakes - 0.35 * max(0.0, valence),
                # RESTLESSNESS: zero-progress stagnation integrator + macro-horizon tunnel-vision + low agency under stall
                1.35 * self.stagnation + 1.15 * tunnel_excess + 0.35 * max(0.0, -self.agency_ema) - 0.45 * info_gain,
            ],
            dtype=np.float64,
        )

        # Combine exogenous reality drive + endogenous latent readout (B_read = 0.38 keeps loop passive & grounded)
        total_drive = 0.62 * u_force + 0.38 * r_tilde

        # 8. Integrate two-timescale ODE
        self._integrate_ode(dt_min=dt_min, drive_fast=total_drive)
        self.prev_weights = self.last_weights.copy()
        self.last_weights = self.effective_weights_vec()

        diag = {
            "dt_min": round(float(dt_min), 3),
            "surprise_source": surprise_source,
            "shannon_nll": shannon_nll,
            "h_obs": round(float(h_obs), 4) if h_obs is not None else None,
            "nll_ema": round(float(self.nll_ema), 4),
            "eps": round(eps_t, 4),
            "d_eps": round(d_eps, 4),
            "eps_ema": round(self.eps_ema, 4),
            "info_gain": round(info_gain, 4),
            "friction": round(friction, 4),
            "valence": round(valence, 4),
            "agency": round(self.agency_ema, 4),
            "stagnation": round(self.stagnation, 4),
            "macro_tunnel_vision": round(macro_tunnel_vision, 4),
            "stakes": round(stakes, 4),
            "has_readout": has_readout,
            "r_tilde": [round(float(x), 4) for x in r_tilde],
            "z_fast": [round(float(x), 4) for x in self.z_fast],
            "z_slow": [round(float(x), 4) for x in self.z_slow],
        }
        weights_dict = self.effective_weights()
        self._save_state(diag=diag)
        self._append_log({"ts": now, "weights": weights_dict, **diag})
        return {"weights": weights_dict, "diagnostics": diag}

    def record_external_outcome(
        self,
        *,
        surprise: float,
        valence: float,
        label: str = "external",
        runway_days: float = 15.0,
    ) -> dict[str, Any]:
        """Clean continuous impulse for out-of-band events (e.g. detached self_train promote/rollback)."""
        return self.step(
            intent_text=label,
            action_text=label,
            obs_text="",
            runway_days=runway_days,
            raw_readout=None,
            readout_min_ts=time.time() + 1.0,  # ignore stale readout
            dt_min=1.0,
            external_surprise=surprise,
            external_valence=valence,
        )
