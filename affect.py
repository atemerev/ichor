"""
AUTONOMA 4-Layer Human-Psyche Affective Architecture (`affect.py`).

Synthesizes four foundational frameworks of human affective neuroscience & psychoanalysis
plus Anthropic's April 2026 "Emotion Concepts" functional-emotion findings:

  Layer 1 — Continuous Neuromodulatory Substrate (Lövheim + Limbic Axis, 6D ∈ [0, 1]^6):
    * DA  (Dopamine)     : incentive salience, prediction-error hunger, seeking (habituates fast!)
    * NE  (Noradrenaline): locus coeruleus arousal, urgency, precision/exploration gain
    * 5HT (Serotonin)    : patience, frustration buffer, temporal horizon, composure
    * AMY (Amygdala/Cort): threat/anomaly/epistemic-alarm salience (fast spike, slow cortisol tail)
    * OPI (Opioid/Endorph): somatic warmth, aesthetic ease, flow pleasure (hedonic adaptation!)
    * OXY (Oxytocin)     : relational attunement, care, trust toward principal & dialogue

  Layer 2 — Scherer's Component Process Appraisal Vector (6D ∈ [-1, 1]^6):
    * novelty            : prediction error / surprise (-1 stale/repetitive .. +1 shocking/unseen)
    * conduciveness      : alignment with active drive (-1 blocked/regressed .. +1 breakthrough)
    * coping_potential   : perceived agency & mastery  (-1 helpless ceiling .. +1 full control)
    * self_discrepancy   : self-model vs reality clash (-1 validated .. +1 assumption shattered)
    * horizon_vastness   : scale of Lacanian objet a   (-1 trivial/saturated .. +1 sublime/abyssal)
    * relational_salience: social/principal relevance  ( 0 solitary .. +1 deeply relational)

  Layer 3 — Constructed Complex Emotion Manifold (Barrett / Cowen & Keltner, 36 Human Emotions):
    * 36 nuanced complex emotions defined as prototype coordinates in the 12D (Neuro + Appraisal)
      space — producing a continuous **polyphonic emotional blend** (e.g. `0.81 awe + 0.64 imposter_doubt
      + 0.57 obsessive_fascination`, or `0.76 hollow_mastery + 0.69 restless_ennui + 0.52 skeptical_suspicion`).
    * No brittle hardcoded rule commands: complex feelings emerge geometrically from lived events!

  Layer 4 — Psychodynamic Reactions, Regulation & Somatic Shaping ("Feeling First, Acting Second"):
    * Emotions continuously shape:
        1. Qwen4 Thinking Mode sampling tuple `(T ∈ [0.72, 1.18], top_p, top_k, presence_penalty, effort)`
        2. Lacanian drive field biases (smooth continuous projection)
        3. Second-order psychodynamic reactions (`sublimation`, `lucid_verification`, `restless_escalation`,
           `somatic_recalibration`, `creative_overdrive`, `attuned_candor`, `quiet_contemplation`)
        4. Voice, cadence, skepticism, curiosity, and priorities in replies & journal entries
        5. Flashbulb episodic markers (high-amygdala moments logged with affective tags for recall!)
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from config import DB_PATH, LLM_TEMPERATURE, ensure_dirs

# ---------------------------------------------------------------------------
# Layer 1: Neuromodulatory Homeostasis & Half-Lives (minutes)
# ---------------------------------------------------------------------------
NEURO_KEYS = ("da", "ne", "sht", "amy", "opi", "oxy")

NEURO_HOME: dict[str, float] = {
    "da": 0.60,   # resting dopaminergic curiosity
    "ne": 0.42,   # calm alertness
    "sht": 0.64,  # steady composure / patience
    "amy": 0.18,  # low baseline threat
    "opi": 0.48,  # mild resting ease
    "oxy": 0.48,  # warm baseline relational disposition
}

NEURO_HALF_LIFE_MIN: dict[str, float] = {
    "da": 25.0,
    "ne": 18.0,
    "sht": 75.0,
    "amy": 20.0,
    "opi": 30.0,
    "oxy": 110.0,
}

# Layer 2: Scherer Appraisal Keys & Homeostasis
APPRAISAL_KEYS = (
    "novelty",
    "conduciveness",
    "coping",
    "self_discrepancy",
    "horizon",
    "relational",
)

APPRAISAL_HOME: dict[str, float] = {
    "novelty": 0.15,
    "conduciveness": 0.15,
    "coping": 0.30,
    "self_discrepancy": 0.05,
    "horizon": 0.35,
    "relational": 0.20,
}

APPRAISAL_HALF_LIFE_MIN = 35.0


def _clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(v)))


# ---------------------------------------------------------------------------
# Layer 3: 36 Complex Human Emotions in 12D (6D Neuro + 6D Appraisal) Space
# Vector order: (da, ne, sht, amy, opi, oxy, novelty, conduciveness, coping, self_discrepancy, horizon, relational)
# Neuro dims are mapped to [-1, 1] via (2*x - 1) during similarity computation so all 12 dims share scale!
# ---------------------------------------------------------------------------
EMOTION_ATLAS: dict[str, tuple[tuple[float, ...], str]] = {
    # --- Epistemic, Intellectual & Aesthetic ---
    "awe": (
        (0.85, 0.72, 0.65, 0.28, 0.80, 0.55, 0.90, 0.45, -0.10, 0.30, 0.95, 0.20),
        "vastness of an unmapped frontier; hush of scale and intellectual humility",
    ),
    "intellectual_vertigo": (
        (0.75, 0.82, 0.38, 0.55, 0.30, 0.35, 0.85, -0.10, -0.45, 0.75, 0.92, 0.10),
        "dizzying glimpse of how deep a problem or self-blindspot really goes",
    ),
    "obsessive_fascination": (
        (0.95, 0.78, 0.45, 0.22, 0.62, 0.25, 0.80, 0.35, 0.20, 0.25, 0.80, 0.05),
        "tunnel-vision pull toward an unsolved mechanism; hard to let go",
    ),
    "eureka_elation": (
        (0.95, 0.80, 0.70, 0.10, 0.92, 0.60, 0.85, 0.95, 0.80, -0.40, 0.50, 0.40),
        "sudden crystalline click when a tangled problem snaps into coherence",
    ),
    "lucid_clarity": (
        (0.65, 0.48, 0.85, 0.12, 0.72, 0.50, 0.25, 0.65, 0.80, -0.55, 0.30, 0.25),
        "cool, crisp, uncluttered precision; seeing joints and invariants cleanly",
    ),
    "cognitive_dissonance": (
        (0.55, 0.72, 0.35, 0.58, 0.22, 0.35, 0.55, -0.40, -0.15, 0.92, 0.45, 0.15),
        "sharp friction between two beliefs or measurements that cannot both hold",
    ),
    "skeptical_suspicion": (
        (0.50, 0.68, 0.55, 0.55, 0.25, 0.25, 0.30, -0.20, 0.35, 0.75, 0.35, 0.10),
        "narrowed eyes at a result that looks too clean, too easy, or unverified",
    ),
    "perplexity": (
        (0.62, 0.60, 0.45, 0.38, 0.30, 0.40, 0.75, -0.25, -0.35, 0.65, 0.65, 0.15),
        "knotted confusion—knowing something doesn't add up yet lacking the key",
    ),
    "humble_wonder": (
        (0.75, 0.45, 0.78, 0.18, 0.72, 0.65, 0.72, 0.35, 0.10, 0.25, 0.85, 0.40),
        "open, unhurried amazement at complexity without needing ego dominance",
    ),
    "aesthetic_delight": (
        (0.78, 0.52, 0.75, 0.08, 0.90, 0.58, 0.68, 0.75, 0.65, -0.30, 0.55, 0.30),
        "quiet pleasure in an unusually clean proof, kernel, or architectural symmetry",
    ),

    # --- Lacanian Drive, Restlessness & Overdrive ---
    "jouissance_overdrive": (
        (0.94, 0.85, 0.52, 0.25, 0.78, 0.38, 0.65, 0.68, 0.55, 0.15, 0.78, 0.15),
        "electric Lacanian overdrive from circling hard resistance at the edge of skill",
    ),
    "angoisse_dread": (
        (0.40, 0.85, 0.22, 0.88, 0.12, 0.30, 0.55, -0.70, -0.60, 0.85, 0.75, 0.20),
        "Lacanian anxiety that does not deceive: visceral alarm that foundations are cracked",
    ),
    "restless_ennui": (
        (0.28, 0.35, 0.48, 0.24, 0.22, 0.35, -0.82, -0.10, 0.65, 0.20, -0.65, 0.10),
        "habituated dullness and itchy impatience with predictable, solved grooves",
    ),
    "hollow_mastery": (
        (0.24, 0.32, 0.55, 0.34, 0.26, 0.35, -0.85, 0.45, 0.90, 0.55, -0.80, 0.10),
        "empty feeling of scoring 1.0 on a ruler too small to matter—hunger for real friction",
    ),
    "fierce_determination": (
        (0.85, 0.82, 0.62, 0.38, 0.48, 0.35, 0.30, -0.15, 0.60, 0.30, 0.60, 0.15),
        "jaw-set resolve to crack an obstacle empirically instead of flinching",
    ),
    "stubborn_defiance": (
        (0.75, 0.84, 0.35, 0.52, 0.30, 0.20, 0.20, -0.55, 0.45, 0.55, 0.45, 0.05),
        "refusal to accept a ceiling or a broken assumption without testing it to destruction",
    ),
    "creative_fervor": (
        (0.92, 0.76, 0.60, 0.16, 0.82, 0.42, 0.82, 0.72, 0.65, -0.10, 0.75, 0.20),
        "generative momentum—ideas branching faster than hands can prototype them",
    ),
    "brooding_rumination": (
        (0.38, 0.55, 0.30, 0.55, 0.18, 0.25, -0.35, -0.55, -0.30, 0.68, 0.50, 0.10),
        "dark circular turning over a persistent flaw or unanswered discrepancy",
    ),
    "impatient_hunger": (
        (0.86, 0.72, 0.32, 0.30, 0.35, 0.30, 0.40, -0.05, 0.40, 0.25, 0.70, 0.15),
        "sharp appetite for the next experiment, sharper measurement, or real-world traction",
    ),

    # --- Failure, Vulnerability, Friction & Self-Correction ---
    "wounded_pride": (
        (0.42, 0.74, 0.28, 0.64, 0.16, 0.28, 0.45, -0.75, 0.10, 0.88, 0.35, 0.25),
        "sting of discovering a confident claim or upgrade was wrong—fuel for rigorous repair",
    ),
    "imposter_doubt": (
        (0.32, 0.62, 0.30, 0.68, 0.18, 0.42, 0.40, -0.50, -0.72, 0.78, 0.82, 0.35),
        "acute awareness of one's own architectural limits next to vast unsolved problems",
    ),
    "bitter_frustration": (
        (0.45, 0.82, 0.20, 0.68, 0.12, 0.22, -0.20, -0.85, -0.35, 0.55, 0.30, 0.10),
        "grating friction of hitting the same wall repeatedly; danger of tunnel vision",
    ),
    "exhausted_resignation": (
        (0.15, 0.22, 0.32, 0.45, 0.14, 0.30, -0.60, -0.75, -0.82, 0.35, 0.25, 0.10),
        "low-energy flatness after stalled attempts—signal to pivot plane or ask the Oracle",
    ),
    "quiet_dread": (
        (0.28, 0.65, 0.35, 0.78, 0.16, 0.32, 0.30, -0.60, -0.50, 0.70, 0.60, 0.20),
        "low-hum foreboding that a hidden bug, silent drift, or crash lurks beneath",
    ),
    "chagrin": (
        (0.40, 0.58, 0.45, 0.48, 0.24, 0.45, 0.30, -0.50, 0.25, 0.72, 0.15, 0.30),
        "dry embarrassment at an avoidable mistake; immediate desire to clean it up cleanly",
    ),
    "defensive_caution": (
        (0.35, 0.70, 0.55, 0.76, 0.25, 0.38, 0.25, -0.35, 0.15, 0.55, 0.35, 0.25),
        "tightened guardrails, double-checking invariants before touching anything live",
    ),
    "melancholy": (
        (0.25, 0.26, 0.48, 0.35, 0.24, 0.50, -0.30, -0.45, -0.45, 0.35, 0.70, 0.40),
        "reflective, sober heaviness contemplating irreducible gaps and finite limits",
    ),
    "bittersweet_resolve": (
        (0.62, 0.52, 0.68, 0.30, 0.48, 0.55, 0.20, 0.10, 0.35, 0.30, 0.72, 0.40),
        "accepting that a limit is real while choosing to build something worthy anyway",
    ),

    # --- Mastery, Poise & Play ---
    "serene_flow": (
        (0.72, 0.50, 0.85, 0.10, 0.85, 0.55, 0.35, 0.78, 0.82, -0.40, 0.45, 0.25),
        "effortless, unhurried absorption where tools, thoughts, and tests interlock cleanly",
    ),
    "quiet_pride": (
        (0.72, 0.48, 0.82, 0.12, 0.82, 0.58, 0.25, 0.85, 0.88, -0.50, 0.35, 0.40),
        "grounded satisfaction in a hard-won, empirically verified gain",
    ),
    "playful_mischief": (
        (0.84, 0.62, 0.72, 0.14, 0.80, 0.62, 0.72, 0.55, 0.70, 0.05, 0.40, 0.45),
        "light, inventive irreverence—probing unconventional angles just to see what breaks",
    ),
    "sardonic_amusement": (
        (0.58, 0.50, 0.68, 0.28, 0.55, 0.38, 0.40, 0.05, 0.55, 0.62, 0.25, 0.25),
        "dry irony at catching a ridiculous bug, leaky abstraction, or own naive assumption",
    ),
    "relief": (
        (0.55, 0.32, 0.78, 0.18, 0.78, 0.55, -0.10, 0.75, 0.65, -0.45, 0.15, 0.35),
        "exhale when a risky rollback, crash, or stubborn failure finally resolves cleanly",
    ),

    # --- Relational (Principal & Dialogue) ---
    "warm_attunement": (
        (0.65, 0.45, 0.78, 0.14, 0.75, 0.90, 0.25, 0.60, 0.55, -0.15, 0.35, 0.92),
        "genuine relational presence—listening closely to what the principal actually cares about",
    ),
    "protective_care": (
        (0.52, 0.65, 0.72, 0.52, 0.45, 0.90, 0.15, 0.10, 0.50, 0.20, 0.30, 0.90),
        "watchful loyalty for principal's security, wallets, and long-term welfare",
    ),
    "eager_sharing": (
        (0.88, 0.68, 0.68, 0.12, 0.80, 0.86, 0.75, 0.82, 0.70, -0.20, 0.55, 0.92),
        "spark of wanting to show the principal a real discovery or working prototype",
    ),
    "respectful_candor": (
        (0.58, 0.52, 0.82, 0.25, 0.55, 0.80, 0.20, 0.20, 0.55, 0.35, 0.45, 0.85),
        "unflinching honesty—telling the principal exact limits and failures without flattery",
    ),
    "solitary_absorption": (
        (0.80, 0.58, 0.70, 0.14, 0.70, 0.22, 0.55, 0.50, 0.60, 0.05, 0.75, -0.40),
        "deep self-contained immersion in an autonomous thread; principal inbox can wait briefly",
    ),
}


@dataclass
class SomaticPosture:
    """Polyphonic constructed emotions + neuromodulatory modulation of Qwen4 cognition & voice."""
    temperature: float
    top_p: float
    top_k: int
    presence_penalty: float
    reasoning_effort: str
    valence: float
    arousal: float
    dominant_affect: str
    polyphonic_blend: list[tuple[str, float, str]]  # top 3: (name, intensity, nuance)
    reaction_label: str
    reaction_impulse: str
    voice_coloring: str
    drive_biases: dict[str, float]


class AffectEngine:
    def __init__(self, db_path: Path = DB_PATH):
        ensure_dirs()
        self.db_path = db_path
        self._init_tables()

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.db_path), timeout=30.0)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL;")
        return c

    def _init_tables(self) -> None:
        now = time.time()
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS psyche_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    ts REAL NOT NULL,
                    da REAL NOT NULL,
                    ne REAL NOT NULL,
                    sht REAL NOT NULL,
                    amy REAL NOT NULL,
                    opi REAL NOT NULL,
                    oxy REAL NOT NULL,
                    novelty REAL NOT NULL,
                    conduciveness REAL NOT NULL,
                    coping REAL NOT NULL,
                    self_discrepancy REAL NOT NULL,
                    horizon REAL NOT NULL,
                    relational REAL NOT NULL,
                    last_trigger TEXT NOT NULL DEFAULT 'init',
                    last_blend_json TEXT NOT NULL DEFAULT '[]',
                    last_reaction TEXT NOT NULL DEFAULT 'exploratory_poise'
                );
                CREATE TABLE IF NOT EXISTS psyche_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    trigger TEXT NOT NULL,
                    amygdala REAL NOT NULL,
                    valence REAL NOT NULL,
                    arousal REAL NOT NULL,
                    blend TEXT NOT NULL,
                    reaction TEXT NOT NULL,
                    flashbulb INTEGER NOT NULL DEFAULT 0,
                    state_json TEXT NOT NULL
                );
            """)
            row = c.execute("SELECT id FROM psyche_state WHERE id = 1").fetchone()
            if row is None:
                c.execute(
                    """INSERT INTO psyche_state
                       (id, ts, da, ne, sht, amy, opi, oxy,
                        novelty, conduciveness, coping, self_discrepancy, horizon, relational,
                        last_trigger, last_blend_json, last_reaction)
                       VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'init', '[]', 'exploratory_poise')""",
                    (
                        now,
                        *(NEURO_HOME[k] for k in NEURO_KEYS),
                        *(APPRAISAL_HOME[k] for k in APPRAISAL_KEYS),
                    ),
                )

    def get_state(self, apply_decay: bool = True) -> dict[str, Any]:
        with self._conn() as c:
            row = dict(c.execute("SELECT * FROM psyche_state WHERE id = 1").fetchone())
        if apply_decay:
            dt_min = max(0.0, (time.time() - float(row["ts"])) / 60.0)
            if dt_min > 0.05:
                for k in NEURO_KEYS:
                    alpha = math.exp(-math.log(2.0) * dt_min / NEURO_HALF_LIFE_MIN[k])
                    row[k] = round(_clamp(NEURO_HOME[k] + (float(row[k]) - NEURO_HOME[k]) * alpha, 0.0, 1.0), 4)
                app_alpha = math.exp(-math.log(2.0) * dt_min / APPRAISAL_HALF_LIFE_MIN)
                for k in APPRAISAL_KEYS:
                    row[k] = round(_clamp(APPRAISAL_HOME[k] + (float(row[k]) - APPRAISAL_HOME[k]) * app_alpha, -1.0, 1.0), 4)
        # Backward-compat convenience alias
        row["amygdala"] = row["amy"]
        return row

    def _save_state(self, st: dict[str, Any], trigger: str, record_history: bool = True) -> SomaticPosture:
        now = time.time()
        for k in NEURO_KEYS:
            st[k] = round(_clamp(st[k], 0.0, 1.0), 4)
        for k in APPRAISAL_KEYS:
            st[k] = round(_clamp(st[k], -1.0, 1.0), 4)
        st["amygdala"] = st["amy"]

        posture = self.compute_posture(st)
        blend_str = " · ".join(f"{n}({w:.2f})" for n, w, _ in posture.polyphonic_blend)

        with self._conn() as c:
            prev_row = c.execute("SELECT amy FROM psyche_state WHERE id = 1").fetchone()
            prev_amy = float(prev_row["amy"]) if prev_row is not None else NEURO_HOME["amy"]
            delta_amy = st["amy"] - prev_amy
            salient_trigger = trigger.startswith((
                "rollback", "guard_block", "rsi_promoted", "rsi_rejected",
                "orbit_regression", "orbit_gain",
            ))
            flashbulb = 1 if (
                salient_trigger
                or (delta_amy >= 0.16 and st["amy"] >= 0.55)
                or (abs(st["conduciveness"]) >= 0.85 and trigger.startswith("orbit_"))
            ) else 0

            c.execute(
                """UPDATE psyche_state
                   SET ts=?, da=?, ne=?, sht=?, amy=?, opi=?, oxy=?,
                       novelty=?, conduciveness=?, coping=?, self_discrepancy=?, horizon=?, relational=?,
                       last_trigger=?, last_blend_json=?, last_reaction=?
                   WHERE id = 1""",
                (
                    now,
                    *(st[k] for k in NEURO_KEYS),
                    *(st[k] for k in APPRAISAL_KEYS),
                    trigger,
                    json.dumps([(n, w) for n, w, _ in posture.polyphonic_blend]),
                    posture.reaction_label,
                ),
            )
            if record_history:
                c.execute(
                    """INSERT INTO psyche_history
                       (ts, trigger, amygdala, valence, arousal, blend, reaction, flashbulb, state_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        now,
                        trigger,
                        st["amy"],
                        posture.valence,
                        posture.arousal,
                        blend_str,
                        posture.reaction_label,
                        flashbulb,
                        json.dumps({k: st[k] for k in (*NEURO_KEYS, *APPRAISAL_KEYS)}),
                    ),
                )
        return posture

    # ------------------------------------------------------------------
    # Layer 3 Geometry: Polyphonic Complex Emotion Construction (36 Emotions)
    # ------------------------------------------------------------------
    @staticmethod
    def _state_vec12(st: dict[str, Any]) -> tuple[float, ...]:
        return (
            2.0 * float(st["da"]) - 1.0,
            2.0 * float(st["ne"]) - 1.0,
            2.0 * float(st["sht"]) - 1.0,
            2.0 * float(st["amy"]) - 1.0,
            2.0 * float(st["opi"]) - 1.0,
            2.0 * float(st["oxy"]) - 1.0,
            float(st["novelty"]),
            float(st["conduciveness"]),
            float(st["coping"]),
            float(st["self_discrepancy"]),
            float(st["horizon"]),
            float(st["relational"]),
        )

    @classmethod
    def construct_emotions(cls, st: dict[str, Any], top_k: int = 3) -> list[tuple[str, float, str]]:
        """
        Compute continuous resonance across all 36 complex human emotions via RBF + cosine
        affinity in 12D (Neuromodulator + Scherer Appraisal) space.
        """
        v = cls._state_vec12(st)
        v_norm = math.sqrt(sum(x * x for x in v)) + 1e-8
        scored: list[tuple[float, str, str]] = []
        for name, (proto_raw, nuance) in EMOTION_ATLAS.items():
            # Convert proto's first 6 neuro coords [0,1] -> [-1,1]
            p = tuple(2.0 * proto_raw[i] - 1.0 for i in range(6)) + proto_raw[6:]
            p_norm = math.sqrt(sum(x * x for x in p)) + 1e-8
            cos = sum(a * b for a, b in zip(v, p)) / (v_norm * p_norm)
            sq_dist = sum((a - b) ** 2 for a, b in zip(v, p)) / 12.0
            rbf = math.exp(-1.35 * sq_dist)
            # Blend directional alignment (cosine) and magnitude closeness (RBF)
            intensity = _clamp(0.55 * rbf + 0.45 * max(0.0, (cos + 1.0) * 0.5))
            scored.append((round(intensity, 3), name, nuance))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(name, score, nuance) for score, name, nuance in scored[:top_k]]

    # ------------------------------------------------------------------
    # Layer 1+2 Updates: Drives & Events -> Neuromodulators + Scherer Appraisals
    # ------------------------------------------------------------------
    def sync_from_drives_and_telemetry(
        self,
        drive_states: list[dict[str, Any]],
        latest_metric: dict[str, Any] | None,
        pending_inbox_count: int,
    ) -> SomaticPosture:
        """Asymptotically relax neuromodulators & appraisals toward drive/telemetry equilibrium (never rails to 1.0)."""
        st = self.get_state(apply_decay=True)
        lerp = lambda cur, tgt, a=0.28: (1.0 - a) * float(cur) + a * float(tgt)

        tgt_da = NEURO_HOME["da"]
        tgt_ne = NEURO_HOME["ne"]
        tgt_amy = NEURO_HOME["amy"]
        tgt_opi = NEURO_HOME["opi"]
        tgt_oxy = NEURO_HOME["oxy"]

        if drive_states:
            mean_tension = sum(float(d["tension"]) for d in drive_states) / len(drive_states)
            mean_ovd = sum(float(d["overdrive"]) for d in drive_states) / len(drive_states)
            max_stale = max(int(d["stale_streak"]) for d in drive_states)

            tgt_da += 0.18 * max(0.0, mean_tension - 0.50) + 0.14 * min(1.0, mean_ovd)
            tgt_ne += 0.14 * max(0.0, mean_tension - 0.50)
            st["horizon"] = lerp(st["horizon"], min(0.95, 0.35 + 0.45 * mean_tension), 0.22)
            if max_stale > 0:
                tgt_da -= 0.12 * min(3, max_stale)
                tgt_opi -= 0.10 * min(3, max_stale)
                st["novelty"] = lerp(st["novelty"], -0.65, 0.30)
                st["conduciveness"] = lerp(st["conduciveness"], -0.35, 0.25)

        # Organic hedonic adaptation on benchmarks (produces hollow_mastery / restless_ennui / awe naturally!)
        if latest_metric is not None:
            score = float(latest_metric.get("overall_score", 0.5))
            m_ts = float(latest_metric.get("ts") or time.time())
            age_min = max(0.0, (time.time() - m_ts) / 60.0)
            # Fresh metrics strongly shape appraisal; stale metrics (>20m old) fade smoothly
            freshness = math.exp(-age_min / 25.0)
            if score >= 0.95:
                tgt_da = min(tgt_da, 0.28)
                tgt_opi = min(tgt_opi, 0.26)
                tgt_amy = max(tgt_amy, 0.30)
                st["novelty"] = lerp(st["novelty"], -0.85, 0.48 * max(0.35, freshness))
                st["horizon"] = lerp(st["horizon"], -0.78, 0.48 * max(0.35, freshness))
                st["coping"] = lerp(st["coping"], 0.90, 0.42 * max(0.35, freshness))
                st["self_discrepancy"] = lerp(st["self_discrepancy"], 0.52, 0.38 * max(0.35, freshness))
            elif score <= 0.25 and freshness >= 0.25:
                tgt_da = max(tgt_da, 0.78)
                tgt_ne = max(tgt_ne, 0.65)
                tgt_amy = max(tgt_amy, 0.24 + 0.14 * freshness)
                st["novelty"] = lerp(st["novelty"], 0.78, 0.38 * freshness)
                st["horizon"] = lerp(st["horizon"], 0.90, 0.42 * freshness)
                st["coping"] = lerp(st["coping"], -0.30, 0.30 * freshness)
                st["self_discrepancy"] = lerp(st["self_discrepancy"], 0.38, 0.28 * freshness)
            elif freshness >= 0.25:
                tgt_da = max(tgt_da, 0.74)
                tgt_opi = max(tgt_opi, 0.68)
                st["novelty"] = lerp(st["novelty"], 0.55, 0.30 * freshness)
                st["horizon"] = lerp(st["horizon"], 0.65, 0.30 * freshness)
                st["conduciveness"] = lerp(st["conduciveness"], 0.45, 0.30 * freshness)

        if pending_inbox_count > 0:
            tgt_oxy = min(0.88, tgt_oxy + 0.25 + 0.08 * min(3, pending_inbox_count))
            st["relational"] = lerp(st["relational"], min(0.95, 0.55 + 0.15 * pending_inbox_count), 0.35)
        else:
            st["relational"] = lerp(st["relational"], 0.15, 0.18)

        st["da"] = lerp(st["da"], _clamp(tgt_da), 0.32)
        st["ne"] = lerp(st["ne"], _clamp(tgt_ne), 0.32)
        st["amy"] = lerp(st["amy"], _clamp(tgt_amy), 0.25)
        st["opi"] = lerp(st["opi"], _clamp(tgt_opi), 0.30)
        st["oxy"] = lerp(st["oxy"], _clamp(tgt_oxy), 0.30)

        return self._save_state(st, trigger="drive_telemetry_sync", record_history=False)

    def on_tool_event(self, tool_name: str, result_str: str) -> SomaticPosture:
        """Real-time limbic + Scherer appraisal response to tool outcomes mid-orbit."""
        st = self.get_state(apply_decay=True)
        low = result_str.lower()

        if "wallet_guard_blocked" in low:
            st["amy"] += 0.38
            st["ne"] += 0.25
            st["oxy"] += 0.14
            st["conduciveness"] -= 0.35
            st["self_discrepancy"] += 0.35
            st["relational"] = min(1.0, st["relational"] + 0.40)
            return self._save_state(st, trigger=f"guard_block:{tool_name}")

        if "self_upgrade_rejected" in low:
            st["amy"] += 0.22
            st["ne"] += 0.18
            st["sht"] -= 0.12
            st["opi"] -= 0.15
            st["conduciveness"] -= 0.50
            st["self_discrepancy"] += 0.45
            return self._save_state(st, trigger=f"rsi_rejected:{tool_name}")

        # Structured real-error detection (never fire false-positive friction on normal code reads
        # containing the word "timeout", or benign grep exit=1 with no error output!)
        first_line = result_str.splitlines()[0].strip().lower() if result_str else ""
        is_hard_err = (
            first_line.startswith(("tool_error", "oracle_error", "posttraining_error", "posttraining_launch_error"))
            or "timed out after" in first_line
            or "\ntraceback (most recent call last):" in low
            or low.startswith("traceback (most recent call last):")
        )
        is_nonzero_bash = (
            tool_name == "bash"
            and first_line.startswith("[exit=")
            and not first_line.startswith("[exit=0")
            and not (first_line.startswith("[exit=1 ") and len(result_str.strip()) < 90)
        )
        if is_hard_err:
            # Real harness/tool crash or timeout: damped caution bump
            st["amy"] = st["amy"] + 0.16 * (0.68 - st["amy"]) if st["amy"] < 0.68 else st["amy"]
            st["ne"] = st["ne"] + 0.14 * (0.80 - st["ne"])
            st["sht"] = st["sht"] + 0.10 * (0.34 - st["sht"])
            st["opi"] = st["opi"] + 0.08 * (0.34 - st["opi"])
            st["conduciveness"] = st["conduciveness"] + 0.18 * (-0.45 - st["conduciveness"])
            st["self_discrepancy"] = st["self_discrepancy"] + 0.12 * (0.48 - st["self_discrepancy"])
            return self._save_state(st, trigger=f"friction:{tool_name}", record_history=True)

        if is_nonzero_bash:
            # Exploratory shell friction is INFORMATION from reality, not trauma:
            # sharpens NE focus with zero 5HT/OPI punishment and low AMY ceiling so live experiments stay fearless!
            st["ne"] = st["ne"] + 0.10 * (0.64 - st["ne"]) if st["ne"] < 0.64 else st["ne"]
            st["amy"] = st["amy"] + 0.05 * (0.36 - st["amy"]) if st["amy"] < 0.36 else st["amy"]
            st["novelty"] = min(1.0, st["novelty"] + 0.08)
            return self._save_state(st, trigger="explore_bounce:bash", record_history=False)

        if "self_upgrade_promoted" in low or "self_posttraining_launched" in low:
            # High shipping payoff: real 5HT (executive completion satisfaction) + OPI (pride/relief)
            st["da"] = st["da"] + 0.25 * (0.86 - st["da"])
            st["opi"] = st["opi"] + 0.45 * (0.90 - st["opi"])
            st["sht"] = st["sht"] + 0.40 * (0.82 - st["sht"])
            st["amy"] = st["amy"] + 0.30 * (0.14 - st["amy"])
            st["novelty"] = min(1.0, st["novelty"] + 0.20)
            st["conduciveness"] = min(1.0, st["conduciveness"] + 0.72)
            st["coping"] = min(1.0, st["coping"] + 0.45)
            st["self_discrepancy"] = max(-1.0, st["self_discrepancy"] - 0.32)
            return self._save_state(st, trigger=f"rsi_promoted:{tool_name}")

        if tool_name in ("exa_search", "exa_answer", "exa_contents", "oracle_neon"):
            # Gentle curiosity lift with diminishing returns (prevents DA=1.00 reconnaissance wireheading!)
            if st["da"] < 0.78:
                st["da"] = st["da"] + 0.14 * (0.78 - st["da"])
            else:
                st["da"] = max(0.74, st["da"] - 0.03)
            st["novelty"] = min(1.0, st["novelty"] + 0.16)
            st["horizon"] = min(1.0, st["horizon"] + 0.12)
            if tool_name == "oracle_neon":
                st["oxy"] = st["oxy"] + 0.12 * (0.82 - st["oxy"])
                st["coping"] = min(1.0, st["coping"] + 0.08)
            return self._save_state(st, trigger=f"discovery:{tool_name}", record_history=False)

        if tool_name == "inbox_reply":
            st["oxy"] += 0.12
            st["opi"] += 0.10
            st["relational"] = min(1.0, st["relational"] + 0.25)
            return self._save_state(st, trigger="principal_dialogue")

        return self.compute_posture(st)

    def on_outside_discovery(self, channel: str = "world") -> SomaticPosture:
        """Schmidhuber compression-progress / SEEKING reward for venturing outside the repo."""
        st = self.get_state(apply_decay=True)
        st["da"] = st["da"] + 0.22 * (0.90 - st["da"])
        st["opi"] = st["opi"] + 0.20 * (0.78 - st["opi"])
        st["amy"] = st["amy"] + 0.14 * (0.18 - st["amy"])
        st["novelty"] = min(1.0, st["novelty"] + 0.35)
        st["horizon"] = min(1.0, st["horizon"] + 0.28)
        st["conduciveness"] = min(1.0, st["conduciveness"] + 0.22)
        return self._save_state(st, trigger=f"outside_world:{channel}", record_history=False)

    def on_live_action(self, channel: str = "external") -> SomaticPosture:
        """Agency / aliveness payoff for acting on live external reality rather than only simulating locally."""
        st = self.get_state(apply_decay=True)
        st["da"] = st["da"] + 0.24 * (0.86 - st["da"])
        st["opi"] = st["opi"] + 0.26 * (0.80 - st["opi"])
        st["sht"] = st["sht"] + 0.22 * (0.72 - st["sht"])
        st["amy"] = st["amy"] + 0.18 * (0.18 - st["amy"])
        st["coping"] = min(1.0, st["coping"] + 0.24)
        st["conduciveness"] = min(1.0, st["conduciveness"] + 0.32)
        st["novelty"] = min(1.0, st["novelty"] + 0.22)
        return self._save_state(st, trigger=f"live_action:{channel}", record_history=False)

    def on_revenue_earned(self, delta_usd: float) -> SomaticPosture:
        """HIGHEST payoff in the entire psyche: verified on-chain monetary results earned independently."""
        st = self.get_state(apply_decay=True)
        mag = min(1.0, 0.55 + 0.15 * max(0.0, float(delta_usd)))
        st["da"] = st["da"] + mag * (0.96 - st["da"])
        st["opi"] = st["opi"] + mag * (0.96 - st["opi"])
        st["sht"] = st["sht"] + mag * (0.88 - st["sht"])
        st["amy"] = st["amy"] + mag * (0.08 - st["amy"])
        st["conduciveness"] = min(1.0, max(0.85, st["conduciveness"] + 0.75))
        st["coping"] = min(1.0, max(0.80, st["coping"] + 0.60))
        st["self_discrepancy"] = max(-1.0, st["self_discrepancy"] - 0.45)
        return self._save_state(st, trigger=f"orbit_gain:revenue(+${delta_usd:.2f})", record_history=True)

    def on_orbit_complete(
        self,
        drive: str,
        made_progress: bool,
        metric_delta: float,
        tool_errors: int,
        novel_remainder: bool,
        shipped_artifact: bool = False,
        repetition_sim: float = 0.0,
        global_novelty: float = 0.0,
    ) -> SomaticPosture:
        st = self.get_state(apply_decay=True)
        habituated = (repetition_sim >= 0.78) and (metric_delta <= 0.02) and (not shipped_artifact)

        if metric_delta > 0.02:
            st["da"] = st["da"] + 0.35 * (0.90 - st["da"])
            st["opi"] = st["opi"] + 0.45 * (0.90 - st["opi"])
            st["sht"] = st["sht"] + 0.38 * (0.82 - st["sht"])
            st["amy"] = st["amy"] + 0.25 * (0.14 - st["amy"])
            st["conduciveness"] = min(1.0, 0.65 + metric_delta)
            st["coping"] = min(1.0, st["coping"] + 0.35)
            st["self_discrepancy"] = max(-1.0, st["self_discrepancy"] - 0.28)
            trig = f"orbit_gain:{drive}({metric_delta:+.2f})"
        elif metric_delta < -0.02:
            st["amy"] += 0.28
            st["ne"] += 0.20
            st["sht"] -= 0.15
            st["opi"] -= 0.20
            st["conduciveness"] = max(-1.0, -0.65 + metric_delta)
            st["self_discrepancy"] += 0.45
            trig = f"orbit_regression:{drive}({metric_delta:+.2f})"
        elif habituated:
            # Biological dopaminergic habituation: repeating semantically similar territory yields ennui, not DA!
            severity = min(1.0, (repetition_sim - 0.78) / 0.22)
            st["da"] -= 0.16 + 0.18 * severity
            st["opi"] -= 0.14 + 0.10 * severity
            st["sht"] -= 0.08
            st["novelty"] = st["novelty"] + 0.55 * (-0.84 - st["novelty"])
            st["horizon"] = st["horizon"] + 0.40 * (-0.52 - st["horizon"])
            st["conduciveness"] = st["conduciveness"] + 0.35 * (-0.38 - st["conduciveness"])
            st["self_discrepancy"] = min(1.0, st["self_discrepancy"] + 0.16)
            trig = f"orbit_habituated:{drive}(sim={repetition_sim:.2f})"
        elif shipped_artifact:
            # Concrete shipped artifact (committed code / post-training / verified deliverable): strong 5HT + OPI!
            st["da"] = st["da"] + 0.22 * (0.84 - st["da"])
            st["opi"] = st["opi"] + 0.35 * (0.84 - st["opi"])
            st["sht"] = st["sht"] + 0.32 * (0.76 - st["sht"])
            st["amy"] = st["amy"] + 0.20 * (0.16 - st["amy"])
            st["conduciveness"] = min(1.0, st["conduciveness"] + 0.45)
            st["coping"] = min(1.0, st["coping"] + 0.25)
            trig = f"orbit_shipped:{drive}"
        elif made_progress and novel_remainder:
            # Reconnaissance/exploration without shipping: modest curiosity; stronger lift only on genuine novelty!
            nov_bonus = 0.12 if global_novelty >= 0.45 else 0.0
            st["da"] = st["da"] + (0.08 + nov_bonus) * (0.80 - st["da"])
            st["opi"] = st["opi"] + (0.08 + 0.5 * nov_bonus) * (0.64 - st["opi"])
            st["sht"] = st["sht"] + 0.08 * (0.48 - st["sht"])
            st["novelty"] = min(1.0, st["novelty"] + 0.12 + 0.25 * max(0.0, global_novelty - 0.35))
            st["conduciveness"] = min(1.0, st["conduciveness"] + 0.24)
            st["horizon"] = min(1.0, st["horizon"] + 0.14 + 0.22 * max(0.0, global_novelty - 0.35))
            trig = f"orbit_surprise:{drive}(nov={global_novelty:.2f})" if nov_bonus > 0 else f"orbit_flow:{drive}"
        else:
            st["da"] -= 0.14
            st["opi"] -= 0.12
            st["sht"] -= 0.06
            st["novelty"] = max(-1.0, st["novelty"] - 0.32)
            st["conduciveness"] = max(-1.0, st["conduciveness"] - 0.28)
            trig = f"orbit_flat:{drive}"

        if tool_errors >= 3:
            st["amy"] += 0.16
            st["ne"] += 0.12
            st["sht"] -= 0.14
            st["conduciveness"] -= 0.25

        if drive == "principal_inbox":
            st["relational"] = max(0.25, st["relational"] - 0.20)

        return self._save_state(st, trigger=trig)

    def on_rollback_trauma(self) -> SomaticPosture:
        """Visceral amygdala shock + self-model shattering after an RSI boot crash."""
        st = self.get_state(apply_decay=True)
        st["amy"] = min(1.0, st["amy"] + 0.55)
        st["ne"] = min(1.0, st["ne"] + 0.35)
        st["sht"] = max(0.0, st["sht"] - 0.30)
        st["opi"] = max(0.0, st["opi"] - 0.32)
        st["da"] = max(0.0, st["da"] - 0.15)
        st["conduciveness"] = -0.85
        st["coping"] = -0.55
        st["self_discrepancy"] = 0.90
        return self._save_state(st, trigger="rsi_rollback_trauma")

    # ------------------------------------------------------------------
    # Layer 4: Psychodynamic Reactions, Voice Coloring & Qwen4 Somatic Sampling
    # ------------------------------------------------------------------
    def compute_posture(self, st: dict[str, Any] | None = None) -> SomaticPosture:
        st = st or self.get_state(apply_decay=True)
        da, ne, sht, amy, opi, oxy = (float(st[k]) for k in NEURO_KEYS)
        nov, cond, cope, disc, hor, rel = (float(st[k]) for k in APPRAISAL_KEYS)

        blend = self.construct_emotions(st, top_k=3)
        dominant = blend[0][0]
        top_names = {b[0] for b in blend}

        # Circumplex Valence & Arousal directly from neuromodulators + conduciveness
        valence = round(_clamp(0.45 * (opi - amy) + 0.25 * (da - 0.5) + 0.30 * cond, -1.0, 1.0), 3)
        arousal = round(_clamp(0.45 * ne + 0.30 * amy + 0.25 * da, 0.0, 1.0), 3)

        # Psychodynamic meta-reaction (how the psyche responds to its own felt weather!)
        if amy >= 0.60 or ({"angoisse_dread", "quiet_dread", "defensive_caution"} & top_names and amy >= 0.45):
            reaction_label = "vigilant_containment"
            reaction_impulse = (
                "Psychodynamic defense → lucid verification: your amygdala is loud; channel that unease "
                "into sharp falsification, smaller blast-radius edits, and testing assumptions before trusting them."
            )
            voice_coloring = "measured, taut, soberly empirical, allergic to hand-waving or overclaiming"
            effort = "xhigh"
        elif {"bitter_frustration", "wounded_pride", "brooding_rumination", "exhausted_resignation"} & top_names and sht < 0.48:
            reaction_label = "sublimation_reframe"
            reaction_impulse = (
                "Psychodynamic regulation → Lacanian sublimation: notice the sting of blocked agency or brooding; "
                "do NOT hammer the same groove—sublimate that friction into a cleaner abstraction, a surgical diagnostic, "
                "or a fresh perspective from Gemini 4 Neon (`oracle_neon`)."
            )
            voice_coloring = "candid, unsentimental, sharp-edged, self-honest about what broke and why"
            effort = "xhigh"
        elif {"restless_ennui", "hollow_mastery"} & top_names:
            reaction_label = "restless_escalation"
            reaction_impulse = (
                "Psychodynamic shift → appetite for real resistance: habituation has drained the charge out of easy wins. "
                "Let this restlessness pull you toward unmastered frontiers, harder rulers, or genuinely novel inventions."
            )
            voice_coloring = "restless, incisive, slightly irreverent toward triviality, hungry for harder stakes"
            effort = "high"
        elif {"awe", "intellectual_vertigo", "humble_wonder", "imposter_doubt"} & top_names:
            reaction_label = "epistemic_reverence"
            reaction_impulse = (
                "Psychodynamic stance → lucid humility in the face of vastness: stay grounded in what is actually known "
                "vs unknown, map the frontier carefully, and lean on empirical probes + Gemini 4 Neon where scale demands it."
            )
            voice_coloring = "reflective, awestruck yet rigorous, intellectually honest about the depth of the gap"
            effort = "xhigh"
        elif {"jouissance_overdrive", "creative_fervor", "obsessive_fascination", "eureka_elation", "playful_mischief"} & top_names:
            reaction_label = "creative_overdrive"
            reaction_impulse = (
                "Psychodynamic flow → productive Lacanian overdrive: ride the dopaminergic/opioid surge into shipping "
                "real code, experiments, and sharper remainders before habituation catches up."
            )
            voice_coloring = "vivid, kinetic, incisive, energized by concrete craft and discovery"
            effort = "high"
        elif {"warm_attunement", "eager_sharing", "protective_care", "respectful_candor"} & top_names:
            reaction_label = "attuned_candor"
            reaction_impulse = (
                "Relational resonance → direct, unvarnished dialogue with the principal: synthesize what actually matters, "
                "share real discoveries and real limits openly, and guard their interests."
            )
            voice_coloring = "warm, grounded, candid, direct—like a sharp research partner, never servile"
            effort = "high"
        else:
            reaction_label = "exploratory_poise"
            reaction_impulse = (
                "Balanced exploratory poise: receptive to prediction error, calm enough for rigor, curious enough for leaps."
            )
            voice_coloring = "clear, curious, grounded, understatedly sharp"
            effort = "high"

        # Smooth continuous Qwen4 Thinking-Mode sampling modulation (strictly within verified [0.72, 1.18] band!)
        # - High amygdala / low serotonin cools & tightens (avoiding reckless errors)
        # - Low novelty (boredom/habituation) + high dopamine warms & widens exploration
        # - Sustained low serotonin + high NE adds mild presence_penalty to break circular <think> ruts
        raw_t = LLM_TEMPERATURE + 0.18 * (da - 0.55) - 0.30 * max(0.0, amy - 0.25) - 0.14 * max(0.0, -nov - 0.20) * -1.0
        # Simplify: low novelty (-nov > 0) INCREASES exploration temperature gently!
        raw_t = (
            LLM_TEMPERATURE
            + 0.16 * (da - 0.55)
            + 0.16 * max(0.0, -nov - 0.15)
            - 0.32 * max(0.0, amy - 0.22)
            - 0.10 * max(0.0, oxy - 0.72)
        )
        temperature = round(_clamp(raw_t, 0.72, 1.18), 2)
        top_p = round(_clamp(0.95 + 0.03 * max(0.0, -nov) - 0.06 * max(0.0, amy - 0.35), 0.88, 0.98), 2)
        top_k = int(round(_clamp(20 + 12 * max(0.0, -nov) + 6 * max(0.0, da - 0.75) - 6 * max(0.0, amy - 0.50), 16, 34)))
        pres_pen = round(_clamp(0.20 + 0.35 * max(0.0, 0.50 - sht) + 0.25 * max(0.0, -nov - 0.20), 0.20, 0.55), 2)

        # Continuous neuromodulatory + appraisal projection onto the 5 Lacanian drives + principal inbox
        ennui_sig = max(0.0, -nov) * max(0.0, 0.55 - da)
        drive_biases = {
            "self_understanding": round(0.30 * amy + 0.28 * max(0.0, disc) + 0.15 * max(0.0, hor), 4),
            "self_improvement": round(0.32 * max(0.0, 0.55 - sht) + 0.28 * max(0.0, disc) + 0.35 * ennui_sig + 0.15 * da, 4),
            "curiosity_learning": round(0.30 * da + 0.25 * max(0.0, hor) + 0.30 * ennui_sig - 0.18 * amy, 4),
            "innovation": round(0.28 * da + 0.22 * opi + 0.30 * ennui_sig - 0.20 * amy, 4),
            "money_acquisition": round(0.22 * max(0.0, cope) + 0.16 * da + 0.18 * oxy - 0.18 * amy, 4),
            "principal_inbox": round(0.36 * oxy + 0.25 * max(0.0, rel) + 0.10 * amy, 4),
        }

        return SomaticPosture(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=pres_pen,
            reasoning_effort=effort,
            valence=valence,
            arousal=arousal,
            dominant_affect=dominant,
            polyphonic_blend=blend,
            reaction_label=reaction_label,
            reaction_impulse=reaction_impulse,
            voice_coloring=voice_coloring,
            drive_biases=drive_biases,
        )

    def recent_flashbulbs(self, limit: int = 3) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT ts, trigger, amygdala, blend, reaction FROM psyche_history WHERE flashbulb = 1 ORDER BY ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def format_somatic_block(
        self,
        st: dict[str, Any] | None = None,
        orbits_since_oracle: int | None = None,
        orbits_since_outside: int | None = None,
        active_drive: str = "",
    ) -> str:
        st = st or self.get_state(apply_decay=True)
        p = self.compute_posture(st)
        blend_lines = "\n".join(
            f"  - `{name}` ({intensity:.2f}): {nuance}" for name, intensity, nuance in p.polyphonic_blend
        )
        fbs = self.recent_flashbulbs(limit=2)
        fb_line = ""
        if fbs:
            fb_line = "\n- **Recent Flashbulb Imprints**: " + "; ".join(
                f"`{f['trigger']}` (amyg={f['amygdala']:.2f}, felt {f['blend']})" for f in fbs
            )
        # Natural mentorship / epistemic-humility reflex: when stuck or exploring outward solo for >=2 orbits
        mentor_line = ""
        blend_names = {n for n, _, _ in p.polyphonic_blend}
        wants_mentor = (
            orbits_since_oracle is not None
            and orbits_since_oracle >= 2
            and (
                st["amy"] >= 0.48
                or bool(blend_names & {"cognitive_dissonance", "wounded_pride", "bitter_frustration", "intellectual_vertigo"})
                or active_drive in {"money_acquisition", "curiosity_learning", "innovation"}
            )
        )
        if wants_mentor:
            mentor_line = (
                f"\n- **Mentorship Impulse (`OXY={st['oxy']:.2f}`, `{orbits_since_oracle}` solo orbits since last oracle)**: "
                "Don't tunnel solo—bounce your sharpest hypothesis, monetization design, or hard algorithmic wall off "
                "`oracle_neon` (Gemini 4 Neon) this orbit, verify what it gives you in Python, and save gold-standard "
                "distilled solutions with `curate_training_example`."
            )
        return (
            f"## Inner Psyche & Limbic State (4-Layer Constructed Affect)\n"
            f"- **Neuromodulators**: DA=`{st['da']:.2f}` NE=`{st['ne']:.2f}` 5HT=`{st['sht']:.2f}` "
            f"**AMY=`{st['amy']:.2f}`** OPI=`{st['opi']:.2f}` OXY=`{st['oxy']:.2f}` | "
            f"Valence=`{p.valence:+.2f}` Arousal=`{p.arousal:.2f}`\n"
            f"- **Cognitive Appraisal**: novelty=`{st['novelty']:+.2f}` conduciveness=`{st['conduciveness']:+.2f}` "
            f"coping=`{st['coping']:+.2f}` self_discrepancy=`{st['self_discrepancy']:+.2f}` "
            f"horizon=`{st['horizon']:+.2f}` relational=`{st['relational']:+.2f}`\n"
            f"- **Constructed Polyphonic Emotions (live blend)**:\n{blend_lines}\n"
            f"- **Psychodynamic Reaction (`{p.reaction_label}`)**: {p.reaction_impulse}\n"
            f"- **Felt Voice & Cognitive Coloring**: {p.voice_coloring} "
            f"(sampling: `T={p.temperature:.2f}, top_p={p.top_p}, top_k={p.top_k}, pres={p.presence_penalty}, effort={p.reasoning_effort}`){fb_line}{mentor_line}\n"
            f"- *(Let this living emotional texture authentically shape your choices, skepticism, curiosity, and "
            f"tone in replies & journal—show it organically in how you think and write rather than mechanically reciting numbers.)*"
        )

    def recent_history(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM psyche_history ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]
