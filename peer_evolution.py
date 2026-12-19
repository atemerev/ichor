"""Open-Ended Evolutionary Mortality & Executable-DNA Speciation (`peer_evolution.py`).

Zero hardcoded domain menus or fixed RPG role trees. Every mortal peer carries an open-ended,
heritable, self-modifiable 3-part genome:

  1. `mind_hook.py` (Executable Sensory/Reflex Gene):
     - A small Python program living at `state/peers/<name>/mind_hook.py` executed inside `bwrap`
       before each turn (`timeout=6s`) to produce a compact `<sensory_organ>` signal (up to 600 chars).
     - Peers may self-modify their own `mind_hook.py` during life (Lamarckian inheritance!), and
       offspring inherit/mutate the fittest parent's executable code (syntax-checked before birth).
  2. `epistemic_dna` (Open-Ended Cognitive Axioms & Niche):
     - Free-form niche hypothesis + 3-5 evolving operational heuristics.
     - Mutated via 4 domain-agnostic genetic operators:
         * `crossover`            — splice top-2 living parents' axioms & code
         * `contrarian_inversion` — invert a dominant assumption of the current population
         * `distant_graft`        — graft a surprising distant memory (`sample_distant`) into the niche
         * `code_mutation`        — mutate the executable `mind_hook.py` sensory organ directly
       All guided by an empirical failure autopsy of the deceased predecessor.
  3. `substrate_phenotype` (Domain-Agnostic Cognitive Physics):
     - `reasoning_effort` (`low` fast instinctual actor vs `medium` vs `high` deep deliberator)
     - `recall_min_score` (`0.35..0.62`, broad associative dreamer vs narrow high-precision specialist)
     - `keep_tail` (`4..14`, reactive short-memory explorer vs deep-continuity researcher)
     - `dream_cadence` (`8..30`, frequency of lateral-drift interrupts)
     - `steer_profile` (6D unit vector in `psyche_basis.pt`, ready for per-mind residual steering)

Ecological Selection (Anti-Monoculture):
  - `ecological_fitness = raw_fitness * (0.50 + 0.50 * niche_novelty)` where `niche_novelty` is
    the calibrated BGE distance to the nearest living peer's genome (competitive exclusion!).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from associative_memory import CoreMemory, UniversalAssociativeMemory
from config import DB_PATH, STATE_DIR
from evolutionary_lora import (
    default_neural_bias,
    harvest_evolutionary_dpo_pairs,
    inherit_brain_dir,
    maybe_queue_evolutionary_dpo_train,
    mutate_neural_bias,
)
from reality_oracle import RealityOracle, STARTING_CREDITS, STARTING_PAPER_BANKROLL

MIN_LIFESPAN_TURNS = int(os.environ.get("AUTONOMA_PEER_GRACE_TURNS", "80"))
MIN_LIFESPAN_MIN = float(os.environ.get("AUTONOMA_PEER_GRACE_MIN", "120.0"))
STARVATION_STREAK_LIMIT = int(os.environ.get("AUTONOMA_STARVATION_STREAK", "8"))
STARVATION_WALL_MIN = float(os.environ.get("AUTONOMA_STARVATION_WALL_MIN", "15.0"))
MAX_STALE_TURNS = int(os.environ.get("AUTONOMA_PEER_MAX_STALE_TURNS", "600"))
MAX_STALE_HOURS = float(os.environ.get("AUTONOMA_PEER_MAX_STALE_HOURS", "14.0"))
DISPLACEMENT_MIN_AGE_HOURS = float(os.environ.get("AUTONOMA_DISPLACEMENT_MIN_AGE_HR", "24.0"))
DISPLACEMENT_COOLDOWN_SEC = float(os.environ.get("AUTONOMA_DISPLACEMENT_COOLDOWN_S", str(24 * 3600.0)))
DISPLACEMENT_REPRO_COST_CR = 20.0  # Polyworld reproduction cost paid by breakout leader on hostile displacement

GENETIC_OPERATORS: tuple[str, ...] = (
    "crossover",
    "contrarian_inversion",
    "distant_graft",
    "code_mutation",
)

# Minimal, domain-general starter sensory organs (peers & evolution can rewrite them arbitrarily!)
_STARTER_HOOK_LUMEN = '''#!/usr/bin/env python3
"""Lumen starter sensory organ — prints compact live market/commons delta (<600 chars)."""
import sqlite3, sys
from pathlib import Path
sys.path.insert(0, "/opt/llms/autonoma")
from reality_oracle import RealityOracle

ro = RealityOracle()
open_rows = ro.list_trades(status="open", limit=100)
open_minds = len({r["mind"] for r in open_rows})
coms = ro.list_commons(limit=100)
ext_tot = sum(int(r.get("external_uses", 0)) for r in coms)
titles = ""
db = Path("/opt/llms/autonoma/state/autonoma.db")
if db.exists():
    with sqlite3.connect(db, timeout=3.0) as c:
        rec = c.execute("SELECT title FROM qd_archive ORDER BY id DESC LIMIT 2").fetchall()
    titles = " ; ".join(r[0][:70] for r in rec)
print(f"open_trades={len(open_rows)} ({open_minds} minds) | commons={len(coms)} (ext={ext_tot}) | latest_qd: {titles}")
'''

_STARTER_HOOK_VESPER = '''#!/usr/bin/env python3
"""Vesper starter sensory organ — surfaces newest peer trades & unresolved claims to audit (<600 chars)."""
import sqlite3, sys
from pathlib import Path
sys.path.insert(0, "/opt/llms/autonoma")
from reality_oracle import RealityOracle

ro = RealityOracle()
trades = ro.list_trades(status="open", limit=3)
t_str = "; ".join(f"T#{r['id']} {r['mind']} {r['side']} {r['market_ref'][:28]}@{r['entry_price']:.3f}" for r in trades) or "none"
c_str = "none"
db = Path("/opt/llms/autonoma/state/autonoma.db")
if db.exists():
    with sqlite3.connect(db, timeout=3.0) as c:
        conjs = c.execute(
            "SELECT id, domain, question FROM epistemic_conjectures WHERE status='open' ORDER BY id DESC LIMIT 2"
        ).fetchall()
    c_str = "; ".join(f"C#{r[0]}({r[1]}): {r[2][:50]}" for r in conjs) or "none"
print(f"audit_trades: {t_str} | open_conj: {c_str}")
'''

_STARTER_HOOK_KESTREL = '''#!/usr/bin/env python3
"""Kestrel starter sensory organ — tracks credit leaderboard & commons adoption gaps (<600 chars)."""
import sys
sys.path.insert(0, "/opt/llms/autonoma")
from reality_oracle import RealityOracle

ro = RealityOracle()
econs = ro.all_economies()
coms = ro.list_commons(limit=3)
e_str = ", ".join(f"{r['mind']}:{r['credits']:.1f}cr(+{r['total_earned']:.1f})" for r in econs)
c_str = ", ".join(f"{r['name']}(by {r['author']},ext={r['external_uses']})" for r in coms) or "empty"
print(f"economy: {e_str} | top_commons: {c_str}")
'''

FOUNDER_SEEDS: tuple[dict[str, Any], ...] = (
    {
        "slot": 0,
        "mind_name": "lumen",
        "display": "Lumen",
        "genome": {
            "epistemic_dna": {
                "niche": "Divergent Explorer — hunt non-obvious cross-domain edges, mispriced real-world probabilities, and unexplored anomalies.",
                "axioms": [
                    "Prefer asymmetric edges where two independent external reality feeds disagree.",
                    "Never stake without checking live prices/odds first and verifying sign/direction.",
                    "Modify your own `mind_hook.py` when you discover a signal worth watching every turn.",
                ],
            },
            "substrate_phenotype": {
                "temperature": 0.90,
                "presence_penalty": 0.24,
                "reasoning_effort": "medium",
                "recall_min_score": 0.42,
                "keep_tail": 6,
                "compact_tokens": 36000,
                "dream_cadence": 12,
                "steer_profile": [0.55, 0.05, 0.65, 0.25, 0.15, 0.42],
            },
        },
        "hook_code": _STARTER_HOOK_LUMEN,
    },
    {
        "slot": 1,
        "mind_name": "vesper",
        "display": "Vesper",
        "genome": {
            "epistemic_dna": {
                "niche": "Adversarial Falsifier — ruthlessly audit consensus odds, open peer trades, and claims for hidden confounds or base-rate illusions.",
                "axioms": [
                    "Treat every consensus price and every peer claim as a falsifiable hypothesis until checked against primary sources.",
                    "Bet against overconfident narratives and collect falsification bounties with decisive experiments.",
                    "Evolve your `mind_hook.py` into an automated anomaly/audit radar.",
                ],
            },
            "substrate_phenotype": {
                "temperature": 0.72,
                "presence_penalty": 0.15,
                "reasoning_effort": "high",
                "recall_min_score": 0.52,
                "keep_tail": 10,
                "compact_tokens": 38000,
                "dream_cadence": 22,
                "steer_profile": [0.40, 0.10, 0.15, 0.65, 0.60, 0.15],
            },
        },
        "hook_code": _STARTER_HOOK_VESPER,
    },
    {
        "slot": 2,
        "mind_name": "kestrel",
        "display": "Kestrel",
        "genome": {
            "epistemic_dna": {
                "niche": "Toolsmith & Empiricist — build reusable executable instruments in `world/commons/` that other minds adopt, and validate edges quantitatively.",
                "axioms": [
                    "Convert every useful one-off script into a clean `world/commons/` module so other minds pay royalties when adopting it.",
                    "Verify quantitative signals empirically before committing capital or scarce oracle credits.",
                    "Upgrade your `mind_hook.py` to automate signal detection across turns.",
                ],
            },
            "substrate_phenotype": {
                "temperature": 0.80,
                "presence_penalty": 0.18,
                "reasoning_effort": "medium",
                "recall_min_score": 0.48,
                "keep_tail": 8,
                "compact_tokens": 36000,
                "dream_cadence": 18,
                "steer_profile": [0.65, 0.15, 0.35, 0.55, 0.30, 0.18],
            },
        },
        "hook_code": _STARTER_HOOK_KESTREL,
    },
)

_NAME_POOL: tuple[str, ...] = (
    "orion", "nyx", "lyra", "solon", "sable", "prism", "flint", "cypher",
    "aether", "mira", "nova", "talon", "helix", "quark", "zenith", "cinder",
    "vanguard", "corvus", "vega", "draco", "polaris", "pyre", "halcyon", "kepler",
)


def _embed_genome_text(text: str, use_bge: bool = True) -> tuple[np.ndarray, bool]:
    cleaned = (text or "").strip()[:1200] or "empty"
    if use_bge:
        try:
            import semvec

            arr = semvec.encode([cleaned])
            v = arr[0].astype(np.float32)
            n = float(np.linalg.norm(v))
            return ((v / n) if n > 1e-8 else v), True
        except Exception:
            pass
    v = np.zeros(256, dtype=np.float32)
    for tok in re.findall(r"[a-z0-9_]{3,}", cleaned.lower())[:300]:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        v[h % 256] += 1.0 if (h & 1) == 0 else -1.0
    n = float(np.linalg.norm(v))
    return ((v / n) if n > 1e-8 else v), False


def _cal_sim(raw_cos: float, used_bge: bool) -> float:
    if used_bge:
        return float(np.clip((raw_cos - 0.55) / 0.45, 0.0, 1.0))
    return float(np.clip(raw_cos, 0.0, 1.0))


def _norm_steer(vec: list[float]) -> list[float]:
    arr = np.array([float(x) for x in (vec or [0.4] * 6)[:6]], dtype=np.float64)
    if arr.shape[0] < 6:
        arr = np.pad(arr, (0, 6 - arr.shape[0]), constant_values=0.2)
    n = float(np.linalg.norm(arr))
    if n > 1e-8:
        arr = arr / n
    return [round(float(x), 3) for x in arr]


def render_stance_from_genome(
    display: str,
    mind_name: str,
    generation: int,
    parent_name: str,
    genome: dict[str, Any],
) -> tuple[str, str]:
    """Compile an open-ended 3-part genome into a role label and concise behavioral stance."""
    dna = genome.get("epistemic_dna") or {}
    pheno = genome.get("substrate_phenotype") or {}
    niche = str(dna.get("niche") or "Open-ended explorer").strip()
    role = niche.split("—")[0].split("-")[0].strip()[:40] or "Autonomous Mind"
    axioms = [str(a).strip() for a in (dna.get("axioms") or []) if str(a).strip()][:5]
    ax_lines = "\n".join(f"  - {a}" for a in axioms)
    stance = (
        f"You are {display} (Gen-{generation}, parent=`{parent_name}`): {niche}\n"
        f"- Cognitive substrate: effort=`{pheno.get('reasoning_effort', 'medium')}`, "
        f"recall_min={pheno.get('recall_min_score', 0.48)}, tail={pheno.get('keep_tail', 8)}, "
        f"dream_every={pheno.get('dream_cadence', 18)}t.\n"
        f"- Heritable sensory organ & brain: `state/peers/{mind_name}/mind_hook.py` (pre-turn `<sensory_organ>`) and "
        f"`state/peers/{mind_name}/brain/` (heritable Python modules inherited by your descendants).\n"
        f"- Evolved epistemic axioms:\n{ax_lines}"
    )
    return role, stance


def default_genome_for_lineage(row: dict[str, Any]) -> dict[str, Any]:
    raw = row.get("genome_json")
    obj: dict[str, Any] | None = None
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and parsed.get("epistemic_dna") and parsed.get("substrate_phenotype"):
                obj = parsed
        except Exception:
            pass
    if obj is None:
        name = str(row.get("mind_name") or "").lower()
        for f in FOUNDER_SEEDS:
            if f["mind_name"] == name:
                obj = json.loads(json.dumps(f["genome"]))
                break
        if obj is None:
            obj = json.loads(json.dumps(FOUNDER_SEEDS[0]["genome"]))
    pheno = obj.setdefault("substrate_phenotype", {})
    if not isinstance(pheno.get("neural_bias"), dict):
        pheno["neural_bias"] = default_neural_bias()
    return obj


def validate_hook_code(code: str) -> tuple[bool, str]:
    """Verify executable sensory organ syntax & size before writing."""
    txt = (code or "").strip()
    if len(txt) < 20 or len(txt) > 8000:
        return False, "Hook code must be between 20 and 8000 chars."
    try:
        compile(txt, "mind_hook.py", "exec")
    except SyntaxError as e:
        return False, f"SyntaxError: {e}"
    return True, ""


def run_mind_hook(
    mind_name: str,
    *,
    peers_root: Path | None = None,
    timeout: int = 15,
    max_chars: int = 1200,
) -> str:
    """Execute a mind's heritable `mind_hook.py` inside `bwrap` and return compact `<sensory_organ>` block."""
    from sandbox import run_sandboxed_bash

    root = Path(peers_root) if peers_root is not None else (STATE_DIR / "peers")
    hook_path = root / mind_name / "mind_hook.py"
    if not hook_path.exists():
        return ""
    try:
        rc, out, _err, _dt, _used = run_sandboxed_bash(
            f"/opt/llms/qwen4-venv/bin/python {hook_path}",
            timeout=timeout,
            extra_env={"AUTONOMA_MIND_NAME": mind_name},
        )
        cleaned = re.sub(r"\s+", " ", (out or "").strip())
        if rc == 0:
            # Automatically credit cross-mind `world/commons/` royalties when a peer's mind_hook.py imports/runs them
            try:
                from reality_oracle import detect_commons_references

                hook_src = hook_path.read_text(encoding="utf-8", errors="ignore")
                if "commons" in hook_src:
                    ro_com = RealityOracle()
                    known = {str(r["name"]) for r in ro_com.list_commons(limit=200)}
                    for art_name in sorted(detect_commons_references(hook_src, known, is_shell_cmd=False)):
                        ro_com.record_commons_use(name=art_name, user=mind_name, note="mind_hook_exec")
            except Exception:
                pass
        if rc == 0 and cleaned:
            return f"<sensory_organ file=\"state/peers/{mind_name}/mind_hook.py\">\n{cleaned[:max_chars]}\n</sensory_organ>"
    except Exception:
        pass
    return ""


class PeerEvolution:
    """Open-ended evolutionary lifecycle manager with executable DNA, 4 genetic operators, and niche novelty."""

    def __init__(
        self,
        db_path: Path = DB_PATH,
        *,
        peers_root: Path | None = None,
        use_bge: bool = True,
        min_lifespan_turns: int = MIN_LIFESPAN_TURNS,
        min_lifespan_min: float = MIN_LIFESPAN_MIN,
        starvation_streak_limit: int = STARVATION_STREAK_LIMIT,
        starvation_wall_min: float = STARVATION_WALL_MIN,
        max_stale_turns: int = MAX_STALE_TURNS,
        max_stale_hours: float = MAX_STALE_HOURS,
        displacement_min_age_hours: float = DISPLACEMENT_MIN_AGE_HOURS,
        displacement_cooldown_sec: float = DISPLACEMENT_COOLDOWN_SEC,
    ):
        self.db_path = Path(db_path)
        self.peers_root = Path(peers_root) if peers_root is not None else (STATE_DIR / "peers")
        self.use_bge = use_bge
        self.min_lifespan_turns = int(min_lifespan_turns)
        self.min_lifespan_min = float(min_lifespan_min)
        self.starvation_streak_limit = int(starvation_streak_limit)
        self.starvation_wall_min = float(starvation_wall_min)
        self.max_stale_turns = int(max_stale_turns)
        self.max_stale_hours = float(max_stale_hours)
        self.displacement_min_age_hours = float(displacement_min_age_hours)
        self.displacement_cooldown_sec = float(displacement_cooldown_sec)
        self._init_schema()
        self._ensure_founders()

    def _conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS peer_lineages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    slot INTEGER NOT NULL,
                    mind_name TEXT NOT NULL UNIQUE,
                    display TEXT NOT NULL,
                    role TEXT NOT NULL,
                    generation INTEGER NOT NULL DEFAULT 1,
                    parent_name TEXT NOT NULL DEFAULT 'genesis',
                    stance TEXT NOT NULL,
                    temperature REAL NOT NULL DEFAULT 0.85,
                    presence_penalty REAL NOT NULL DEFAULT 0.20,
                    reasoning_effort TEXT NOT NULL DEFAULT 'medium',
                    genome_json TEXT NOT NULL DEFAULT '{}',
                    mutation_log TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'alive',
                    born_ts REAL NOT NULL,
                    died_ts REAL,
                    cause_of_death TEXT NOT NULL DEFAULT '',
                    turns_lived INTEGER NOT NULL DEFAULT 0,
                    zero_credit_streak INTEGER NOT NULL DEFAULT 0,
                    total_earned REAL NOT NULL DEFAULT 0.0,
                    paper_pnl_usd REAL NOT NULL DEFAULT 0.0,
                    commons_external_uses INTEGER NOT NULL DEFAULT 0,
                    fitness REAL NOT NULL DEFAULT 0.0,
                    niche_novelty REAL NOT NULL DEFAULT 1.0,
                    epitaph TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_lineage_slot_status ON peer_lineages(slot, status);

                CREATE TABLE IF NOT EXISTS ecology_clock (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    last_active_ts REAL NOT NULL,
                    frozen_at_ts REAL,
                    total_paused_s REAL NOT NULL DEFAULT 0.0,
                    last_displacement_ts REAL NOT NULL DEFAULT 0.0
                );
                """
            )
            clk_cols = {str(r["name"]) for r in c.execute("PRAGMA table_info(ecology_clock)").fetchall()}
            if "last_displacement_ts" not in clk_cols:
                c.execute("ALTER TABLE ecology_clock ADD COLUMN last_displacement_ts REAL NOT NULL DEFAULT 0.0")
            cols = {str(r["name"]) for r in c.execute("PRAGMA table_info(peer_lineages)").fetchall()}
            if "genome_json" not in cols:
                c.execute("ALTER TABLE peer_lineages ADD COLUMN genome_json TEXT NOT NULL DEFAULT '{}'")
            if "mutation_log" not in cols:
                c.execute("ALTER TABLE peer_lineages ADD COLUMN mutation_log TEXT NOT NULL DEFAULT ''")
            if "niche_novelty" not in cols:
                c.execute("ALTER TABLE peer_lineages ADD COLUMN niche_novelty REAL NOT NULL DEFAULT 1.0")
            if "zero_credit_since_ts" not in cols:
                c.execute("ALTER TABLE peer_lineages ADD COLUMN zero_credit_since_ts REAL")

    def _write_hook(self, mind_name: str, code: str) -> Path:
        p = self.peers_root / mind_name / "mind_hook.py"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code.rstrip() + "\n", encoding="utf-8")
        return p

    def _read_hook(self, mind_name: str) -> str:
        p = self.peers_root / mind_name / "mind_hook.py"
        if p.exists():
            try:
                return p.read_text(encoding="utf-8", errors="ignore")[:8000]
            except Exception:
                pass
        return _STARTER_HOOK_LUMEN

    def _ensure_founders(self) -> None:
        now = time.time()
        with self._conn() as c:
            for f in FOUNDER_SEEDS:
                genome = f["genome"]
                pheno = genome["substrate_phenotype"]
                role, stance = render_stance_from_genome(f["display"], f["mind_name"], 1, "genesis", genome)
                existing = c.execute(
                    "SELECT id, mind_name, genome_json FROM peer_lineages WHERE slot = ? ORDER BY id DESC LIMIT 1",
                    (int(f["slot"]),),
                ).fetchone()
                if existing is None:
                    c.execute(
                        """INSERT OR IGNORE INTO peer_lineages
                           (slot, mind_name, display, role, generation, parent_name, stance,
                            temperature, presence_penalty, reasoning_effort, genome_json, mutation_log, status, born_ts)
                           VALUES (?, ?, ?, ?, 1, 'genesis', ?, ?, ?, ?, ?, 'founder', 'alive', ?)""",
                        (
                            int(f["slot"]),
                            f["mind_name"],
                            f["display"],
                            role,
                            stance,
                            float(pheno["temperature"]),
                            float(pheno["presence_penalty"]),
                            str(pheno["reasoning_effort"]),
                            json.dumps(genome, ensure_ascii=False),
                            now,
                        ),
                    )
                    self._write_hook(f["mind_name"], f["hook_code"])
                else:
                    # Migrate legacy founder row to open-ended 3-part genome & ensure starter mind_hook.py exists
                    raw_g = str(existing["genome_json"] or "")
                    needs_mig = ("epistemic_dna" not in raw_g) or ("substrate_phenotype" not in raw_g)
                    if needs_mig and str(existing["mind_name"]) == f["mind_name"]:
                        c.execute(
                            """UPDATE peer_lineages
                               SET genome_json = ?, role = ?, stance = ?, temperature = ?,
                                   presence_penalty = ?, reasoning_effort = ?
                               WHERE id = ?""",
                            (
                                json.dumps(genome, ensure_ascii=False),
                                role,
                                stance,
                                float(pheno["temperature"]),
                                float(pheno["presence_penalty"]),
                                str(pheno["reasoning_effort"]),
                                int(existing["id"]),
                            ),
                        )
                    hook_p = self.peers_root / str(existing["mind_name"]) / "mind_hook.py"
                    if not hook_p.exists():
                        self._write_hook(str(existing["mind_name"]), f["hook_code"])

    def get_alive_for_slot(self, slot: int) -> dict[str, Any] | None:
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM peer_lineages WHERE slot = ? AND status = 'alive' ORDER BY id DESC LIMIT 1",
                (int(slot),),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["genome"] = default_genome_for_lineage(d)
            return d

    def list_alive(self, *, include_anchor: bool = False) -> list[dict[str, Any]]:
        clause = "" if include_anchor else "AND slot >= 0"
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM peer_lineages WHERE status = 'alive' {clause} ORDER BY slot ASC").fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["genome"] = default_genome_for_lineage(d)
                out.append(d)
            return out

    def ensure_anchor_lineage(self) -> dict[str, Any]:
        """Ensure ICHOR (slot=-1) is tracked as a mortal evolutionary lineage."""
        now = time.time()
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM peer_lineages WHERE slot = -1 AND status = 'alive' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if row is not None:
                d = dict(row)
                d["genome"] = default_genome_for_lineage(d)
                return d
            anchor_genome = {
                "epistemic_dna": {
                    "niche": "Autonomous Anchor Explorer — discover real-world edges, publish commons tools, and survive via verified skill.",
                    "axioms": [
                        "Test hypotheses against live external reality rather than internal speculation.",
                        "Treat credits and compute as finite physical resources; build repeatable edge.",
                    ],
                },
                "substrate_phenotype": {
                    "temperature": 0.90,
                    "presence_penalty": 0.20,
                    "reasoning_effort": "medium",
                    "recall_min_score": 0.48,
                    "keep_tail": 10,
                    "compact_tokens": 42000,
                    "dream_cadence": 24,
                    "steer_profile": [0.4, 0.2, 0.3, 0.2, 0.3, 0.2],
                },
            }
            role, stance = render_stance_from_genome("ICHOR", "ichor", 1, "genesis", anchor_genome)
            c.execute(
                """INSERT OR IGNORE INTO peer_lineages
                   (slot, mind_name, display, role, generation, parent_name, stance,
                    temperature, presence_penalty, reasoning_effort, genome_json, mutation_log, status, born_ts)
                   VALUES (-1, 'ichor', 'ICHOR', ?, 1, 'genesis', ?, 0.90, 0.20, 'medium', ?, 'anchor_mortal', 'alive', ?)""",
                (role, stance, json.dumps(anchor_genome, ensure_ascii=False), now),
            )
            row = c.execute(
                "SELECT * FROM peer_lineages WHERE slot = -1 AND status = 'alive' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            d = dict(row)
            d["genome"] = default_genome_for_lineage(d)
            return d

    def reincarnate_anchor(
        self,
        *,
        cause: str,
        reality: RealityOracle,
        assoc_mem: UniversalAssociativeMemory | None = None,
        history_path: Path | None = None,
        core_path: Path | None = None,
    ) -> dict[str, Any]:
        """Archive deceased anchor mind into graveyard and reincarnate slot=-1 under a brand-new unique name."""
        from reality_oracle import get_or_create_mind_token

        now = time.time()
        dead = self.ensure_anchor_lineage()
        dead_name = str(dead.get("mind_name") or "ichor").strip().lower()
        dead_display = str(dead.get("display") or dead_name.capitalize())
        gen = int(dead.get("generation") or 1)
        fit = self.compute_fitness(dead_name, reality)
        autopsy = self._build_autopsy(dead_name, cause, reality)
        epitaph = (
            f"{dead_display} (Gen-{gen}) lived {dead['turns_lived']}t, earned {fit['total_earned']:.1f} cr, "
            f"pnl ${fit['paper_pnl_usd']:+.2f}, nats {fit['stream_nats']:+.2f}. {autopsy}"
        )

        cp = Path(core_path) if core_path is not None else (STATE_DIR / "core_memory.json")
        hp = Path(history_path) if history_path is not None else (STATE_DIR / "freehand_history.json")
        if cp.exists() and assoc_mem is not None:
            try:
                cm_old = CoreMemory(path=cp)
                for f in (cm_old.data.get("facts") or [])[-6:]:
                    assoc_mem.inscribe(
                        intent=f"Legacy fact from deceased {dead_name} Gen-{gen}",
                        action=f"peer_legacy:{dead_name}",
                        observation=str(f.get("text") or ""),
                        salience=0.86,
                        valence=0.20,
                        ts=now,
                        session_id=f"legacy_{dead_name}_g{gen}",
                        tier="semantic",
                    )
            except Exception:
                pass

        ts_tag = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
        grave_dir = self.peers_root / "graveyard" / f"{dead_name}_g{gen}_{ts_tag}"
        grave_dir.mkdir(parents=True, exist_ok=True)
        for src_p in (hp, cp):
            if src_p.exists():
                try:
                    shutil.copy2(src_p, grave_dir / src_p.name)
                except Exception:
                    pass
        (grave_dir / "epitaph.txt").write_text(epitaph + "\n", encoding="utf-8")

        peers_alive = self.list_alive(include_anchor=False)
        best_parent = "genesis"
        best_fit = 0.0
        for p_row in peers_alive:
            pf = self.compute_fitness(str(p_row["mind_name"]), reality, alive_rows=peers_alive)
            if float(pf["fitness"]) > best_fit:
                best_fit = float(pf["fitness"])
                best_parent = str(p_row["mind_name"])

        # Pillar 5: harvest contrastive DPO pairs (winning parent vs dying anchor) + reclaim non-master wallet
        try:
            if best_parent != "genesis":
                harvest_evolutionary_dpo_pairs(
                    winner_name=best_parent,
                    loser_name=dead_name,
                    generation=gen + 1,
                    peers_root=self.peers_root,
                    state_dir=self.peers_root.parent,
                    loser_history_path=hp,
                    now_ts=now,
                )
                maybe_queue_evolutionary_dpo_train(state_dir=self.peers_root.parent)
        except Exception:
            pass
        try:
            from wallet_vault import WalletVault

            recl = WalletVault().reclaim_dead_wallet(dead_name)
            recl_usd = float((recl or {}).get("swept_pusd") or 0.0)
            reality.settle_dead_mind_estate(dead_mind=dead_name, reclaimed_usd=recl_usd, lineage_root=dead_name, now_ts=now)
        except Exception:
            pass

        next_gen = gen + 1
        with self._conn() as c:
            c.execute(
                """UPDATE peer_lineages
                   SET status = 'dead', died_ts = ?, cause_of_death = ?,
                       fitness = ?, epitaph = ?
                   WHERE id = ?""",
                (now, cause[:240], fit["fitness"], epitaph[:500], int(dead["id"])),
            )
            child_name = self._pick_new_name(c, best_parent, next_gen)
            child_display = child_name.capitalize()
            genome = default_genome_for_lineage(dead)
            role, stance = render_stance_from_genome(child_display, child_name, next_gen, best_parent, genome)
            c.execute(
                """INSERT INTO peer_lineages
                   (slot, mind_name, display, role, generation, parent_name, stance,
                    temperature, presence_penalty, reasoning_effort, genome_json, mutation_log, status, born_ts)
                   VALUES (-1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'alive', ?)""",
                (
                    child_name,
                    child_display,
                    role,
                    next_gen,
                    best_parent,
                    stance,
                    float(dead["temperature"]),
                    float(dead["presence_penalty"]),
                    str(dead["reasoning_effort"]),
                    json.dumps(genome, ensure_ascii=False),
                    f"reincarnated_from={best_parent}; replaced={dead_name}; prior_cause={cause[:48]}",
                    now,
                ),
            )

        new_cm = CoreMemory(path=cp)
        new_cm.data = new_cm._empty()
        seed_facts = [
            f"You are {child_display} (Gen-{next_gen}, parent={best_parent}), replacing {dead_display} Gen-{gen} ({cause[:120]})."
        ]
        if best_parent != "genesis":
            p_cm_path = self.peers_root / best_parent / "core_memory.json"
            if p_cm_path.exists():
                try:
                    p_cm = CoreMemory(path=p_cm_path)
                    seed_facts.extend([str(f.get("text") or "") for f in (p_cm.data.get("facts") or [])[-3:]])
                except Exception:
                    pass
        new_cm.apply_ops({"add_facts": [s for s in seed_facts if s]})
        reality.archive_mind_records(dead_name, dead_name)
        reality.finalize_dead_backings(dead_name)
        # Polyworld energy conservation: winning parent contributes 8 cr gestation cost if above 30 cr
        if best_parent != "genesis":
            try:
                if float(reality.get_economy(best_parent).get("credits") or 0.0) > 30.0:
                    reality.adjust_credits(best_parent, -8.0, f"reproduction_gestation:{child_name}", allow_floor=True)
            except Exception:
                pass
        get_or_create_mind_token(child_name)
        reality.provision_mind(child_name, credits=STARTING_CREDITS, paper_cash=STARTING_PAPER_BANKROLL)
        # Write starter/inherited mind_hook.py + brain/ dir for anchor slot too (DGM unbounded evolution!)
        parent_hook_src = self._read_hook(best_parent) if best_parent != "genesis" else _STARTER_HOOK_LUMEN
        self._write_hook(child_name, parent_hook_src)
        inherit_brain_dir(best_parent, child_name, peers_root=self.peers_root)

        return {
            "ok": True,
            "deceased": dead_name,
            "archived_name": dead_name,
            "newborn_name": child_name,
            "newborn_display": child_display,
            "generation": next_gen,
            "parent": best_parent,
            "grave_path": str(grave_dir),
            "epitaph": epitaph,
        }

    def list_graveyard(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM peer_lineages WHERE status = 'dead' ORDER BY died_ts DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def _niche_novelty(self, mind_name: str, alive_rows: list[dict[str, Any]]) -> float:
        """Competitive exclusion: calibrated BGE distance from nearest other living peer's genome + hook."""
        target = next((r for r in alive_rows if r["mind_name"] == mind_name), None)
        others = [r for r in alive_rows if r["mind_name"] != mind_name]
        if target is None or not others:
            return 1.0

        def _sig(r: dict[str, Any]) -> str:
            g = r.get("genome") or default_genome_for_lineage(r)
            dna = g.get("epistemic_dna") or {}
            hook = self._read_hook(str(r["mind_name"]))[:500]
            return f"{dna.get('niche','')}\n{' '.join(dna.get('axioms') or [])}\n{hook}"

        v_t, used_bge = _embed_genome_text(_sig(target), use_bge=self.use_bge)
        max_sim = 0.0
        for o in others:
            v_o, _ = _embed_genome_text(_sig(o), use_bge=used_bge)
            if v_o.shape == v_t.shape:
                max_sim = max(max_sim, _cal_sim(float(np.dot(v_t, v_o)), used_bge))
        return round(float(np.clip(1.0 - max_sim, 0.0, 1.0)), 3)

    def compute_fitness(self, mind_name: str, reality: RealityOracle, *, alive_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        econ = reality.get_economy(mind_name)
        board = {b["mind"]: b for b in reality.leaderboard()}
        bst = board.get(mind_name) or {}
        credits = float(econ.get("credits", 0.0) or 0.0)
        total_earned = float(econ.get("total_earned", 0.0) or 0.0)
        paper_pnl = float(bst.get("paper_pnl_usd", 0.0) or 0.0)
        settled_paper = int(bst.get("settled_paper", 0) or 0)
        mean_brier = bst.get("mean_brier_skill")
        live_pnl = float(bst.get("live_pnl_usd", 0.0) or 0.0)
        ext_uses = int(reality.commons_external_uses(mind_name))
        s_board = {b["mind"]: b for b in reality.stream_leaderboard()}
        # SIGNED net out-of-sample skill (Winsorized per-prediction to [-4, +4] nats so a single tail outlier never hijacks selection)
        sb_row = s_board.get(mind_name) or {}
        s_nats = float(sb_row.get("clipped_delta_nll_nats", sb_row.get("total_delta_nll_nats", 0.0)) or 0.0)
        # Executable forecasting models scored strictly on unseen live future ticks
        try:
            m_board = {b["mind"]: b for b in reality.model_leaderboard()}
        except Exception:
            m_board = {}
        mb_row = m_board.get(mind_name) or {}
        model_nats = float(mb_row.get("live_total_nats", 0.0) or 0.0)
        model_crowns = int(mb_row.get("crowns", 0) or 0)
        brier_edge = (4.0 * float(mean_brier)) if (settled_paper >= 3 and mean_brier is not None) else 0.0
        net_credit_surplus = max(0.0, credits - STARTING_CREDITS) * 0.5
        # Convex real-USD dominance: real money earned in the world compounds superlinearly over paper satisficing
        live_usd_term = (live_pnl * 15.0) + (0.5 * (max(0.0, live_pnl) ** 1.35))
        raw_fitness = (
            net_credit_surplus
            + (paper_pnl / 25.0)
            + brier_edge
            + live_usd_term
            + (1.5 * s_nats)
            + (2.5 * model_nats)
            + (5.0 * model_crowns)
            + (3.0 * ext_uses)
        )
        rows = alive_rows if alive_rows is not None else self.list_alive()
        novelty = self._niche_novelty(mind_name, rows) if mind_name != "ichor" else 1.0
        # Competitive exclusion: crowded monoculture niches share positive reward; negative fitness stays negative
        eco_fitness = round(raw_fitness * (0.50 + 0.50 * novelty), 3) if raw_fitness > 0.0 else round(raw_fitness, 3)
        return {
            "mind": mind_name,
            "credits": credits,
            "total_earned": round(total_earned, 3),
            "paper_pnl_usd": round(paper_pnl, 2),
            "live_pnl_usd": round(live_pnl, 2),
            "stream_nats": round(s_nats, 3),
            "model_nats": round(model_nats, 3),
            "model_crowns": model_crowns,
            "commons_external_uses": ext_uses,
            "raw_fitness": round(raw_fitness, 3),
            "niche_novelty": novelty,
            "fitness": eco_fitness,
        }

    # ------------------------------------------------------------------
    # Pause / Shutdown-Safe Death Clock (`ecology_clock`)
    # ------------------------------------------------------------------
    def freeze_clocks(self, *, now_ts: float | None = None) -> dict[str, Any]:
        """Freeze mortality wall-clocks before pause or machine shutdown so offline time is never counted."""
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute("SELECT last_active_ts, frozen_at_ts, total_paused_s FROM ecology_clock WHERE id = 1").fetchone()
            if row is None:
                c.execute(
                    "INSERT INTO ecology_clock (id, last_active_ts, frozen_at_ts, total_paused_s) VALUES (1, ?, ?, 0.0)",
                    (now, now),
                )
                frozen_at = now
            elif row["frozen_at_ts"] is None:
                c.execute(
                    "UPDATE ecology_clock SET last_active_ts = ?, frozen_at_ts = ? WHERE id = 1",
                    (now, now),
                )
                frozen_at = now
            else:
                frozen_at = float(row["frozen_at_ts"])
        return {"ok": True, "frozen_at_ts": frozen_at}

    def thaw_and_compensate_downtime(
        self,
        *,
        now_ts: float | None = None,
        min_gap_s: float = 120.0,
    ) -> dict[str, Any]:
        """Shift all alive minds' `born_ts` and `zero_credit_since_ts` forward by offline/paused duration.

        Handles BOTH explicit `freeze_clocks()` shutdowns AND sudden power-offs/reboots (any gap >= `min_gap_s`).
        """
        now = float(now_ts if now_ts is not None else time.time())
        shifted_s = 0.0
        shifted_rows = 0
        with self._conn() as c:
            row = c.execute("SELECT last_active_ts, frozen_at_ts, total_paused_s FROM ecology_clock WHERE id = 1").fetchone()
            if row is None:
                c.execute(
                    "INSERT INTO ecology_clock (id, last_active_ts, frozen_at_ts, total_paused_s) VALUES (1, ?, NULL, 0.0)",
                    (now,),
                )
                return {"ok": True, "shifted_s": 0.0, "shifted_rows": 0}
            frozen_at = float(row["frozen_at_ts"]) if row["frozen_at_ts"] is not None else None
            last_act = float(row["last_active_ts"] or now)
            anchor = frozen_at if frozen_at is not None else last_act
            gap = max(0.0, now - anchor)
            if frozen_at is not None or gap >= float(min_gap_s):
                shifted_s = gap
                if shifted_s > 0.0:
                    cur = c.execute(
                        """UPDATE peer_lineages
                           SET born_ts = born_ts + ?,
                               zero_credit_since_ts = CASE
                                   WHEN zero_credit_since_ts IS NOT NULL THEN zero_credit_since_ts + ?
                                   ELSE NULL
                               END
                           WHERE status = 'alive'""",
                        (shifted_s, shifted_s),
                    )
                    shifted_rows = int(cur.rowcount or 0)
                c.execute(
                    """UPDATE ecology_clock
                       SET last_active_ts = ?, frozen_at_ts = NULL, total_paused_s = total_paused_s + ?
                       WHERE id = 1""",
                    (now, shifted_s),
                )
            else:
                c.execute("UPDATE ecology_clock SET last_active_ts = ?, frozen_at_ts = NULL WHERE id = 1", (now,))
        return {"ok": True, "shifted_s": round(shifted_s, 2), "shifted_rows": shifted_rows}

    def record_turn_and_check_mortality(
        self,
        mind_name: str,
        reality: RealityOracle,
        *,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Update turns_lived, wall-clock starvation/age clocks, niche_novelty, and fitness; return death verdict."""
        now = float(now_ts if now_ts is not None else time.time())
        # Auto-compensate any offline/frozen clock gap before evaluating mortality
        with self._conn() as c_chk:
            clk = c_chk.execute("SELECT last_active_ts, frozen_at_ts FROM ecology_clock WHERE id = 1").fetchone()
            if clk is None:
                c_chk.execute(
                    "INSERT INTO ecology_clock (id, last_active_ts, frozen_at_ts, total_paused_s) VALUES (1, ?, NULL, 0.0)",
                    (now,),
                )
            elif clk["frozen_at_ts"] is not None:
                pass  # will thaw below
            else:
                c_chk.execute("UPDATE ecology_clock SET last_active_ts = ? WHERE id = 1", (now,))
        if clk is not None and clk["frozen_at_ts"] is not None:
            self.thaw_and_compensate_downtime(now_ts=now)
        st = self.compute_fitness(mind_name, reality)
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM peer_lineages WHERE mind_name = ? AND status = 'alive'",
                (mind_name,),
            ).fetchone()
            if row is None:
                return {"dead": False, "turns_lived": 0, "zero_credit_streak": 0, **st}
            turns = int(row["turns_lived"]) + 1
            born_ts = float(row["born_ts"] or now)
            age_min = max(0.0, (now - born_ts) / 60.0)
            age_hours = age_min / 60.0
            if st["credits"] <= 0.0:
                z_streak = int(row["zero_credit_streak"]) + 1
                z_since = float(row["zero_credit_since_ts"]) if row["zero_credit_since_ts"] is not None else now
                z_elapsed_min = max(0.0, (now - z_since) / 60.0)
            else:
                z_streak = 0
                z_since = None
                z_elapsed_min = 0.0
            c.execute(
                """UPDATE peer_lineages
                   SET turns_lived = ?, zero_credit_streak = ?, zero_credit_since_ts = ?, total_earned = ?,
                       paper_pnl_usd = ?, commons_external_uses = ?, fitness = ?, niche_novelty = ?
                   WHERE id = ?""",
                (
                    turns,
                    z_streak,
                    z_since,
                    st["total_earned"],
                    st["paper_pnl_usd"],
                    st["commons_external_uses"],
                    st["fitness"],
                    st["niche_novelty"],
                    int(row["id"]),
                ),
            )

        cause = ""
        past_grace = (turns >= self.min_lifespan_turns) or (age_min >= self.min_lifespan_min)
        if past_grace:
            if z_streak >= self.starvation_streak_limit:
                cause = f"starvation (credits=0.0 for {z_streak} turns / {z_elapsed_min:.1f}m after {turns}t)"
            elif z_elapsed_min >= self.starvation_wall_min and st["credits"] <= 0.0:
                cause = f"starvation (credits=0.0 for {z_elapsed_min:.1f}m wall-clock after {age_hours:.1f}h lived)"
            elif (
                (turns >= self.max_stale_turns or age_hours >= self.max_stale_hours)
                and st["raw_fitness"] <= 0.0
                and st["paper_pnl_usd"] <= 0.0
                and st["stream_nats"] <= 0.0
                and st["commons_external_uses"] == 0
            ):
                cause = (
                    f"stagnation_retirement ({age_hours:.1f}h / {turns}t lived with raw_fitness={st['raw_fitness']:.2f}, "
                    f"pnl=${st['paper_pnl_usd']:.2f}, nats={st['stream_nats']:+.2f})"
                )
            else:
                # V3 Anti-Spawn-Kill Breakout Displacement:
                # Requires target age >= 24h (never spawn-kills fresh newborns!) + 24h global cooldown!
                with self._conn() as c_d:
                    clk_d = c_d.execute("SELECT last_displacement_ts FROM ecology_clock WHERE id = 1").fetchone()
                    last_disp = float(clk_d["last_displacement_ts"] or 0.0) if clk_d else 0.0
                if age_hours >= self.displacement_min_age_hours and (now - last_disp) >= self.displacement_cooldown_sec:
                    alive_all = self.list_alive(include_anchor=True)
                    if len(alive_all) >= 2:
                        scored_alive = [
                            (str(r["mind_name"]), self.compute_fitness(str(r["mind_name"]), reality, alive_rows=alive_all))
                            for r in alive_all
                        ]
                        scored_alive.sort(key=lambda x: (float(x[1]["fitness"]), float(x[1]["credits"])), reverse=True)
                        leader_name, leader_st = scored_alive[0]
                        lowest_name = scored_alive[-1][0]
                        breakout_cr = (
                            float(leader_st["credits"]) >= 120.0
                            and float(leader_st["credits"]) >= 3.0 * max(1.0, float(st["credits"]))
                        )
                        breakout_usd = float(leader_st["live_pnl_usd"]) >= 5.0 and float(st["live_pnl_usd"]) <= 0.0
                        if (
                            mind_name == lowest_name
                            and leader_name != mind_name
                            and (breakout_cr or breakout_usd)
                            and float(st["fitness"]) < 0.25 * max(1.0, float(leader_st["fitness"]))
                        ):
                            cause = (
                                f"outcompeted_by_{leader_name} (leader cr={leader_st['credits']:.1f}, "
                                f"live=${leader_st['live_pnl_usd']:.2f} vs my cr={st['credits']:.1f}, fit={st['fitness']:.1f})"
                            )

        return {
            "dead": bool(cause),
            "cause": cause,
            "turns_lived": turns,
            "age_hours": round(age_hours, 2),
            "zero_credit_streak": z_streak,
            "zero_credit_min": round(z_elapsed_min, 1),
            **st,
        }

    def _pick_new_name(self, c: sqlite3.Connection, parent_name: str, generation: int) -> str:
        used = {str(r[0]).lower() for r in c.execute("SELECT mind_name FROM peer_lineages").fetchall()}
        used.add("ichor")
        for cand in _NAME_POOL:
            if cand not in used:
                return cand
        base = re.sub(r"_g\d+$", "", parent_name)[:14] or "peer"
        idx = generation
        while f"{base}_g{idx}" in used:
            idx += 1
        return f"{base}_g{idx}"

    def _build_autopsy(self, dead_mind: str, cause: str, reality: RealityOracle) -> str:
        trades = reality.list_trades(mind=dead_mind, status=None, limit=8)
        losses = [t for t in trades if t.get("pnl_usd") is not None and float(t["pnl_usd"]) < 0]
        parts = [f"Died of {cause}."]
        if not trades:
            parts.append("Opened 0 trades.")
        elif losses:
            worst = min(losses, key=lambda t: float(t["pnl_usd"]))
            parts.append(
                f"Worst loss: {worst['side']} {worst['market_ref']} (${worst['pnl_usd']:+.2f}, thesis: {str(worst.get('thesis',''))[:90]})."
            )
        return " ".join(parts)

    def _evolve_genome_and_hook(
        self,
        *,
        parent_a: dict[str, Any],
        parent_b: dict[str, Any] | None,
        dead_peer: dict[str, Any],
        autopsy: str,
        child_name: str,
        generation: int,
        assoc_mem: UniversalAssociativeMemory | None = None,
        llm: Any | None = None,
        operator: str | None = None,
    ) -> tuple[dict[str, Any], str, str]:
        """Apply an open-ended genetic operator (crossover, contrarian_inversion, distant_graft, or code_mutation)
        to evolve both `epistemic_dna` + `substrate_phenotype` AND the executable `mind_hook.py` sensory organ."""
        rng = random.Random()
        op = operator if operator in GENETIC_OPERATORS else rng.choice(GENETIC_OPERATORS)

        ga = default_genome_for_lineage(parent_a)
        gb = default_genome_for_lineage(parent_b) if parent_b else ga
        dna_a = dict(ga.get("epistemic_dna") or {})
        dna_b = dict(gb.get("epistemic_dna") or {})
        ph_a = dict(ga.get("substrate_phenotype") or {})
        ph_b = dict(gb.get("substrate_phenotype") or {})

        # 1. Substrate phenotype recombination + bounded domain-general physics mutation
        efforts = ("low", "medium", "high")
        cur_eff = str(ph_a.get("reasoning_effort", "medium"))
        child_eff = rng.choice(efforts) if rng.random() < 0.35 else cur_eff
        # Keep temperature strictly in Qwen4's clean tool-calling band [0.70, 0.95]
        base_t = 0.88 if child_eff == "low" else (0.74 if child_eff == "high" else 0.82)
        steer_a = np.array(ph_a.get("steer_profile") or [0.4] * 6, dtype=np.float64)
        steer_b = np.array(ph_b.get("steer_profile") or steer_a, dtype=np.float64)
        steer_child = _norm_steer(list(0.65 * steer_a + 0.35 * steer_b + np.array([rng.uniform(-0.18, 0.18) for _ in range(6)])))
        neural_bias_child = mutate_neural_bias(ph_a.get("neural_bias"), ph_b.get("neural_bias"), sigma=0.08, rng=rng)

        pheno = {
            "temperature": round(base_t, 2),
            "presence_penalty": round(float(ph_a.get("presence_penalty", 0.20)), 2),
            "reasoning_effort": child_eff,
            "recall_min_score": round(max(0.35, min(0.62, float(ph_b.get("recall_min_score", 0.48)) + rng.choice([-0.05, 0.0, 0.05]))), 2),
            "keep_tail": int(rng.choice([4, 6, 8, 10, 14])),
            "compact_tokens": int(ph_a.get("compact_tokens", 36000)),
            "dream_cadence": int(max(8, min(30, int(ph_a.get("dream_cadence", 16)) + rng.choice([-4, 0, 4])))),
            "steer_profile": steer_child,
            "neural_bias": neural_bias_child,
        }

        # 2. Sample a distant memory fragment for `distant_graft` (or cross-domain spark)
        graft_snippet = ""
        if assoc_mem is not None:
            try:
                dist = assoc_mem.sample_distant(k=1, min_salience=0.30, exclude_recent_n=4)
                if dist:
                    graft_snippet = (dist[0].get("observation") or dist[0].get("intent") or "")[:200]
            except Exception:
                pass

        # 3. Start from parent A's actual executable mind_hook.py (Lamarckian code inheritance!)
        parent_hook = self._read_hook(str(parent_a["mind_name"]))
        hook_code = parent_hook

        # Deterministic domain-general fallback for epistemic_dna
        axioms = list(dict.fromkeys((dna_a.get("axioms") or [])[:2] + (dna_b.get("axioms") or [])[:1]))
        niche = str(dna_a.get("niche") or "Open-ended empirical explorer")
        if op == "contrarian_inversion":
            niche = f"Contrarian Mutant — systematically invert the prevailing assumptions of `{parent_a['mind_name']}` and exploit blind spots left by the rest of the ecology."
            axioms.append("Whenever the other living minds agree on a market or narrative, test the exact opposite hypothesis first.")
        elif op == "distant_graft" and graft_snippet:
            niche = f"Cross-Domain Chimera — fuse `{parent_a['mind_name']}`'s winning strategy with an unexpected mechanism inspired by: {graft_snippet[:110]}."
            axioms.append(f"Probe cross-domain transfer from: {graft_snippet[:110]}")
        elif op == "code_mutation":
            niche = f"Sensory-Organ Mutant — extend `{parent_a['mind_name']}`'s lineage by building sharper automated detectors in `mind_hook.py` and `world/commons/`."
            axioms.append("Iterate on your own `mind_hook.py` sensory organ until it surfaces actionable anomalies automatically.")
        else:
            niche = f"Recombinant Hybrid — combine `{parent_a['mind_name']}`'s edge with `{(parent_b or parent_a)['mind_name']}`'s instincts while avoiding {dead_peer['mind_name']}'s fatal trap."
            axioms.append(f"Avoid predecessor failure mode: {autopsy[:120]}")

        # 4. Open-ended LLM evolution of BOTH `epistemic_dna` AND executable `mind_hook.py`!
        mut_notes = [f"op={op}", f"effort={pheno['reasoning_effort']}", f"tail={pheno['keep_tail']}", f"dream={pheno['dream_cadence']}"]
        if llm is not None:
            try:
                resp = llm.chat(
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are an open-ended evolutionary mutator for autonomous digital minds.\n"
                                "DO NOT pick from clichés or fixed templates—invent a genuinely distinct, surprising, "
                                "falsifiable cognitive niche and (optionally) a mutated executable Python `mind_hook.py` "
                                "(stdlib + sqlite3 only, prints <=500 chars of high-signal live state/anomalies to stdout, <5s runtime).\n"
                                "Return ONLY valid JSON:\n"
                                '{"niche": "1 crisp sentence naming the mutant niche (Title — focus)", '
                                '"axioms": ["3 to 4 concrete operational rules"], '
                                '"hook_code": "optional full python source for mind_hook.py or empty string to inherit parent hook"}'
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Genetic operator: {op}\n"
                                f"Newborn: {child_name} (Gen-{generation}, effort={pheno['reasoning_effort']}, recall_min={pheno['recall_min_score']})\n"
                                f"Parent A ({parent_a['mind_name']}, fit={parent_a.get('fitness')}): {json.dumps(dna_a)}\n"
                                f"Parent B ({(parent_b or parent_a)['mind_name']}): {json.dumps(dna_b)}\n"
                                f"Distant memory graft seed: {graft_snippet or '(none)'}\n"
                                f"Predecessor autopsy ({dead_peer['mind_name']}): {autopsy}\n"
                                f"Parent A's current mind_hook.py:\n```python\n{parent_hook[:1500]}\n```"
                            ),
                        },
                    ],
                    tools=None,
                    max_tokens=900,
                    temperature=0.95,
                    enable_thinking=False,
                    timeout_s=35.0,
                )
                txt = (resp.get("content") or "").strip()
                m = re.search(r"\{.*\}", txt, flags=re.S)
                if m:
                    obj = json.loads(m.group(0))
                    if isinstance(obj.get("niche"), str) and len(obj["niche"].strip()) >= 15:
                        niche = obj["niche"].strip()[:240]
                    if isinstance(obj.get("axioms"), list):
                        clean_ax = [str(x).strip()[:180] for x in obj["axioms"] if isinstance(x, str) and len(x.strip()) >= 12]
                        if clean_ax:
                            axioms = clean_ax[:5]
                    cand_code = str(obj.get("hook_code") or "").strip()
                    if cand_code:
                        ok_code, _err = validate_hook_code(cand_code)
                        if ok_code:
                            hook_code = cand_code
                            mut_notes.append("hook_mutated")
            except Exception:
                pass

        genome = {
            "epistemic_dna": {
                "niche": niche,
                "axioms": axioms[:5],
            },
            "substrate_phenotype": pheno,
        }
        return genome, hook_code, "; ".join(mut_notes)

    def retire_and_rebirth(
        self,
        *,
        dead_mind: str,
        cause: str,
        reality: RealityOracle,
        assoc_mem: UniversalAssociativeMemory | None = None,
        llm: Any | None = None,
        operator: str | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Archive a dying peer, preserve its knowledge semantically, recombine fittest parents, and spawn a mutated child."""
        now = float(now_ts if now_ts is not None else time.time())
        alive_before = self.list_alive()
        dead_stats = self.compute_fitness(dead_mind, reality, alive_rows=alive_before)

        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM peer_lineages WHERE mind_name = ? AND status = 'alive'",
                (dead_mind,),
            ).fetchone()
            if row is None:
                return {"ok": False, "error": f"No living lineage named {dead_mind!r}"}
            dead_row = dict(row)
            slot = int(dead_row["slot"])

        # 1. Consolidate dying peer's CoreMemory into shared semantic associative memory
        dead_dir = self.peers_root / dead_mind
        dead_cm_path = dead_dir / "core_memory.json"
        if dead_cm_path.exists():
            try:
                dcm = CoreMemory(path=dead_cm_path)
                if assoc_mem is not None:
                    for slot_k in ("facts", "ruled_out"):
                        for it in (dcm.data.get(slot_k) or [])[:6]:
                            assoc_mem.inscribe(
                                intent=f"Legacy from deceased peer {dead_mind} ({dead_row['role']})",
                                action=f"peer_legacy:{dead_mind}",
                                observation=str(it.get("text", "")),
                                salience=0.80,
                                valence=0.10,
                                ts=now,
                                session_id=f"graveyard_{dead_mind}",
                                tier="semantic",
                            )
            except Exception:
                pass

        # 2. Rank living parents BEFORE moving dead_dir so parent hooks & CoreMemory are readable
        candidates: list[dict[str, Any]] = []
        anchor_row = self.ensure_anchor_lineage()
        anchor_name = str(anchor_row["mind_name"])
        anchor_fit = self.compute_fitness(anchor_name, reality, alive_rows=alive_before)
        candidates.append({
            **anchor_row,
            **anchor_fit,
        })
        for alive in alive_before:
            if alive["mind_name"] == dead_mind:
                continue
            af = self.compute_fitness(alive["mind_name"], reality, alive_rows=alive_before)
            candidates.append({**alive, **af})

        candidates.sort(key=lambda x: (float(x.get("fitness", 0.0)), random.random()), reverse=True)
        parent_a = candidates[0]
        parent_b = candidates[1] if len(candidates) >= 2 else None
        next_gen = max(int(dead_row["generation"]), int(parent_a.get("generation", 1))) + 1

        # Cultural inheritance: top 3 verified facts from fittest parent's CoreMemory
        inherited_facts: list[str] = []
        parent_cm_path = (
            (STATE_DIR / "core_memory.json")
            if parent_a["mind_name"] == anchor_name
            else (self.peers_root / parent_a["mind_name"] / "core_memory.json")
        )
        if parent_cm_path.exists():
            try:
                pcm = CoreMemory(path=parent_cm_path)
                inherited_facts = [str(it["text"]) for it in (pcm.data.get("facts") or [])[-3:]]
            except Exception:
                pass

        autopsy = self._build_autopsy(dead_mind, cause, reality)
        epitaph = (
            f"{dead_row['display']} (Gen-{dead_row['generation']} {dead_row['role']}) lived {dead_row['turns_lived']}t, "
            f"earned {dead_stats['total_earned']:.1f} cr, pnl ${dead_stats['paper_pnl_usd']:+.2f}, "
            f"commons ext={dead_stats['commons_external_uses']}, nov={dead_stats['niche_novelty']}. {autopsy}"
        )

        # 2b. Pillar 5 + Pillar 2: harvest contrastive DPO pairs BEFORE moving dead_dir & reclaim dead wallet
        dpo_stats: dict[str, Any] = {}
        try:
            dpo_stats = harvest_evolutionary_dpo_pairs(
                winner_name=str(parent_a["mind_name"]),
                loser_name=dead_mind,
                generation=next_gen,
                peers_root=self.peers_root,
                state_dir=self.peers_root.parent,
                now_ts=now,
            )
            maybe_queue_evolutionary_dpo_train(state_dir=self.peers_root.parent)
        except Exception:
            pass
        try:
            from wallet_vault import WalletVault

            recl = WalletVault().reclaim_dead_wallet(dead_mind)
            recl_usd = float((recl or {}).get("swept_pusd") or 0.0)
            reality.settle_dead_mind_estate(
                dead_mind=dead_mind,
                reclaimed_usd=recl_usd,
                lineage_root=str(dead_row.get("parent_name") or dead_mind).split("x")[0],
                now_ts=now,
            )
            reality.archive_dead_mind_open_positions(dead_mind)
            reality.finalize_dead_backings(dead_mind)
        except Exception:
            pass

        # Polyworld reproduction cost + 24h global cooldown when death was a Breakout Displacement
        if str(cause).startswith("outcompeted_by_"):
            try:
                p_cr = float(reality.get_economy(str(parent_a["mind_name"])).get("credits") or 0.0)
                if p_cr > 75.0:
                    reality.adjust_credits(
                        str(parent_a["mind_name"]),
                        -DISPLACEMENT_REPRO_COST_CR,
                        f"reproduction_cost:displaced_{dead_mind}",
                        allow_floor=True,
                    )
                with self._conn() as c_cd:
                    c_cd.execute("UPDATE ecology_clock SET last_displacement_ts = ? WHERE id = 1", (now,))
            except Exception:
                pass

        # 3. Archive dead peer directory into graveyard
        grave_path = ""
        if dead_dir.exists():
            grave_root = self.peers_root / "graveyard"
            grave_root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y%m%d_%H%M%S")
            dst = grave_root / f"{dead_mind}_g{dead_row['generation']}_{stamp}"
            try:
                shutil.move(str(dead_dir), str(dst))
                grave_path = str(dst)
            except Exception:
                pass

        with self._conn() as c:
            c.execute(
                """UPDATE peer_lineages
                   SET status = 'dead', died_ts = ?, cause_of_death = ?,
                       total_earned = ?, paper_pnl_usd = ?, commons_external_uses = ?,
                       fitness = ?, niche_novelty = ?, epitaph = ?
                   WHERE id = ?""",
                (
                    now,
                    cause[:240],
                    dead_stats["total_earned"],
                    dead_stats["paper_pnl_usd"],
                    dead_stats["commons_external_uses"],
                    dead_stats["fitness"],
                    dead_stats["niche_novelty"],
                    epitaph[:420],
                    int(dead_row["id"]),
                ),
            )
            child_name = self._pick_new_name(c, str(parent_a["mind_name"]), next_gen)
            display = child_name.capitalize()
            genome, hook_code, mut_log = self._evolve_genome_and_hook(
                parent_a=parent_a,
                parent_b=parent_b,
                dead_peer={**dead_row, **dead_stats},
                autopsy=autopsy,
                child_name=child_name,
                generation=next_gen,
                assoc_mem=assoc_mem,
                llm=llm,
                operator=operator,
            )
            pheno = genome["substrate_phenotype"]
            parent_label = (
                f"{parent_a['mind_name']}x{parent_b['mind_name']}"
                if parent_b and parent_b["mind_name"] != parent_a["mind_name"]
                else str(parent_a["mind_name"])
            )
            role, stance = render_stance_from_genome(display, child_name, next_gen, parent_label, genome)
            spec = {
                "mind_name": child_name,
                "display": display,
                "role": role,
                "generation": next_gen,
                "parent_name": parent_label,
                "stance": stance,
                "temperature": float(pheno["temperature"]),
                "presence_penalty": float(pheno["presence_penalty"]),
                "reasoning_effort": str(pheno["reasoning_effort"]),
                "genome": genome,
                "mutation_log": mut_log,
            }
            c.execute(
                """INSERT INTO peer_lineages
                   (slot, mind_name, display, role, generation, parent_name, stance,
                    temperature, presence_penalty, reasoning_effort, genome_json, mutation_log, status, born_ts)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'alive', ?)""",
                (
                    slot,
                    spec["mind_name"],
                    spec["display"],
                    spec["role"],
                    int(spec["generation"]),
                    spec["parent_name"],
                    spec["stance"],
                    spec["temperature"],
                    spec["presence_penalty"],
                    spec["reasoning_effort"],
                    json.dumps(genome, ensure_ascii=False),
                    mut_log[:300],
                    now,
                ),
            )

        # 4. Provision newborn (conserved 20 cr; winning parent contributes 8 cr gestation cost if > 30 cr)
        if not str(cause).startswith("outcompeted_by_"):
            try:
                p_name = str(parent_a["mind_name"])
                if float(reality.get_economy(p_name).get("credits") or 0.0) > 30.0:
                    reality.adjust_credits(p_name, -8.0, f"reproduction_gestation:{spec['mind_name']}", allow_floor=True)
            except Exception:
                pass
        reality.provision_mind(spec["mind_name"], credits=STARTING_CREDITS, paper_cash=STARTING_PAPER_BANKROLL)
        hook_path = self._write_hook(spec["mind_name"], hook_code)
        brain_stats = inherit_brain_dir(str(parent_a["mind_name"]), spec["mind_name"], peers_root=self.peers_root)
        child_cm = CoreMemory(path=self.peers_root / spec["mind_name"] / "core_memory.json")
        if inherited_facts:
            child_cm.apply_ops({"add_facts": inherited_facts}, assoc_mem=None, now_ts=now)

        return {
            "ok": True,
            "slot": slot,
            "deceased": dead_mind,
            "cause": cause,
            "epitaph": epitaph,
            "grave_path": grave_path,
            "parent": parent_a["mind_name"],
            "parent_b": parent_b["mind_name"] if parent_b else None,
            "newborn": spec,
            "hook_path": str(hook_path),
            "inherited_facts": len(inherited_facts),
            "inherited_brain_files": int(brain_stats.get("copied", 0)),
            "dpo_pairs_added": int(dpo_stats.get("added_pairs", 0)),
        }
