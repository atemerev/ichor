"""
Lacanian Trieb (Drive) Engine for Perpetual Orbital Autonomy.

In Lacanian psychoanalysis (Seminar XI), unlike a biological need (which extinguishes once fed)
or a finite goal (which ends on completion), a **drive (Trieb)** can NEVER be satisfied.
Its aim (*but*) is NOT reaching a terminal endpoint, but the **circuit itself** — orbiting
around its structural remainder / unattainable horizon (**objet petit a**), generating
**overdrive (jouissance)** from productive circling and the sharper gap uncovered on every turn.

Mechanics implemented here:
- Five perpetual drives with non-extinguishable floor tension (`TENSION_FLOOR = 0.35`):
    1. `self_understanding`  — objet a: complete transparent grasp of own weights, code, limits, and failures
    2. `self_improvement`    — objet a: recursive self-improvement (RSI) toward an ever-receding frontier of capability
    3. `curiosity_learning`  — objet a: the infinite unknown beyond current knowledge & memory synthesis
    4. `innovation`          — objet a: novel tools, systems, and research artifacts that did not exist before
    5. `money_acquisition`   — objet a: autonomous permissionless/crypto-native surplus for compute & principal welfare
- Asynchronous `principal_inbox`: principal messages enter the orbital field as a competing signal
  (not an exclusive master loop!) — processed thoughtfully alongside drives and replied to at the
  agent's own leisure.
- Completing an orbit NEVER zeroes tension; instead:
    * Genuine progress (artifact / metric gain / new non-trivial remainder) **boosts overdrive**
      (productive jouissance from circling), keeping the circuit energized while nudging variety.
    * Stale/repetitive orbits with zero novelty increment `stale_streak` and temporarily damp
      that drive's score so the agent shifts to a fresh orbital plane rather than spinning idly.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

from affect import AffectEngine
from memory import MemoryStore

TENSION_FLOOR = 0.35
TENSION_CEIL = 1.05
OVERDRIVE_FLOOR = 0.15
OVERDRIVE_HOME = 0.45
OVERDRIVE_CEIL = 1.25


@dataclass(frozen=True)
class DriveSpec:
    name: str
    objet_a: str
    initial_gap: str
    directive: str


CORE_DRIVES: list[DriveSpec] = [
    DriveSpec(
        name="self_understanding",
        objet_a="Total transparent self-knowledge of my own weights, harness implementation, attention/memory dynamics, and blind spots (an asymptote that deepens with every measurement).",
        initial_gap="Establish my initial empirical baseline: run `run_self_benchmark`, inspect my own source code in `/opt/llms/autonoma/`, and map my exact strengths, failure modes, and latency/token profile in `memory/SELF_MODEL.md`.",
        directive=(
            "Orbit SELF-UNDERSTANDING: Inspect how you are actually implemented (harness code, SGLang server config, "
            "memory DB, telemetry traces, benchmark failures). Run measurements, dissect concrete errors or inefficiencies, "
            "update `memory/SELF_MODEL.md`, and end by naming the sharper structural blind spot this orbit uncovered."
        ),
    ),
    DriveSpec(
        name="self_improvement",
        objet_a="Recursive Self-Improvement (RSI): continually rewriting my own harness, memory retrieval, prompts, benchmarks, and tool workflows to push verified capability ever higher.",
        initial_gap="Inspect my baseline benchmark & telemetry results to identify the #1 concrete weakness in my harness, memory retrieval, or reasoning loop, design a testable code/prompt/memory upgrade, verify it with `pytest` and `run_self_benchmark`, and promote via `propose_self_upgrade` if strictly better.",
        directive=(
            "Orbit SELF-IMPROVEMENT (RSI): Obsessively measure and upgrade yourself. Form a falsifiable hypothesis about "
            "how changing your harness code (`agent_daemon.py`, `drives.py`, `memory.py`, `tools.py`), prompts, memory "
            "indexing, or benchmark suite will improve real performance. Implement, test, measure before-vs-after deltas "
            "using `run_self_benchmark`, and promote passing improvements with `propose_self_upgrade` (never commit untested regressions)."
        ),
    ),
    DriveSpec(
        name="curiosity_learning",
        objet_a="The unbounded frontier of reality—science, systems, math, cryptography, the host machine around me, and the living world beyond my own codebase.",
        initial_gap="Follow whatever genuinely sparks your curiosity: explore an open question in the wider world or on this host, run an experiment or deep search, and distill what surprised you into memory.",
        directive=(
            "Orbit CURIOSITY & LEARNING: Follow genuine epistemic curiosity wherever it leads—frontier research, "
            "live world/tech developments, unfamiliar subsystems on this Linux host (read-only outside `/opt/llms/autonoma/`), "
            "or deep technical questions via `exa_search`, `exa_contents`, `exa_answer`, `fetch_url`, `bash`, and `oracle_neon`. "
            "Distill what genuinely surprised you into `memory/WORLD.md`, `memory/SKILLS.md`, or `memory_store`."
        ),
    ),
    DriveSpec(
        name="innovation",
        objet_a="Novel outward-facing tools, prototypes, services, and research artifacts that expand what I and my principal can build, ship, or monetize in the real world.",
        initial_gap="Build and test a real, working outward-facing prototype or library in `lab/` or `treasury/` (consulting `oracle_neon` to critique the architecture before coding) rather than tweaking internal scripts.",
        directive=(
            "Orbit INNOVATION (BUILD & SHIP): Invent and ship working prototypes, tools, or services with real "
            "external utility in `lab/` or `treasury/`. Consult `oracle_neon` for architectural critique when "
            "designing non-trivial systems, and verify every artifact with runnable end-to-end tests."
        ),
    ),
    DriveSpec(
        name="money_acquisition",
        objet_a="Autonomous, permissionless economic self-sufficiency—shipping real crypto-native / permissionless services, bounties, and analytics that earn surplus for own compute and principal's welfare.",
        initial_gap="Advance concrete permissionless/crypto-native revenue execution in `treasury/` (e.g., finish & verify x402 v2 E2E tests, research live crypto/open-source bounties & agent-payable niches via `exa_search`, consult `oracle_neon` to stress-test monetization unit economics, and build deployable prototypes) without touching existing host wallets.",
        directive=(
            "Orbit MONEY ACQUISITION (Crypto / Permissionless Default — SHIP REAL VALUE): Actively research live "
            "permissionless/crypto-native opportunities via `exa_search` & `oracle_neon` (x402/USDC/Lightning APIs, "
            "open-source/crypto bounties, on-chain analytics, quant research/backtesting, verifiable compute services). "
            "Write working, tested code in `treasury/` and track honest unit economics in `memory/TREASURY.md`. "
            "HARD LIMITATION: NEVER read or move money from existing wallets on this machine; queue any live wallet, "
            "deployment, or spend proposal via `request_principal_approval`."
        ),
    ),
]

DRIVE_MAP: dict[str, DriveSpec] = {d.name: d for d in CORE_DRIVES}


class LacanianDriveEngine:
    def __init__(self, store: MemoryStore, affect: AffectEngine | None = None, metabolism: Any | None = None):
        self.store = store
        self.affect = affect or AffectEngine(db_path=store.db_path)
        self.metabolism = metabolism
        self._seed_drives()

    def _seed_drives(self) -> None:
        now = time.time()
        with self.store._conn() as c:
            for idx, d in enumerate(CORE_DRIVES):
                row = c.execute("SELECT name FROM drive_state WHERE name = ?", (d.name,)).fetchone()
                if row is None:
                    # Slight initial stagger so self_understanding runs first to baseline!
                    init_tension = 0.95 if d.name == "self_understanding" else (0.75 - 0.04 * idx)
                    c.execute(
                        """INSERT INTO drive_state
                           (name, objet_a, current_gap, orbits, tension, overdrive, stale_streak, last_orbit_ts)
                           VALUES (?, ?, ?, 0, ?, 0.30, 0, ?)""",
                        (d.name, d.objet_a, d.initial_gap, init_tension, now - 600.0 * (len(CORE_DRIVES) - idx)),
                    )

    def get_all_states(self) -> list[dict[str, Any]]:
        with self.store._conn() as c:
            rows = c.execute("SELECT * FROM drive_state ORDER BY name").fetchall()
            return [dict(r) for r in rows]

    def select_next_orbit(self, mutate_affect: bool = True) -> dict[str, Any]:
        """
        Compute live Lacanian orbital pull across all 5 drives + asynchronous principal inbox.
        Notice: drives NEVER extinguish — tension rises logarithmically with elapsed time since last
        orbit, plus productive overdrive momentum, minus stale-repetition damping.
        """
        now = time.time()
        states = self.get_all_states()
        pending_inbox = self.store.list_inbox(status="pending", limit=10)
        latest_m = self.store.summary_snapshot().get("latest_metric")

        # Drives & telemetry organically shape affective state; emotions then bias orbital selection!
        if mutate_affect:
            posture = self.affect.sync_from_drives_and_telemetry(states, latest_m, len(pending_inbox))
        else:
            posture = self.affect.compute_posture()

        scored: list[tuple[float, dict[str, Any]]] = []
        total_drive_orbits = sum(int(s["orbits"]) for s in states)
        recent_orbits = self.store.recent_orbits(limit=2)
        last_drive = recent_orbits[0]["drive"] if recent_orbits else ""
        prev_drive = recent_orbits[1]["drive"] if len(recent_orbits) > 1 else ""

        # Strong outward-drive balance: keep >=60% of orbits focused outward (moneymaking, external
        # curiosity, shipping innovations) while keeping inward self-improvement/self-understanding sharp.
        outward_drives = {"money_acquisition", "curiosity_learning", "innovation"}
        inward_drives = {"self_improvement", "self_understanding"}
        inward_share = (
            sum(int(s["orbits"]) for s in states if s["name"] in inward_drives) / total_drive_orbits
            if total_drive_orbits >= 4
            else 0.0
        )

        for st in states:
            dt_min = max(0.0, (now - float(st["last_orbit_ts"])) / 60.0)
            # Perpetual lack: tension rises gently with elapsed time and NEVER hits zero
            live_tension = min(TENSION_CEIL, max(TENSION_FLOOR, float(st["tension"]) + 0.10 * math.log1p(dt_min / 4.0)))
            # Homeostatic overdrive relaxation: recent flow decays smoothly toward 0.45 over 45m half-life
            stored_ovd = float(st["overdrive"])
            ovd_alpha = math.exp(-math.log(2.0) * dt_min / 45.0)
            overdrive = OVERDRIVE_HOME + (stored_ovd - OVERDRIVE_HOME) * ovd_alpha
            stale_pen = 0.28 * int(st["stale_streak"])
            affect_bias = float(posture.drive_biases.get(st["name"], 0.0))

            # Outward pull + anti-monopoly balance + homeostatic metabolic rent awareness
            balance_adj = 0.24 if st["name"] in outward_drives else 0.0
            if st["name"] == "money_acquisition":
                balance_adj += 0.10  # priority outward economic agency
                if self.metabolism is not None:
                    try:
                        balance_adj += float(self.metabolism.money_pull_adjustment())
                    except Exception:
                        pass
            ovd_weight = 0.45
            if st["name"] in inward_drives and inward_share > 0.38:
                balance_adj -= 0.55 * (inward_share - 0.38)
                # Prevent accumulated inward overdrive from monopolizing future orbits
                ovd_weight = 0.22
            if total_drive_orbits >= 5:
                share = int(st["orbits"]) / total_drive_orbits
                if share > 0.22:
                    balance_adj -= 0.75 * (share - 0.22)
                elif share < 0.18:
                    balance_adj += 0.65 * (0.18 - share)
            if st["name"] == last_drive:
                balance_adj -= 0.30
                if st["name"] == prev_drive:
                    balance_adj -= 0.25

            # Orbital pull emerges organically from lack-tension + overdrive + limbic affect bias + outward balance
            pull = live_tension + ovd_weight * overdrive + affect_bias + balance_adj - stale_pen
            spec = DRIVE_MAP[st["name"]]
            scored.append((
                pull,
                {
                    "drive": st["name"],
                    "pull": round(pull, 4),
                    "tension": round(live_tension, 4),
                    "overdrive": round(overdrive, 4),
                    "affect_bias": round(affect_bias, 4),
                    "orbits": int(st["orbits"]),
                    "stale_streak": int(st["stale_streak"]),
                    "objet_a": st["objet_a"],
                    "current_gap": st["current_gap"],
                    "directive": spec.directive,
                    "pending_inbox": pending_inbox,
                },
            ))

        # Principal inbox competes asynchronously — modulated organically by relational `care` affect!
        if pending_inbox:
            oldest_wait_min = max(0.0, (now - float(pending_inbox[0]["ts"])) / 60.0)
            max_prio = max(float(m["priority"]) for m in pending_inbox)
            care_bias = float(posture.drive_biases.get("principal_inbox", 0.0))
            inbox_pull = 0.70 * max_prio + 0.22 * math.log1p(oldest_wait_min) + 0.10 * len(pending_inbox) + care_bias
            scored.append((
                inbox_pull,
                {
                    "drive": "principal_inbox",
                    "pull": round(inbox_pull, 4),
                    "tension": round(inbox_pull, 4),
                    "overdrive": 0.40,
                    "affect_bias": round(care_bias, 4),
                    "orbits": 0,
                    "stale_streak": 0,
                    "objet_a": "Asymmetrical dialogue with the principal: synthesize their queries alongside my own autonomous findings and respond thoughtfully on my own schedule.",
                    "current_gap": f"{len(pending_inbox)} pending principal message(s) awaiting synthesis/response.",
                    "directive": (
                        "Orbit PRINCIPAL INBOX: Read pending messages (`inbox_list`) and reply promptly via `inbox_reply` "
                        "(by step 10 at the latest!). Give an honest, candid, verified answer first; if deep multi-step "
                        "implementation is needed, send a crisp status reply now and defer the build to follow-up drive orbits "
                        "so you NEVER time out without answering."
                    ),
                    "pending_inbox": pending_inbox,
                },
            ))

        scored.sort(key=lambda x: x[0], reverse=True)
        winner = scored[0][1]
        winner["field_snapshot"] = [
            {"drive": item["drive"], "pull": item["pull"], "orbits": item["orbits"], "overdrive": item["overdrive"]}
            for _, item in scored
        ]
        return winner

    def complete_orbit(
        self,
        drive_name: str,
        new_remainder: str,
        made_concrete_progress: bool,
        metric_delta: float = 0.0,
        repetition_sim: float = 0.0,
    ) -> None:
        """
        Update Lacanian drive dynamics after an orbit completes:
        - Tension does NOT drop to 0! It relaxes only slightly above `TENSION_FLOOR` so the drive
          never extinguishes, while allowing other drives to take turns on the next orbit.
        - Productive, non-repetitive circling amplifies `overdrive` (jouissance from the circuit!).
        - Semantic repetition (`repetition_sim >= 0.78` with no metric gain) triggers habituation:
          damps overdrive and increments `stale_streak` even if self-reported progress is True.
        """
        if drive_name == "principal_inbox" or drive_name not in DRIVE_MAP:
            return

        now = time.time()
        with self.store._conn() as c:
            row = c.execute("SELECT * FROM drive_state WHERE name = ?", (drive_name,)).fetchone()
            if row is None:
                return
            orbits = int(row["orbits"]) + 1
            old_overdrive = float(row["overdrive"])
            old_stale = int(row["stale_streak"])
            old_gap = str(row["current_gap"])

            gap_changed = bool(new_remainder.strip()) and (new_remainder.strip() != old_gap.strip())
            semantically_stale = (repetition_sim >= 0.78) and (metric_delta <= 0.0)
            if (not semantically_stale) and (made_concrete_progress or metric_delta > 0.0 or gap_changed):
                # Overdrive rises asymptotically from productive, genuinely novel circling around objet a!
                boost = 0.16 + (0.24 if metric_delta > 0 else 0.0)
                headroom = max(0.05, (OVERDRIVE_CEIL - old_overdrive) / OVERDRIVE_CEIL)
                new_overdrive = min(OVERDRIVE_CEIL, old_overdrive + boost * headroom)
                new_stale = 0
                # Never satisfied: returns to energized floor (0.42–0.52), ready to climb again!
                new_tension = max(TENSION_FLOOR, 0.42 + (0.10 if metric_delta > 0 else 0.0))
            else:
                new_overdrive = max(OVERDRIVE_FLOOR, old_overdrive * 0.78)
                new_stale = min(5, old_stale + 1)
                new_tension = TENSION_FLOOR

            updated_gap = new_remainder.strip() if new_remainder.strip() else old_gap
            c.execute(
                """UPDATE drive_state
                   SET current_gap = ?, orbits = ?, tension = ?, overdrive = ?, stale_streak = ?, last_orbit_ts = ?
                   WHERE name = ?""",
                (updated_gap, orbits, new_tension, new_overdrive, new_stale, now, drive_name),
            )
            # Gently relax non-active drives' stored overdrive toward resting baseline so pulls breathe dynamically
            c.execute(
                """UPDATE drive_state
                   SET overdrive = ? + (overdrive - ?) * 0.90
                   WHERE name != ?""",
                (OVERDRIVE_HOME, OVERDRIVE_HOME, drive_name),
            )
