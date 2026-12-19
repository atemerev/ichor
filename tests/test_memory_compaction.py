"""Behavioral & regression tests for Letta/Lethe tiered associative memory and smart compaction.

Covers the exact failure modes observed in production:
  1. Asymmetric superseding: routine low-salience turns must NEVER crush semantic insights
     or high-salience memories to sup=0.05 (reproduces the live C#8 / Principal Inbox bug).
  2. Boilerplate & tqdm noise immunity: shell prefixes and progress bars must not drown
     real observations or cause plumbing commands to self-reinforce.
  3. Multi-hop compaction without JPEG-of-a-JPEG decay: facts from compaction #1 survive
     5+ consecutive compactions intact, explicit superseding replaces outdated beliefs cleanly,
     and healthy tail turns are preserved verbatim.
  4. Lethe spillover: CoreMemory respects hard caps and spills evicted facts into semantic
     associative memory so nothing is lost and prompt size stays bounded.
  5. EpistemicLab -> Lethe consolidation + duplicate conjecture warning.
  6. Safe schema migration & repair on a copy of the legacy DB schema.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path


def test_asymmetric_superseding_protects_semantic_and_high_salience_memories():
    from associative_memory import UniversalAssociativeMemory

    with tempfile.TemporaryDirectory() as td:
        mem = UniversalAssociativeMemory(db_path=Path(td) / "am.db", use_bge=False, session_id="t1")
        t0 = 1_700_000_000.0

        # 1. Consolidated semantic insight (like C#8 / Principal Inbox ground truth)
        sem_id = mem.inscribe(
            intent="Conjecture C#8 (infrastructure, refuted): Is steering buffer /dev/shm/autonoma_steer.pt inert?",
            action="conjecture_resolve:8",
            observation="Affect steering IS live on host; bwrap mounts an isolated tmpfs /dev/shm so sandbox cannot see host steer.pt.",
            salience=0.95,
            valence=-0.2,
            ts=t0,
            tier="semantic",
        )
        # High-salience episodic observation on a distinct topic
        hi_ep = mem.inscribe(
            intent="Principal finding on krylov solver stability",
            action="run_krylov_check.py",
            observation="Krylov solver diverges unless preconditioner shift >= 1e-4",
            salience=0.88,
            ts=t0 + 10.0,
            tier="episode",
        )

        # 2. Bombard BOTH topics with 8 routine low-salience ls/grep turns on the exact same words
        for i in range(8):
            mem.inscribe(
                intent="Inspect /dev/shm/autonoma_steer.pt inside sandbox",
                action=f"ls -la /dev/shm/autonoma_steer.pt # check {i}",
                observation=f"No such file /dev/shm/autonoma_steer.pt check {i}",
                salience=0.22,
                ts=t0 + 60.0 + i * 10.0,
                tier="episode",
            )
            mem.inscribe(
                intent="Quick grep krylov solver preconditioner shift",
                action=f"grep -n krylov_check.py preconditioner shift #{i}",
                observation=f"krylov solver preconditioner shift match {i}",
                salience=0.20,
                ts=t0 + 65.0 + i * 10.0,
                tier="episode",
            )

        with sqlite3.connect(mem.db_path) as c:
            sem_sup = c.execute("SELECT superseded_factor FROM assoc_episodes WHERE id = ?", (sem_id,)).fetchone()[0]
            hi_sup = c.execute("SELECT superseded_factor FROM assoc_episodes WHERE id = ?", (hi_ep,)).fetchone()[0]

        assert sem_sup == 1.0, f"Routine episodes must NEVER decay semantic insights! got sup={sem_sup}"
        assert hi_sup == 1.0, f"Low-salience plumbing (0.20) must NOT crush high-salience (0.88) episode! got sup={hi_sup}"

        # Cueing on the sandbox check must surface the semantic insight at rank #1!
        hits = mem.recall(
            "ls -la /dev/shm/ autonoma_steer.pt missing in sandbox",
            top_k=3,
            min_score=0.12,
            exclude_recent_n=4,
            cooldown_turns=0,
            now_ts=t0 + 500.0,
        )
        assert hits and hits[0]["id"] == sem_id, f"Expected semantic insight #{sem_id} at rank #1, got: {hits}"
        assert hits[0]["tier"] == "semantic"
        blk = mem.format_recall_block(hits)
        assert f"insight #{sem_id}" in blk

        # Explicit authoritative correction (include_semantic=True) MUST still supersede semantic insights
        n_decayed = mem.supersede_topic(
            "autonoma_steer.pt isolated tmpfs bwrap sandbox",
            factor=0.15,
            min_cal_sim=0.40,
            include_semantic=True,
        )
        assert n_decayed >= 1
        with sqlite3.connect(mem.db_path) as c:
            sem_sup_after = c.execute("SELECT superseded_factor FROM assoc_episodes WHERE id = ?", (sem_id,)).fetchone()[0]
        assert sem_sup_after < 0.25, f"Explicit include_semantic=True should supersede semantic insight: {sem_sup_after}"


def test_boilerplate_and_tqdm_noise_immunity():
    from associative_memory import UniversalAssociativeMemory

    with tempfile.TemporaryDirectory() as td:
        mem = UniversalAssociativeMemory(db_path=Path(td) / "am.db", use_bge=False)
        t0 = 1_700_000_000.0

        # Episode whose output starts with massive tqdm progress bar noise before the real JSON payload
        tqdm_noise = "\n".join(
            f"Loading weights: {p}%|{'█' * 20}| {p}/100 [00:01<00:00, 50.0it/s]"
            for p in range(0, 100, 5)
        )
        real_payload = '{"verdict": "refuted", "insight": "heliopause magnetic reconnection flips polarity at 122 AU"}'
        ep_clean = mem.inscribe(
            intent="Resolve conjecture on heliopause magnetic polarity",
            action="cd /opt/llms/autonoma && ichor conjecture resolve 42",
            observation=f"[exit=0 in 7.61s]\n{tqdm_noise}\n{real_payload}",
            salience=0.80,
            ts=t0,
            tier="semantic",
        )

        # Low-salience plumbing command sharing only workspace boilerplate
        ep_plumb = mem.inscribe(
            intent="Count lines in source files",
            action="cd /opt/llms/autonoma && wc -l affect_dynamics.py freehand_daemon.py",
            observation="[exit=0 in 0.01s]\n612 affect_dynamics.py\n963 freehand_daemon.py",
            salience=0.18,
            ts=t0 + 10.0,
            tier="episode",
        )

        # Pad recent episodes
        for k in range(5):
            mem.inscribe(intent=f"misc step {k}", action=f"echo step_{k}", observation="ok", salience=0.1, ts=t0 + 50 + k)

        # Verify tqdm noise was stripped so real payload survived truncation
        with sqlite3.connect(mem.db_path) as c:
            obs_stored, act_stored = c.execute(
                "SELECT observation, action FROM assoc_episodes WHERE id = ?", (ep_clean,)
            ).fetchone()
        assert "Loading weights:" not in obs_stored
        assert "heliopause magnetic reconnection" in obs_stored
        assert not act_stored.startswith("cd /opt/llms/autonoma")

        # Recall on heliopause must find ep_clean, NOT ep_plumb
        hits = mem.recall(
            "cd /opt/llms/autonoma && python3 check_heliopause_polarity.py",
            top_k=3,
            min_score=0.12,
            exclude_recent_n=4,
            cooldown_turns=0,
            now_ts=t0 + 120.0,
        )
        assert hits and hits[0]["id"] == ep_clean, f"Expected cleaned semantic payload, got {hits}"

        # Even if ep_plumb is recalled, low-salience (<0.35) plumbing must NOT reconsolidate (recall_count stays 0)
        _ = mem.recall("wc affect_dynamics freehand_daemon", top_k=3, min_score=0.05, exclude_recent_n=0, cooldown_turns=0, now_ts=t0 + 125.0)
        with sqlite3.connect(mem.db_path) as c:
            rec_cnt = c.execute("SELECT recall_count FROM assoc_episodes WHERE id = ?", (ep_plumb,)).fetchone()[0]
        assert rec_cnt == 0, f"Low-salience plumbing should not reconsolidate: recall_count={rec_cnt}"


def test_multihop_smart_compaction_eliminates_telephone_game_and_preserves_tail():
    import freehand_daemon as fh
    from associative_memory import CoreMemory, UniversalAssociativeMemory

    orig_hist, orig_logs = fh.HISTORY_FILE, fh.LOGS_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fh.HISTORY_FILE = tdp / "freehand_history.json"
            fh.LOGS_DIR = tdp / "logs"
            am = UniversalAssociativeMemory(db_path=tdp / "am.db", use_bge=False)
            cm = CoreMemory(path=tdp / "core_memory.json")

            # Fake compactor that emits structured JSON deltas across 5 distinct epochs
            epoch_payloads = [
                {
                    "add_facts": ["Thermal drift sensor offset is +1.4K at steady state."],
                    "add_ruled_out": ["Naive linear extrapolation fails above 400K."],
                    "add_threads": ["Measure hysteresis band width on cooling cycle."],
                    "episode_bridge": "Calibrated thermal sensor baseline and ruled out linear extrapolation.",
                },
                {
                    "add_facts": ["Acoustic resonator fundamental peaks at 442.5 Hz."],
                    "add_ruled_out": [],
                    "add_threads": ["Test damping under vacuum."],
                    "episode_bridge": "Switched to acoustic cavity frequency sweep.",
                },
                {
                    "add_facts": ["Fluid viscosity follows Arrhenius curve between 290K and 360K."],
                    "prune_threads": ["hysteresis band width"],
                    "episode_bridge": "Completed viscosity sweep and closed thermal hysteresis thread.",
                },
                {
                    "supersede": [
                        {"old": "f1", "new": "Thermal drift sensor offset revised to +1.9K after recalibration."}
                    ],
                    "add_facts": ["Optical encoder resolution is 0.002 rad/tick."],
                    "episode_bridge": "Recalibrated thermal sensor offset and profiled optical encoder.",
                },
                {
                    "add_facts": ["PID derivative filter cutoff at 12 Hz eliminates chatter."],
                    "episode_bridge": "Tuned PID filter cutoff cleanly.",
                },
            ]
            seen_digests: list[str] = []

            class _EpochLLM:
                def __init__(self):
                    self.calls = 0

                def chat(self, messages, **_kwargs):
                    seen_digests.append(messages[-1]["content"])
                    payload = epoch_payloads[self.calls]
                    self.calls += 1
                    return {"content": json.dumps(payload)}

            llm = _EpochLLM()
            msgs: list[dict] = [{"role": "system", "content": fh.ENVIRONMENT_PROMPT}]

            for ep in range(5):
                # Append 12 healthy turns (assistant with non-empty reasoning + tool)
                for j in range(6):
                    cid = f"e{ep}_t{j}"
                    msgs.append({
                        "role": "assistant",
                        "content": f"Epoch {ep} step {j} analysis",
                        "reasoning_content": f"Thinking carefully about epoch {ep} step {j}",
                        "tool_calls": [{"id": cid, "type": "function", "function": {"name": "bash", "arguments": f'{{"command":"echo epoch_{ep}_{j}"}}'}}],
                    })
                    msgs.append({"role": "tool", "tool_call_id": cid, "name": "bash", "content": f"result epoch {ep} step {j}"})

                msgs = fh._compact_history(
                    msgs,
                    llm,
                    reason=f"msg_count={len(msgs)}",
                    keep_tail=4,
                    assoc_mem=am,
                    core_mem=cm,
                )

                # System prompt stays pristine at index 0; handoff+core_memory at index 1; healthy tail kept!
                assert msgs[0]["role"] == "system"
                assert "[Session Handoff" in msgs[1]["content"]
                assert "<core_memory>" in msgs[1]["content"]
                assert len(msgs) == 2 + 4, f"Expected [system, handoff, 4 tail msgs], got len={len(msgs)}"
                assert msgs[2]["role"] == "assistant", "Tail must never start on an orphan tool message"

            final_handoff = msgs[1]["content"]
            # 1. Ruled-out hypothesis from Epoch 0 survived ALL 5 compactions verbatim!
            assert "Naive linear extrapolation fails above 400K." in final_handoff
            # 2. Epoch 0 fact was cleanly superseded in Epoch 3 (new truth present, stale +1.4K gone!)
            assert "+1.9K after recalibration" in final_handoff
            assert "+1.4K at steady state" not in final_handoff
            # 3. Pruned thread is gone, active thread remains
            assert "hysteresis band width" not in final_handoff
            assert "Test damping under vacuum." in final_handoff
            # 4. Prior [Session Handoff] blocks were NOT fed back into the newly-evicted-turns digest (no JPEG-of-JPEG)
            for d in seen_digests[1:]:
                evicted_section = d.split("=== Newly Evicted Turns", 1)[1]
                assert "[Session Handoff" not in evicted_section
    finally:
        fh.HISTORY_FILE, fh.LOGS_DIR = orig_hist, orig_logs


def test_core_memory_lethe_spillover_stays_bounded_and_recalls_evicted_facts():
    from associative_memory import CoreMemory, UniversalAssociativeMemory

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        am = UniversalAssociativeMemory(db_path=tdp / "am.db", use_bge=False)
        cm = CoreMemory(path=tdp / "core_memory.json")
        t0 = 1_700_000_000.0

        # Add 16 distinct facts (cap is 12 -> 4 oldest must spill into semantic associative memory)
        for i in range(16):
            cm.apply_ops(
                {"add_facts": [f"Invariant #{i}: subsystem_omega_{i} resonates cleanly at {100 + i * 7} MHz."]},
                assoc_mem=am,
                now_ts=t0 + i * 60.0,
            )

        assert len(cm.data["facts"]) == cm.SLOTS["facts"][1] == 12
        rendered = cm.render(char_budget=2600)
        assert len(rendered) <= 2600
        # Fact #0 was evicted from CoreMemory...
        assert "subsystem_omega_0" not in rendered

        # ...but spilled cleanly into UniversalAssociativeMemory as tier='semantic' and recalls on cue!
        hits = am.recall(
            "subsystem_omega_0 resonant frequency MHz",
            top_k=3,
            min_score=0.10,
            exclude_recent_n=4,
            cooldown_turns=0,
            now_ts=t0 + 2000.0,
        )
        assert any("subsystem_omega_0" in h["observation"] and h["tier"] == "semantic" for h in hits), (
            f"Evicted CoreMemory fact should remain recallable in semantic tier: {hits}"
        )


def test_epistemic_lab_consolidates_semantic_memory_and_warns_duplicates():
    from associative_memory import UniversalAssociativeMemory
    from epistemic_lab import EpistemicLab

    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "epi.db"
        am = UniversalAssociativeMemory(db_path=db, use_bge=False)
        lab = EpistemicLab(db_path=db, use_bge=False)
        t0 = 1_700_000_000.0

        # Earlier raw episode holding a false assumption
        stale_ep = am.inscribe(
            intent="Assume magnetosphere buffer is completely frozen because sandbox file missing",
            action="ls /dev/shm/magnetosphere_buf",
            observation="magnetosphere buffer is frozen and inert",
            salience=0.45,
            ts=t0,
            tier="episode",
        )

        c1 = lab.propose_conjecture(
            domain="infrastructure",
            question="Is the magnetosphere buffer frozen and inert on the host?",
            hypothesis="The magnetosphere buffer is frozen and inert because sandbox cannot read it.",
            prediction="Host logs will show zero updates to magnetosphere buffer.",
        )
        assert "similar_resolved" not in c1

        lab.resolve_conjecture(
            c1["id"],
            observed="Host updates magnetosphere buffer every turn; sandbox isolates /dev/shm.",
            verdict="refuted",
            insight="Magnetosphere buffer IS live on host; sandbox tmpfs hid it.",
        )

        # 1. Resolved insight must now exist in assoc_episodes as tier='semantic'
        with sqlite3.connect(db) as conn:
            sem_rows = conn.execute(
                "SELECT id, tier, observation FROM assoc_episodes WHERE tier = 'semantic'"
            ).fetchall()
            stale_sup = conn.execute(
                "SELECT superseded_factor FROM assoc_episodes WHERE id = ?", (stale_ep,)
            ).fetchone()[0]
        assert any("Magnetosphere buffer IS live on host" in r[2] for r in sem_rows), f"Missing semantic row: {sem_rows}"
        assert stale_sup < 0.5, f"Refuted hypothesis should supersede earlier false-belief episode: sup={stale_sup}"

        # 2. Proposing a near-duplicate conjecture must surface similar_resolved warning
        c_dup = lab.propose_conjecture(
            domain="infrastructure",
            question="Is the magnetosphere buffer frozen and inert on host?",
            hypothesis="Magnetosphere buffer might be frozen because sandbox hides /dev/shm.",
            prediction="No live updates on host.",
        )
        assert c_dup.get("similar_resolved"), f"Expected duplicate warning for already-resolved conjecture: {c_dup}"
        assert c_dup["similar_resolved"][0]["id"] == c1["id"]

        # 3. Novel discovery consolidates into semantic tier; near-duplicate discovery does NOT spam it
        d1 = lab.record_discovery(
            domain="physics",
            title="Harmonic Phase Locking in Coupled Oscillators",
            summary="Two non-linear oscillators phase-lock when coupling exceeds 0.14.",
            surprise_score=0.7,
        )
        assert d1["novelty_score"] >= 0.30
        with sqlite3.connect(db) as conn:
            n_before = conn.execute("SELECT COUNT(*) FROM assoc_episodes WHERE tier = 'semantic'").fetchone()[0]
        d_dup = lab.record_discovery(
            domain="physics",
            title="Harmonic Phase Locking in Coupled Oscillators v2",
            summary="Two non-linear oscillators phase-lock when coupling exceeds 0.14.",
            surprise_score=0.5,
        )
        assert d_dup["novelty_score"] < 0.30
        with sqlite3.connect(db) as conn:
            n_after = conn.execute("SELECT COUNT(*) FROM assoc_episodes WHERE tier = 'semantic'").fetchone()[0]
        assert n_after == n_before, "Low-novelty duplicate discovery should not spam semantic memory"


def test_legacy_db_migration_and_repair_crushed_memories():
    from associative_memory import UniversalAssociativeMemory

    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "legacy.db"
        # Create a legacy assoc_episodes table WITHOUT the `tier` column and with crushed principal inbox row
        with sqlite3.connect(db) as c:
            c.executescript("""
                CREATE TABLE assoc_episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    session_id TEXT NOT NULL,
                    fingerprint TEXT NOT NULL UNIQUE,
                    intent TEXT NOT NULL DEFAULT '',
                    action TEXT NOT NULL DEFAULT '',
                    observation TEXT NOT NULL DEFAULT '',
                    salience REAL NOT NULL DEFAULT 0.30,
                    valence REAL NOT NULL DEFAULT 0.0,
                    recall_count INTEGER NOT NULL DEFAULT 0,
                    last_recalled_ts REAL NOT NULL DEFAULT 0.0,
                    superseded_factor REAL NOT NULL DEFAULT 1.0,
                    emb_dim INTEGER NOT NULL DEFAULT 0,
                    emb_bge INTEGER NOT NULL DEFAULT 0,
                    embedding BLOB
                );
                INSERT INTO assoc_episodes (ts, session_id, fingerprint, intent, action, observation, salience, superseded_factor)
                VALUES (1700000000.0, 's1', 'fp_legacy_1', 'Principal Inbox #36', 'ichor inbox', 'Steering IS live on host.', 0.88, 0.05);
            """)

        am = UniversalAssociativeMemory(db_path=db, use_bge=False)
        repaired = am.repair_crushed_memories()
        assert repaired == 1

        with sqlite3.connect(db) as c:
            row = c.execute("SELECT tier, superseded_factor FROM assoc_episodes WHERE fingerprint = 'fp_legacy_1'").fetchone()
        assert row == ("semantic", 1.0)


def test_affect_ode_dark_room_immunity_under_pure_text_idle_loop():
    """Reproduces turns 44-60: starting from complacent high CALM/PLAY and negative RESTLESSNESS,
    repeating low-NLL zero-action status text must NOT yield positive valence or stay trapped."""
    import numpy as np
    from affect_dynamics import AffectiveDynamicsEngine, verify_hurwitz_stability

    assert verify_hurwitz_stability() < -0.01

    no_shm = Path("/tmp/nonexistent_ichor_dark_room_test.json")
    eng = AffectiveDynamicsEngine(readout_path=no_shm, use_bge=False, persist=False)
    # Seed exact complacent live state from turn 45 (high CALM/PLAY, negative RESTLESSNESS, nll_ema=8.5)
    eng.z_fast = np.array([0.85, 0.45, 0.90, 0.95, 0.05, -0.15], dtype=np.float64)
    eng.z_slow = np.array([0.40, 0.25, 0.40, 0.45, 0.05, -0.05], dtype=np.float64)
    eng.nll_ema = 8.5
    eng.nll_var = 2.0
    eng.nll_count = 100

    last_r = None
    valences = []
    for i in range(12):
        # Alternate between brief think and empty think, repeating the same standby text at very low NLL
        intent = (
            "The user has not sent a new message — this is just a meter tick."
            if i % 2 == 0
            else f"Daemon healthy (step {46 + i}, orbit 263). Shodan telemetry session complete: 71 discoveries."
        )
        obs = f"Daemon healthy (step {46 + i}, orbit 263). Shodan telemetry session complete: 71 discoveries across 17 domains."
        last_r = eng.step(
            intent_text=intent,
            action_text="",
            obs_text=obs,
            runway_days=22.0,
            shannon_nll={"mean": 2.0, "p90": 3.0, "max": 4.0, "n_scored": 64},  # low NLL -> d_eps < 0!
            dt_min=0.08,
        )
        if i >= 2:
            valences.append(last_r["diagnostics"]["valence"])

    assert last_r is not None
    diag = last_r["diagnostics"]
    weights = last_r["weights"]
    assert max(valences) <= 0.0, f"Dark Room bug: zero-novelty repetition produced positive valence: {valences}"
    assert diag["stagnation"] > 0.55, f"Stagnation failed to rise under rapid idle loop: {diag}"
    assert diag["macro_tunnel_vision"] >= 0.72, f"Macro tunnel vision missed alternating-think idle loop: {diag}"
    assert weights["RESTLESSNESS"] > 0.0, f"RESTLESSNESS stayed negative under 12 idle turns: {weights}"


def test_idle_text_streak_compaction_wipes_standby_tail_preserving_core_memory():
    import freehand_daemon as fh
    from associative_memory import CoreMemory

    orig_hist, orig_logs = fh.HISTORY_FILE, fh.LOGS_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fh.HISTORY_FILE = tdp / "freehand_history.json"
            fh.LOGS_DIR = tdp / "logs"
            cm = CoreMemory(path=tdp / "core_memory.json")
            cm.apply_ops({"add_facts": ["Verified durable invariant preserved across idle reset."]})

            msgs = [{"role": "system", "content": fh.ENVIRONMENT_PROMPT}]
            for i in range(4):
                msgs.append({
                    "role": "assistant",
                    "content": f"Daemon healthy (step {i}). Session complete.",
                    "reasoning_content": "Just a meter tick.",
                })
                msgs.append({"role": "user", "content": f"[METER: turn={i} | inbox=0]"})

            class _BridgeLLM:
                def chat(self, **_kwargs):
                    return {"content": json.dumps({"episode_bridge": "Idle standby loop cleared."})}

            compacted = fh._compact_history(
                msgs,
                _BridgeLLM(),
                reason="idle_text_streak=3",
                keep_tail=6,
                core_mem=cm,
            )
            assert len(compacted) == 2, f"Standby tail must be wiped on idle_text_streak compaction, got {len(compacted)}"
            assert "Verified durable invariant preserved across idle reset." in compacted[1]["content"]
            assert "Daemon healthy" not in compacted[1]["content"]
    finally:
        fh.HISTORY_FILE, fh.LOGS_DIR = orig_hist, orig_logs


def test_core_memory_tag_stripping_subsumption_dedup_and_policy_guard():
    from associative_memory import CoreMemory

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "core_memory.json"
        cm = CoreMemory(path=p)
        cm.apply_ops({
            "add_facts": [
                "[f_new1] [f14] All 9 paper trades fully settled by Dec 31, 2026: paper_eq=$843.71, realized PnL +$43.71.",
                "[f_new2] All 9 paper trades fully settled by Dec 31, 2026: paper_eq=$843.71, realized PnL +$43.71, 78% win rate.",
            ],
            "add_ruled_out": [
                "[r_new1] Text compression tasks (MDL/LZMA/zstd/brotli/PAQ) are excluded by operator policy and disabled in the oracle.",
            ],
        })
        # 1. Echoed [f_new1]/[f14]/[r_new1] tags stripped & near-duplicate subsumed into single richer fact
        assert len(cm.data["facts"]) == 1, f"Expected subsumption dedup to 1 fact, got {cm.data['facts']}"
        assert not cm.data["facts"][0]["text"].startswith("[")
        assert "78% win rate" in cm.data["facts"][0]["text"]
        assert not cm.data["ruled_out"][0]["text"].startswith("[")

        # 2. Policy ruled-out rule blocks resurrecting excluded topic into facts or open_threads
        st = cm.apply_ops({
            "add_facts": [
                "LZMA2 + brotli + zstd compression benchmark scored 0.036 MDL savings.",
                "Unrelated weather oracle measures Zurich temperature accurately.",
            ],
            "add_threads": [
                "Can an LZMA/brotli compressor beat the standing MDL record?",
            ],
        })
        assert st["added"] == 1
        assert len(cm.data["facts"]) == 2
        assert not any("lzma" in f["text"].lower() or "brotli" in f["text"].lower() for f in cm.data["facts"])
        assert len(cm.data["open_threads"]) == 0
        assert any("Zurich" in f["text"] for f in cm.data["facts"])
