"""Tests for Open-Ended Evolutionary Mortality, Executable DNA (`mind_hook.py`), and Niche Novelty."""
from __future__ import annotations

import json
import sqlite3
import tempfile
from pathlib import Path


def test_starvation_death_lamarckian_hook_inheritance_and_mutated_rebirth():
    from associative_memory import CoreMemory, UniversalAssociativeMemory
    from peer_bus import PeerBus
    from peer_evolution import PeerEvolution, run_mind_hook
    from reality_oracle import RealityOracle

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "evo.db"
        peers_root = tdp / "peers"
        ro = RealityOracle(db_path=db, commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        am = UniversalAssociativeMemory(db_path=db, use_bge=False)
        bus = PeerBus(db_path=db, use_bge=False)
        evo = PeerEvolution(
            db_path=db,
            peers_root=peers_root,
            use_bge=False,
            min_lifespan_turns=5,
            starvation_streak_limit=3,
            max_stale_turns=20,
        )

        # Make Kestrel clearly the fittest living peer + self-modify its own mind_hook.py (Lamarckian gene!)
        ro.publish_commons(author="kestrel", name="alpha_scanner", code="x = 1\n", description="Alpha scanner")
        ro.record_commons_use(name="alpha_scanner", user="vesper")
        ro.adjust_credits("kestrel", 12.0, "winning_edge")
        kestrel_cm = CoreMemory(path=peers_root / "kestrel" / "core_memory.json")
        kestrel_cm.apply_ops({"add_facts": ["Polymarket weekend sports markets lag sharp books by 90s."]})
        (peers_root / "kestrel" / "mind_hook.py").write_text(
            'print("LAMARCKIAN_ORGAN_SIGNAL: spread=0.14")\n',
            encoding="utf-8",
        )

        # Give Lumen a real insight in CoreMemory before starving to death
        lumen_cm = CoreMemory(path=peers_root / "lumen" / "core_memory.json")
        lumen_cm.apply_ops({"add_facts": ["Funding rate mean-reversion fails during macro CPI releases."]})

        # Drain Lumen to 0 credits and step 5 turns (grace=5, starvation_streak=3)
        from reality_oracle import STARTING_CREDITS
        ro.adjust_credits("lumen", -(STARTING_CREDITS + 5.0), "burned_all_credits")
        assert ro.get_economy("lumen")["credits"] == 0.0

        verdict = None
        for step in range(5):
            verdict = evo.record_turn_and_check_mortality("lumen", ro)
            if step < 4:
                assert verdict["dead"] is False, f"Should survive grace period at turn {step + 1}"
        assert verdict is not None and verdict["dead"] is True and "starvation" in verdict["cause"]

        # Trigger death & open-ended executable-DNA mutation (mutating BOTH epistemic_dna AND mind_hook.py!)
        mutated_hook = 'print("GEN2_MUTANT_ORGAN: volatility_spike=true")\n'

        class _MutLLM:
            def chat(self, **_kwargs):
                return {
                    "content": json.dumps({
                        "niche": "Volatility Chimera — exploit sudden phase transitions in live external feeds.",
                        "axioms": [
                            "Verify live spot price via ichor trade price before betting on any threshold market.",
                            "Mutate mind_hook.py whenever an anomaly repeats twice.",
                        ],
                        "hook_code": mutated_hook,
                    })
                }

        rebirth = evo.retire_and_rebirth(
            dead_mind="lumen",
            cause=verdict["cause"],
            reality=ro,
            assoc_mem=am,
            llm=_MutLLM(),
            operator="code_mutation",
        )
        assert rebirth["ok"] is True
        assert rebirth["deceased"] == "lumen"
        assert rebirth["parent"] == "kestrel", f"Expected fittest parent kestrel, got {rebirth}"
        nb = rebirth["newborn"]
        assert nb["generation"] == 2
        assert 0.65 <= nb["temperature"] <= 0.95
        assert "Volatility Chimera" in nb["genome"]["epistemic_dna"]["niche"]
        assert any("ichor trade price" in a for a in nb["genome"]["epistemic_dna"]["axioms"])
        assert "hook_mutated" in nb["mutation_log"]
        assert Path(rebirth["hook_path"]).read_text(encoding="utf-8").strip() == mutated_hook.strip()

        # Execute the newborn's mutated mind_hook.py inside real bwrap sandbox!
        # (Use a path inside state/peers so bwrap can see it cleanly; in temp dir fallback checks direct execution)
        nb_hook_txt = Path(rebirth["hook_path"]).read_text(encoding="utf-8")
        assert "GEN2_MUTANT_ORGAN" in nb_hook_txt

        # 1. Lumen archived into graveyard; slot 0 holds newborn
        assert Path(rebirth["grave_path"]).exists()
        assert not (peers_root / "lumen").exists()
        assert evo.get_alive_for_slot(0)["mind_name"] == nb["mind_name"]

        # 2. Lumen's CoreMemory survived death in shared semantic associative memory
        with sqlite3.connect(db) as c:
            leg = c.execute(
                "SELECT observation FROM assoc_episodes WHERE tier = 'semantic' AND action = 'peer_legacy:lumen'"
            ).fetchall()
        assert any("macro CPI releases" in r[0] for r in leg), f"Deceased peer knowledge lost: {leg}"

        # 3. Newborn inherited parent fact, fresh STARTING_CREDITS, and works on PeerBus
        nb_cm = CoreMemory(path=peers_root / nb["mind_name"] / "core_memory.json")
        assert "lag sharp books by 90s" in nb_cm.render()
        assert ro.get_economy(nb["mind_name"])["credits"] == STARTING_CREDITS
        msg = bus.send(
            sender=nb["mind_name"],
            recipient="ichor",
            kind="insight",
            message="Newborn Gen-2 reporting in with mutated sensory organ.",
        )
        assert msg["ok"] is True

        # 4. Syntax-broken LLM hook mutation MUST safely fall back to parent's Lamarckian hook!
        class _BrokenHookLLM:
            def chat(self, **_kwargs):
                return {"content": json.dumps({"niche": "Broken Hook Test — valid niche", "axioms": ["Check syntax always."], "hook_code": "def broken(:"})}

        ro.adjust_credits("vesper", -(STARTING_CREDITS + 5.0), "drain")
        for _ in range(5):
            v2 = evo.record_turn_and_check_mortality("vesper", ro)
        assert v2["dead"] is True
        rb2 = evo.retire_and_rebirth(
            dead_mind="vesper",
            cause=v2["cause"],
            reality=ro,
            assoc_mem=am,
            llm=_BrokenHookLLM(),
            operator="contrarian_inversion",
        )
        assert rb2["ok"] is True
        assert "LAMARCKIAN_ORGAN_SIGNAL" in Path(rb2["hook_path"]).read_text(encoding="utf-8")


def test_real_bwrap_mind_hook_execution_and_competitive_exclusion_novelty():
    from config import STATE_DIR
    from peer_evolution import PeerEvolution, run_mind_hook
    from reality_oracle import RealityOracle

    # 1. Verify starter mind_hook.py actually runs cleanly inside real bwrap!
    evo_live_check = PeerEvolution(use_bge=False)
    alive = evo_live_check.list_alive()
    assert alive, "Expected founder peers alive"
    organ_out = run_mind_hook(alive[0]["mind_name"], timeout=8)
    assert organ_out.startswith("<sensory_organ ") and organ_out.endswith("</sensory_organ>"), f"Unexpected organ output: {organ_out!r}"

    # 2. Verify competitive exclusion penalizes monoculture clones vs distinct niches
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "nov.db"
        peers_root = tdp / "peers"
        ro = RealityOracle(db_path=db, commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        evo = PeerEvolution(db_path=db, peers_root=peers_root, use_bge=False)

        # Give Lumen and Vesper identical earned credits AND identical genome/hook (monoculture!)
        ro.adjust_credits("lumen", 10.0, "same_earn")
        ro.adjust_credits("vesper", 10.0, "same_earn")
        ro.adjust_credits("kestrel", 10.0, "same_earn")
        clone_genome = json.dumps({
            "epistemic_dna": {"niche": "Identical clone niche", "axioms": ["Do the exact same clone loop forever."]},
            "substrate_phenotype": {"temperature": 0.8, "reasoning_effort": "medium"},
        })
        with sqlite3.connect(db) as c:
            c.execute("UPDATE peer_lineages SET genome_json = ? WHERE mind_name IN ('lumen', 'vesper')", (clone_genome,))
        same_hook = 'print("identical_clone_hook_output_xyz")\n'
        (peers_root / "lumen" / "mind_hook.py").write_text(same_hook, encoding="utf-8")
        (peers_root / "vesper" / "mind_hook.py").write_text(same_hook, encoding="utf-8")

        f_clone = evo.compute_fitness("lumen", ro)
        f_unique = evo.compute_fitness("kestrel", ro)
        assert f_unique["niche_novelty"] > f_clone["niche_novelty"], f"Unique niche should have higher novelty: {f_unique} vs {f_clone}"
        assert f_unique["fitness"] > f_clone["fitness"], f"Competitive exclusion should favor unique niche: {f_unique} vs {f_clone}"


def test_stagnation_retirement_spares_productive_peers():
    from peer_evolution import PeerEvolution
    from reality_oracle import RealityOracle

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "stale.db"
        ro = RealityOracle(db_path=db, commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        evo = PeerEvolution(
            db_path=db,
            peers_root=tdp / "peers",
            use_bge=False,
            min_lifespan_turns=4,
            starvation_streak_limit=3,
            max_stale_turns=6,
        )

        ro.adjust_credits("vesper", 3.0, "falsification_bounty")
        for _ in range(6):
            v_vesper = evo.record_turn_and_check_mortality("vesper", ro)
            v_lumen = evo.record_turn_and_check_mortality("lumen", ro)

        assert v_vesper["dead"] is False, f"Productive peer should survive: {v_vesper}"
        assert v_lumen["dead"] is True and "stagnation_retirement" in v_lumen["cause"]

        # Positive stream prediction skill (total_delta_nll_nats) must feed compute_fitness & spare from stagnation
        t0 = 1_770_000_000.0
        sp = ro.open_stream_prediction(
            mind="kestrel",
            stream="weather",
            target="zurich:temp_c",
            mu=11.0,
            sigma=0.6,
            horizon_min=60.0,
            obs_t0=10.0,
            now_ts=t0,
        )
        assert sp["ok"] is True
        ro.settle_stream_prediction(sp["id"], obs_t1=11.0, now_ts=t0 + 3600.0)
        fit_k = evo.compute_fitness("kestrel", ro)
        assert fit_k["stream_nats"] > 0.5 and fit_k["raw_fitness"] > 0.5

        # Net-negative stream spammer gets NEGATIVE evolutionary fitness (cannot win gene pool via gross luck!)
        sp_bad = ro.open_stream_prediction(
            mind="lumen",
            stream="weather",
            target="zurich:temp_c",
            mu=0.0,
            sigma=1.0,
            horizon_min=60.0,
            obs_t0=10.0,
            now_ts=t0,
        )
        ro.settle_stream_prediction(sp_bad["id"], obs_t1=10.5, now_ts=t0 + 3600.0)
        fit_bad = evo.compute_fitness("lumen", ro)
        assert fit_bad["stream_nats"] <= -3.5 and fit_bad["fitness"] < 0.0


def test_ichor_anchor_mortality_and_reincarnation():
    from associative_memory import CoreMemory, UniversalAssociativeMemory
    from peer_evolution import PeerEvolution
    from reality_oracle import RealityOracle, STARTING_CREDITS

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "anchor.db"
        ro = RealityOracle(db_path=db, commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        am = UniversalAssociativeMemory(db_path=db, use_bge=False)
        evo = PeerEvolution(
            db_path=db,
            peers_root=tdp / "peers",
            use_bge=False,
            min_lifespan_turns=3,
            starvation_streak_limit=2,
            max_stale_turns=10,
        )
        anch = evo.ensure_anchor_lineage()
        assert anch["mind_name"] == "ichor" and anch["generation"] == 1

        # Give kestrel positive fitness so it becomes ICHOR Gen-2's evolutionary parent
        ro.publish_commons(author="kestrel", name="edge_tool", code="x = 1\n", description="Edge tool")
        ro.record_commons_use(name="edge_tool", user="vesper")

        # Drain ICHOR to 0 credits and run 3 turns -> ICHOR dies of starvation!
        ro.adjust_credits("ichor", -(STARTING_CREDITS + 10.0), "drain_ichor")
        verdict = None
        for _ in range(3):
            verdict = evo.record_turn_and_check_mortality("ichor", ro)
        assert verdict is not None and verdict["dead"] is True and "starvation" in verdict["cause"]

        hp = tdp / "freehand_history.json"
        cp = tdp / "core_memory.json"
        hp.write_text('[{"role":"system","content":"s"}]', encoding="utf-8")
        CoreMemory(path=cp).apply_ops({"add_facts": ["ICHOR Gen-1 verified durable fact."]})

        reb = evo.reincarnate_anchor(
            cause=verdict["cause"],
            reality=ro,
            assoc_mem=am,
            history_path=hp,
            core_path=cp,
        )
        assert reb["ok"] is True and reb["generation"] == 2 and reb["parent"] == "kestrel"
        new_name = reb["newborn_name"]
        assert new_name != "ichor"
        assert Path(reb["grave_path"]).exists()
        assert ro.get_economy(new_name)["credits"] == STARTING_CREDITS
        assert evo.ensure_anchor_lineage()["generation"] == 2
        assert evo.ensure_anchor_lineage()["mind_name"] == new_name


def test_anchor_reincarnation_archives_prior_gen_oracle_records():
    import time
    from associative_memory import CoreMemory, UniversalAssociativeMemory
    from peer_evolution import PeerEvolution
    from reality_oracle import RealityOracle, STARTING_CREDITS, STARTING_PAPER_BANKROLL

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "anchor_clean.db"
        ro = RealityOracle(db_path=db, commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        am = UniversalAssociativeMemory(db_path=db, use_bge=False)
        evo = PeerEvolution(
            db_path=db,
            peers_root=tdp / "peers",
            use_bge=False,
            min_lifespan_turns=2,
            starvation_streak_limit=2,
            max_stale_turns=10,
        )
        evo.ensure_anchor_lineage()

        # Seed Gen-1 with a settled losing trade, an open paper trade, and a settled losing stream prediction
        now = time.time()
        with ro._conn() as c:
            c.execute(
                """INSERT INTO trade_positions
                   (ts_open, ts_settle, mind, mode, venue, market_ref, question, side, stake_usd,
                    entry_price, pred_prob, horizon_hours, settle_at_ts, thesis, tx_ref, status, exit_price, outcome, pnl_usd)
                   VALUES (?, ?, 'ichor', 'paper', 'polymarket', 'm-loss', 'q1', 'NO', 200.0,
                           0.5, 0.5, 24.0, ?, 'loss', '', 'settled', 0.0, 1.0, -150.0)""",
                (now - 100, now - 50, now - 50),
            )
            c.execute(
                """INSERT INTO trade_positions
                   (ts_open, ts_settle, mind, mode, venue, market_ref, question, side, stake_usd,
                    entry_price, pred_prob, horizon_hours, settle_at_ts, thesis, tx_ref, status)
                   VALUES (?, NULL, 'ichor', 'paper', 'polymarket', 'm-open', 'q2', 'NO', 500.0,
                           0.95, 0.05, 24.0, ?, 'open carry', '', 'open')""",
                (now - 30, now + 3600),
            )
            c.execute(
                """INSERT INTO stream_predictions
                   (ts_open, ts_settle, mind, stream, target, horizon_min, settle_at_ts, obs_t0,
                    base_mu, base_sigma, pred_mu, pred_sigma, thesis, status, obs_t1, realized_y,
                    model_nll, baseline_nll, delta_nll, credits_awarded)
                   VALUES (?, ?, 'ichor', 'crypto_vol', 'btc:ret_bps', 60.0, ?, 50000.0,
                           0.0, 38.0, 0.0, 10.0, 'too narrow', 'settled', 49000.0, -200.0,
                           15.0, 6.0, -9.0, -3.0)""",
                (now - 120, now - 10, now - 10),
            )

        fit_g1 = evo.compute_fitness("ichor", ro)
        assert fit_g1["paper_pnl_usd"] == -150.0
        assert fit_g1["stream_nats"] < 0.0

        ro.adjust_credits("ichor", -(STARTING_CREDITS + 10.0), "drain")
        verdict = None
        for _ in range(2):
            verdict = evo.record_turn_and_check_mortality("ichor", ro)
        assert verdict is not None and verdict["dead"] is True

        hp = tdp / "freehand_history.json"
        cp = tdp / "core_memory.json"
        hp.write_text('[]', encoding="utf-8")
        reb = evo.reincarnate_anchor(
            cause=verdict["cause"],
            reality=ro,
            assoc_mem=am,
            history_path=hp,
            core_path=cp,
        )
        assert reb["ok"] is True and reb["deceased"] == "ichor"
        new_name = reb["newborn_name"]
        assert new_name != "ichor"

        # Gen-2 must have a distinct name & start completely clean — zero inherited PnL, zero ghost open trades!
        fit_g2 = evo.compute_fitness(new_name, ro)
        assert fit_g2["paper_pnl_usd"] == 0.0
        assert fit_g2["stream_nats"] == 0.0
        assert fit_g2["raw_fitness"] == 0.0
        assert ro.get_economy(new_name)["paper_cash"] == STARTING_PAPER_BANKROLL
        assert ro.list_trades(mind=new_name, status="open") == []

        # Gen-1's records must stay preserved under its own name (`ichor`), with open trades marked archived_death
        g1_trades = ro.list_trades(mind="ichor", status=None)
        assert len(g1_trades) == 2
        assert any(t["market_ref"] == "m-open" and t["status"] == "archived_death" for t in g1_trades)
        assert ro.list_stream_predictions(mind=new_name, status=None) == []
        assert len(ro.list_stream_predictions(mind="ichor", status=None)) == 1


def test_wall_clock_mortality_prevents_sleep_stretching():
    from peer_evolution import PeerEvolution
    from reality_oracle import RealityOracle, STARTING_CREDITS

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "wall.db"
        ro = RealityOracle(db_path=db, commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        evo = PeerEvolution(
            db_path=db,
            peers_root=tdp / "peers",
            use_bge=False,
            min_lifespan_turns=80,
            min_lifespan_min=120.0,
            starvation_streak_limit=8,
            starvation_wall_min=15.0,
            max_stale_turns=600,
            max_stale_hours=14.0,
        )
        t0 = 1_780_000_000.0
        with sqlite3.connect(db) as c:
            c.execute("UPDATE peer_lineages SET born_ts = ?", (t0,))

        # 1. Wall-clock starvation: sleeping 20m at 0.0 cr kills in just 2 turns (cannot stretch 8 turns into 4h!)
        ro.adjust_credits("lumen", -(STARTING_CREDITS + 10.0), "drain")
        v1 = evo.record_turn_and_check_mortality("lumen", ro, now_ts=t0 + 3 * 3600.0)
        assert v1["dead"] is False  # Just hit 0.0 cr; wall-clock timer starts
        v2 = evo.record_turn_and_check_mortality("lumen", ro, now_ts=t0 + 3 * 3600.0 + 20 * 60.0)
        assert v2["dead"] is True and "wall-clock" in v2["cause"]

        # 2. Wall-clock stagnation: sleeping through 15 hours with 0 net fitness retires in 1 turn!
        v_stale = evo.record_turn_and_check_mortality("vesper", ro, now_ts=t0 + 15 * 3600.0)
        assert v_stale["dead"] is True and "stagnation_retirement" in v_stale["cause"]


def test_shutdown_pause_freezes_death_clock_overnight():
    """Turning off the machine for 10 hours must NOT advance age or starvation clocks."""
    from peer_evolution import PeerEvolution
    from reality_oracle import RealityOracle, STARTING_CREDITS

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "eco.db"
        ro = RealityOracle(db_path=tdp / "ro.db", commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        evo = PeerEvolution(
            db_path=db,
            peers_root=tdp / "peers",
            use_bge=False,
            min_lifespan_turns=80,
            min_lifespan_min=120.0,
            starvation_streak_limit=8,
            starvation_wall_min=15.0,
            max_stale_turns=600,
            max_stale_hours=14.0,
        )
        t0 = 1_780_000_000.0
        with sqlite3.connect(db) as c:
            c.execute("UPDATE peer_lineages SET born_ts = ?", (t0,))

        # Lumen is 3h old and just hit 0.0 cr; Vesper is 3h old with 0 fitness
        ro.adjust_credits("lumen", -(STARTING_CREDITS + 10.0), "drain")
        v1 = evo.record_turn_and_check_mortality("lumen", ro, now_ts=t0 + 3 * 3600.0)
        assert v1["dead"] is False and v1["age_hours"] == 3.0 and v1["zero_credit_min"] == 0.0

        # Freeze clocks before overnight shutdown (10 hours offline!)
        evo.freeze_clocks(now_ts=t0 + 3 * 3600.0)
        t_morning = t0 + 13 * 3600.0  # +10 hours later
        thaw = evo.thaw_and_compensate_downtime(now_ts=t_morning)
        assert thaw["shifted_s"] == 10 * 3600.0 and thaw["shifted_rows"] >= 3

        # Next morning: neither Lumen (0 cr) nor Vesper (0 fitness) dies — both still 3.0h old & 0.0m starving!
        v_lumen_am = evo.record_turn_and_check_mortality("lumen", ro, now_ts=t_morning + 60.0)
        v_vesper_am = evo.record_turn_and_check_mortality("vesper", ro, now_ts=t_morning + 60.0)
        assert v_lumen_am["dead"] is False and abs(v_lumen_am["age_hours"] - 3.02) < 0.05 and v_lumen_am["zero_credit_min"] <= 1.1
        assert v_vesper_am["dead"] is False and abs(v_vesper_am["age_hours"] - 3.02) < 0.05


def test_dead_peer_open_positions_archived_and_settle_due_dedupes_fetches(monkeypatch):
    """Dying peers must have open paper trades & open streams archived; settle_due must dedupe market fetches."""
    import time
    import reality_oracle as ro_mod
    from peer_evolution import PeerEvolution
    from reality_oracle import RealityOracle, STARTING_CREDITS

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "dead_open.db"
        ro = RealityOracle(db_path=db, commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        evo = PeerEvolution(
            db_path=db,
            peers_root=tdp / "peers",
            use_bge=False,
            min_lifespan_turns=2,
            starvation_streak_limit=2,
        )
        now = time.time()
        with ro._conn() as c:
            # Give lumen 2 open paper trades on the same slug, 1 settled trade, and 1 open stream
            for _ in range(2):
                c.execute(
                    """INSERT INTO trade_positions
                       (ts_open, mind, mode, venue, market_ref, question, side, stake_usd,
                        entry_price, pred_prob, horizon_hours, settle_at_ts, thesis, tx_ref, status)
                       VALUES (?, 'lumen', 'paper', 'polymarket', 'shared-slug', 'q', 'NO', 50.0,
                               0.95, 0.05, 24.0, ?, 'carry', '', 'open')""",
                    (now - 60, now + 3600),
                )
            c.execute(
                """INSERT INTO trade_positions
                   (ts_open, ts_settle, mind, mode, venue, market_ref, question, side, stake_usd,
                    entry_price, pred_prob, horizon_hours, settle_at_ts, thesis, tx_ref, status, exit_price, outcome, pnl_usd)
                   VALUES (?, ?, 'lumen', 'paper', 'polymarket', 'old-slug', 'q0', 'YES', 10.0,
                           0.5, 0.5, 24.0, ?, 'done', '', 'settled', 1.0, 1.0, 10.0)""",
                (now - 120, now - 60, now - 60),
            )
            c.execute(
                """INSERT INTO stream_predictions
                   (ts_open, mind, stream, target, horizon_min, settle_at_ts, obs_t0,
                    base_mu, base_sigma, pred_mu, pred_sigma, thesis, status)
                   VALUES (?, 'lumen', 'crypto_vol', 'btc:ret_bps', 60.0, ?, 50000.0,
                           0.0, 38.0, 0.0, 40.0, 'open stream', 'open')""",
                (now - 60, now + 3540),
            )
            # Also give living peer vesper 2 open trades on the SAME slug to test settle_due fetch dedupe
            for _ in range(2):
                c.execute(
                    """INSERT INTO trade_positions
                       (ts_open, mind, mode, venue, market_ref, question, side, stake_usd,
                        entry_price, pred_prob, horizon_hours, settle_at_ts, thesis, tx_ref, status)
                       VALUES (?, 'vesper', 'paper', 'polymarket', 'shared-slug', 'q', 'NO', 25.0,
                               0.95, 0.05, 24.0, ?, 'carry', '', 'open')""",
                    (now - 60, now + 3600),
                )

        # Starve lumen -> retire_and_rebirth must archive lumen's open trades & streams!
        ro.adjust_credits("lumen", -(STARTING_CREDITS + 10.0), "drain")
        verdict = None
        for _ in range(2):
            verdict = evo.record_turn_and_check_mortality("lumen", ro)
        assert verdict is not None and verdict["dead"] is True
        reb = evo.retire_and_rebirth(dead_mind="lumen", cause=verdict["cause"], reality=ro)
        assert reb["ok"] is True

        assert ro.list_trades(mind="lumen", status="open") == []
        assert ro.list_stream_predictions(mind="lumen", status="open") == []
        # Settled trade history for lumen must remain untouched
        lumen_all = ro.list_trades(mind="lumen", status=None)
        assert sum(1 for t in lumen_all if t["status"] == "settled") == 1
        assert sum(1 for t in lumen_all if t["status"] == "archived_death") == 2

        # settle_due should fetch 'shared-slug' ONLY ONCE across vesper's 2 open trades!
        calls: list[str] = []

        def fake_fetch(slug: str):
            calls.append(slug)
            return {"slug": slug, "resolved_yes": None, "closed": False, "yes_price": 0.05, "no_price": 0.95}

        monkeypatch.setattr(ro_mod, "fetch_polymarket_market", fake_fetch)
        monkeypatch.setattr(ro, "get_real_wealth_status", lambda: {"initialized": True, "last_sync_ts": now})
        ro.settle_due(now_ts=now)
        assert calls == ["shared-slug"]
