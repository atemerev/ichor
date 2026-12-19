"""Tests for Reality Oracles (paper/live trading), Cultural Ratchet, Scarcity Economy, and Escalations."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path


def test_paper_trading_polymarket_brier_skill_spot_and_breakthrough_escalation():
    from reality_oracle import RealityOracle

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = RealityOracle(
            db_path=tdp / "ro.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "escalations.jsonl",
        )
        t0 = 1_700_000_000.0

        # Position size cap (>25% of $1000 rejected)
        too_big = ro.open_trade(
            mind="lumen",
            venue="polymarket",
            market_ref="test-mkt-big",
            side="YES",
            stake_usd=400.0,
            entry_price=0.40,
            pred_prob=0.80,
            thesis="Oversized bet",
            now_ts=t0,
        )
        assert too_big["ok"] is False and "Position cap" in too_big["error"]

        # Open & settle 5 winning trades beating the market -> credits earned + paper breakthrough auto-escalated!
        cr_before = ro.get_economy("lumen")["credits"]
        for i in range(5):
            op = ro.open_trade(
                mind="lumen",
                venue="polymarket",
                market_ref=f"mkt-{i}",
                side="YES",
                stake_usd=50.0,
                entry_price=0.40,
                pred_prob=0.80,
                thesis=f"Edge #{i}: market underprices base rate",
                now_ts=t0 + i * 10,
            )
            assert op["ok"] is True
            st = ro.settle_position(op["id"], outcome_or_exit=1.0, now_ts=t0 + 100 + i * 10)
            assert st["ok"] is True
            assert st["pnl_usd"] == 75.0  # 50/0.40 - 50 = 75.0
            assert st["brier_skill"] > 0.30  # (0.6^2 - 0.2^2) = 0.32

        assert ro.get_economy("lumen")["credits"] > cr_before
        board = {b["mind"]: b for b in ro.leaderboard()}
        assert board["lumen"]["settled_paper"] == 5
        assert board["lumen"]["paper_pnl_usd"] == 375.0

        # Paper breakthrough auto-escalated cleanly
        escs = ro.list_escalations(status="pending_review")
        assert any(e["kind"] == "paper_breakthrough" and e["mind"] == "lumen" for e in escs)
        assert (tdp / "escalations.jsonl").exists()

        # Anti-straddle guard: cannot bet opposite side on same open market
        s_a = ro.open_trade(
            mind="kestrel", venue="polymarket", market_ref="fed-straddle-test", side="YES",
            stake_usd=50.0, entry_price=0.50, pred_prob=0.60, thesis="YES side", now_ts=t0,
        )
        assert s_a["ok"] is True
        s_b = ro.open_trade(
            mind="kestrel", venue="polymarket", market_ref="fed-straddle-test", side="NO",
            stake_usd=50.0, entry_price=0.50, pred_prob=0.40, thesis="NO hedge straddle", now_ts=t0 + 1,
        )
        assert s_b["ok"] is False and "Anti-straddle" in s_b["error"]

        # Symmetric trade loss: losing paper trade actively deducts credits!
        cr_k0 = ro.get_economy("kestrel")["credits"]
        st_loss = ro.settle_position(s_a["id"], outcome_or_exit=0.0, now_ts=t0 + 100)
        assert st_loss["ok"] is True and st_loss["pnl_usd"] == -50.0 and st_loss["credits_awarded"] < 0.0
        assert ro.get_economy("kestrel")["credits"] < cr_k0

        # Spot SHORT trade with realistic 10 bps fee
        op_s = ro.open_trade(
            mind="vesper",
            venue="spot",
            market_ref="BTC",
            side="SHORT",
            stake_usd=100.0,
            entry_price=100_000.0,
            horizon_hours=6.0,
            thesis="Overextended funding rate",
            now_ts=t0,
        )
        assert op_s["ok"] is True
        st_s = ro.settle_position(op_s["id"], outcome_or_exit=95_000.0, now_ts=t0 + 22_000)
        assert st_s["ok"] is True
        assert 4.85 <= st_s["pnl_usd"] <= 4.95  # +5% - 0.10% fee = +$4.90


def test_cultural_ratchet_commons_publish_royalties_and_anti_farming():
    from reality_oracle import COMMONS_ROYALTY_CREDITS, RealityOracle

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = RealityOracle(
            db_path=tdp / "ro.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "escalations.jsonl",
        )
        t0 = 1_700_000_000.0

        # Invalid syntax rejected
        bad = ro.publish_commons(author="kestrel", name="broken_mod", code="def f(:\n  pass", description="broken")
        assert bad["ok"] is False and "SyntaxError" in bad["error"]

        # Valid tool published by Kestrel
        pub = ro.publish_commons(
            author="kestrel",
            name="poly_orderbook_edge",
            code="def compute_edge(p_yes: float, p_model: float) -> float:\n    return p_model - p_yes\n",
            domain="markets",
            description="Computes clean Polymarket mispricing spread.",
        )
        assert pub["ok"] is True
        assert (tdp / "commons" / "poly_orderbook_edge.py").exists()

        cr0 = ro.get_economy("kestrel")["credits"]

        # Self-use pays ZERO royalty
        u_self = ro.record_commons_use(name="poly_orderbook_edge", user="kestrel", now_ts=t0)
        assert u_self["ok"] is True and u_self["royalty_paid"] == 0.0
        assert ro.get_economy("kestrel")["credits"] == cr0

        # Cross-mind adoption by Lumen pays full royalty
        u_ext1 = ro.record_commons_use(name="poly_orderbook_edge", user="lumen", note="Used in market scan", now_ts=t0 + 10)
        assert u_ext1["ok"] is True and u_ext1["royalty_paid"] == COMMONS_ROYALTY_CREDITS
        assert ro.get_economy("kestrel")["credits"] == cr0 + COMMONS_ROYALTY_CREDITS

        # Immediate repeat use by Lumen within 6h cooldown pays 0 (anti-farming!)
        u_ext2 = ro.record_commons_use(name="poly_orderbook_edge", user="lumen", now_ts=t0 + 120)
        assert u_ext2["ok"] is True and u_ext2["royalty_paid"] == 0.0

        # Different peer (Vesper) adopting it DOES pay another royalty
        u_ext3 = ro.record_commons_use(name="poly_orderbook_edge", user="vesper", now_ts=t0 + 130)
        assert u_ext3["ok"] is True and u_ext3["royalty_paid"] == COMMONS_ROYALTY_CREDITS

        ranked = ro.list_commons()
        assert ranked[0]["name"] == "poly_orderbook_edge" and ranked[0]["external_uses"] == 3


        # 4. Automatic commons reference detection (imports + execution credited, passive reads ignored)
        from reality_oracle import detect_commons_references

        known = {"poly_orderbook_edge", "carry_scanner"}
        assert detect_commons_references("cat world/commons/poly_orderbook_edge.py", known, is_shell_cmd=True) == set()
        assert detect_commons_references("grep -n edge world/commons/poly_orderbook_edge.py", known, is_shell_cmd=True) == set()
        assert detect_commons_references("python3 world/commons/poly_orderbook_edge.py --scan", known, is_shell_cmd=True) == {"poly_orderbook_edge"}
        assert detect_commons_references(
            "python3 -c 'from world.commons import poly_orderbook_edge, carry_scanner'",
            known,
            is_shell_cmd=True,
        ) == {"poly_orderbook_edge", "carry_scanner"}
        assert detect_commons_references(
            "import sys; sys.path.insert(0, 'world/commons')\nimport carry_scanner\n",
            known,
            is_shell_cmd=False,
        ) == {"carry_scanner"}


def test_scarcity_economy_agy_gate_live_escalation_and_stripped_prompt():
    import freehand_daemon as fh
    from reality_oracle import RealityOracle, STARTING_CREDITS

    # 1. Verify self-plumbing pointers are stripped from ENVIRONMENT_PROMPT
    for plumbing in ("affect_dynamics.py", "psyche_basis.pt", "autonoma_readout.json", "introspect_probe.py"):
        assert plumbing not in fh.ENVIRONMENT_PROMPT, f"Self-plumbing should be stripped from ENVIRONMENT_PROMPT: {plumbing}"
    assert len(fh.ENVIRONMENT_PROMPT.split()) <= 500

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = RealityOracle(
            db_path=tdp / "ro.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "escalations.jsonl",
        )
        # Drain credits below 2.0 -> oracle gate blocks & pacing slows down
        ro.adjust_credits("vesper", -(STARTING_CREDITS - 1.0), "test_drain")
        assert ro.get_economy("vesper")["credits"] == 1.0
        ok, bal = ro.charge_oracle("vesper")
        assert ok is False and bal == 1.0
        assert ro.pacing_multiplier("vesper") > 2.0

        # Award credits -> oracle unlocks
        ro.adjust_credits("vesper", 5.0, "verified_edge")
        ok2, bal2 = ro.charge_oracle("vesper")
        assert ok2 is True and bal2 == 4.0

        # Temporal metabolic decay: in-turn `sleep 600` (10 min) burns compute + 10m wall-clock decay (no sleep exploit!)
        from reality_oracle import TURN_RENT_CREDITS, WALL_RENT_CREDITS_PER_MIN
        before_sleep = ro.get_economy("vesper")["credits"]
        after_sleep = ro.burn_turn("vesper", elapsed_s=600.0)
        expected_burn = TURN_RENT_CREDITS + 10.0 * WALL_RENT_CREDITS_PER_MIN
        assert abs((before_sleep - after_sleep) - expected_burn) < 0.01

        # Cap single-turn temporal decay at 1800s so offline downtime cannot insta-kill
        ro.adjust_credits("lumen", 0.0, "init")
        before_cap = ro.get_economy("lumen")["credits"]
        after_cap = ro.burn_turn("lumen", elapsed_s=86400.0)
        expected_cap_burn = TURN_RENT_CREDITS + 30.0 * WALL_RENT_CREDITS_PER_MIN
        assert abs((before_cap - after_cap) - expected_cap_burn) < 0.01

        # Phantom live trade without real tx_ref rejected
        bad_live = ro.open_trade(
            mind="ichor",
            venue="polymarket",
            market_ref="live-mkt-bad",
            side="YES",
            stake_usd=5.0,
            mode="live",
            entry_price=0.50,
            pred_prob=0.75,
            thesis="No tx hash",
            tx_ref="pending",
        )
        assert bad_live["ok"] is False and "--tx" in bad_live["error"]

        # Live trade opening is a journal entry only — NEVER fires phantom escalations until real on-chain HWM profit!
        live_op = ro.open_trade(
            mind="ichor",
            venue="polymarket",
            market_ref="live-mkt-1",
            side="YES",
            stake_usd=5.0,
            mode="live",
            entry_price=0.50,
            pred_prob=0.75,
            thesis="High conviction live bet",
            tx_ref="0xdeadbeef",
            now_ts=1_699_000_000.0,
        )
        assert live_op["ok"] is True
        escs = ro.list_escalations(status="pending_review")
        assert not any("live-mkt-1" in e["title"] for e in escs)

        # Duplicate / cooldown explicit escalation blocked
        e1 = ro.escalate(mind="ichor", kind="financial_edge", title="Funding rate arb edge", evidence="Backtest Sharpe 2.4 over 90d.", now_ts=1_700_000_000.0)
        assert e1["ok"] is True
        e2 = ro.escalate(mind="ichor", kind="financial_edge", title="Another edge", evidence="Too soon within 30m cooldown.", now_ts=1_700_000_100.0)
        assert e2["ok"] is False and e2["reason"] == "cooldown"


def test_oracle_kernel_isolation_and_rpc_security():
    import pytest
    from epistemic_lab import EpistemicLab
    from reality_oracle import RealityOracle, get_or_create_mind_token, start_oracle_rpc_server
    from sandbox import run_sandboxed_bash

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        epi_db = tdp / "epi.db"
        tokens_file = tdp / ".tokens.json"
        host_ro = RealityOracle(
            db_path=tdp / "oracle.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=epi_db,
        )
        lab = EpistemicLab(db_path=epi_db, use_bge=False)
        c = lab.propose_conjecture(
            domain="markets",
            question="Is BTC barrier pricer accurate?",
            hypothesis="Yes",
            prediction="Zero error across all horizons.",
        )
        lab.resolve_conjecture(
            c["id"],
            observed="Failed badly under jump volatility regime.",
            verdict="refuted",
            insight="Jump-diffusion dominates pure GBM.",
        )

        srv, _thr = start_oracle_rpc_server(
            host_ro,
            port=0,
            tokens_file=tokens_file,
            epistemic_db_path=epi_db,
        )
        port = srv.server_address[1]
        rpc_url = f"http://127.0.0.1:{port}"
        try:
            vesper_tok = get_or_create_mind_token("vesper", tokens_file=tokens_file)
            lumen_tok = get_or_create_mind_token("lumen", tokens_file=tokens_file)

            # 1. Unauthenticated write rejected
            unauth = RealityOracle(rpc_url=rpc_url, rpc_token="bad-token")
            with pytest.raises(PermissionError):
                unauth.publish_commons(author="vesper", name="x", code="x=1\n", description="nope")

            # 2. Direct host-only methods unconditionally blocked on RPC client
            v_cli = RealityOracle(rpc_url=rpc_url, rpc_token=vesper_tok)
            with pytest.raises(PermissionError):
                v_cli.settle_position(1, outcome_or_exit=1.0)
            with pytest.raises(PermissionError):
                v_cli.adjust_credits("vesper", 999.0, "hack")

            # 3. Identity spoofing blocked: vesper token passing author="ichor" still attributes to "vesper"
            pub = v_cli.publish_commons(
                author="ichor",
                name="legit_tool",
                code="def ping():\n    return 'ok'\n",
                domain="science",
                description="A clean tool.",
            )
            assert pub["ok"] is True and pub["author"] == "vesper"

            # 4. Cross-mind use by lumen pays royalty to vesper, while self-use spoofing fails
            u_self = v_cli.record_commons_use(name="legit_tool", user="lumen", note="spoof attempt")
            assert u_self["ok"] is True and u_self["user"] == "vesper" and u_self["royalty_paid"] == 0.0
            l_cli = RealityOracle(rpc_url=rpc_url, rpc_token=lumen_tok)
            u_real = l_cli.record_commons_use(name="legit_tool", user="lumen", note="real use")
            assert u_real["ok"] is True and u_real["royalty_paid"] > 0.0

            # 5. Falsification bounty awards ONCE and blocks duplicate claims
            b1 = v_cli.claim_falsification_bounty(mind="ichor", conjecture_id=c["id"])
            assert b1["ok"] is True and b1["mind"] == "vesper"
            b2 = v_cli.claim_falsification_bounty(mind="vesper", conjecture_id=c["id"])
            assert b2["ok"] is False and "already claimed" in b2["error"].lower()

            # 6. Real bwrap kernel isolation: oracle_state/ completely hidden AND RPC works inside bwrap
            import sys
            from config import ORACLE_DIR
            ORACLE_DIR.mkdir(parents=True, exist_ok=True)
            py_probe = (
                "from reality_oracle import RealityOracle\n"
                "ro = RealityOracle()\n"
                "assert len(ro.all_economies()) >= 4\n"
                "try:\n"
                "    ro.settle_position(1, outcome_or_exit=1.0)\n"
                "    raise SystemExit('EXPLOIT_SUCCEEDED')\n"
                "except PermissionError:\n"
                "    print('ISOLATED_OK')\n"
            )
            rc, out, err, _dt, used = run_sandboxed_bash(
                f"ls -A {str(ORACLE_DIR)!r} | wc -l && "
                f"{sys.executable} - <<'PY'\n{py_probe}PY",
                timeout=15,
                extra_env={
                    "AUTONOMA_MIND_NAME": "vesper",
                    "AUTONOMA_ORACLE_RPC_URL": rpc_url,
                    "AUTONOMA_ORACLE_TOKEN": vesper_tok,
                },
            )
            assert used is True and rc == 0, f"rc={rc} out={out} err={err}"
            lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
            assert lines[0] == "0", f"oracle_state leaked into bwrap: {out}"
            assert "ISOLATED_OK" in lines, f"Unexpected sandbox test output: {out}"
        finally:
            srv.shutdown()
            srv.server_close()


def test_anti_farming_domain_decay_and_stream_oracles():
    import pytest
    from epistemic_lab import EpistemicLab
    from reality_oracle import RealityOracle, get_or_create_mind_token, start_oracle_rpc_server

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        epi_db = tdp / "epi.db"
        tokens_file = tdp / ".tokens.json"
        ro = RealityOracle(
            db_path=tdp / "oracle.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=epi_db,
        )
        lab = EpistemicLab(db_path=epi_db, use_bge=False)

        # 1. Cross-mind falsification: self-refutation blocked, independent mind rewarded + domain decay!
        c1 = lab.propose_conjecture(
            domain="physics",
            question="Does pressure stay constant?",
            hypothesis="Yes",
            prediction="Zero change across 6h.",
            proposer="ichor",
        )
        lab.resolve_conjecture(c1["id"], observed="Pressure dropped sharply by 8 hPa.", verdict="refuted")
        self_claim = ro.claim_falsification_bounty(mind="ichor", conjecture_id=c1["id"], epistemic_db_path=epi_db)
        assert self_claim["ok"] is False and "self-falsification" in self_claim["error"].lower()

        ext1 = ro.claim_falsification_bounty(mind="vesper", conjecture_id=c1["id"], epistemic_db_path=epi_db)
        assert ext1["ok"] is True and ext1["decay_multiplier"] == 1.0 and ext1["delta"] == 2.5

        c2 = lab.propose_conjecture(
            domain="physics",
            question="Does wind speed stay zero?",
            hypothesis="Yes",
            prediction="Flat 0 km/h.",
            proposer="ichor",
        )
        lab.resolve_conjecture(c2["id"], observed="Gusts hit 42 km/h.", verdict="refuted")
        ext2 = ro.claim_falsification_bounty(mind="vesper", conjecture_id=c2["id"], epistemic_db_path=epi_db)
        assert ext2["ok"] is True and ext2["decay_multiplier"] <= 0.80 and ext2["delta"] < ext1["delta"]

        # 2. Future-stream Gaussian NLL scoring (sharp accurate forecast beats persistence; bad forecast gets 0)
        t0 = 1_700_000_000.0
        p_good = ro.open_stream_prediction(
            mind="lumen",
            stream="weather",
            target="zurich:temp_c",
            mu=12.5,
            sigma=0.35,
            horizon_min=60.0,
            thesis="Diurnal warming + föhn wind",
            obs_t0=11.0,
            now_ts=t0,
        )
        assert p_good["ok"] is True
        s_good = ro.settle_stream_prediction(p_good["id"], obs_t1=12.4, now_ts=t0 + 3600.0)
        assert s_good["ok"] is True and s_good["delta_nll_nats"] > 0.5 and s_good["credits_awarded"] > 0.5

        # Symmetric skin-in-the-game: catastrophic miss forfeits 0.50 stake AND deducts NLL loss penalty (-3.0 total)
        cr_lumen_pre = ro.get_economy("lumen")["credits"]
        p_bad = ro.open_stream_prediction(
            mind="lumen",
            stream="weather",
            target="zurich:temp_c",
            mu=25.0,
            sigma=0.20,
            horizon_min=60.0,
            thesis="Overconfident miss",
            obs_t0=11.0,
            now_ts=t0,
        )
        assert p_bad["ok"] is True and abs(ro.get_economy("lumen")["credits"] - (cr_lumen_pre - 0.50)) < 0.01
        s_bad = ro.settle_stream_prediction(p_bad["id"], obs_t1=11.2, now_ts=t0 + 3600.0)
        assert s_bad["ok"] is True and s_bad["delta_nll_nats"] < -10.0 and s_bad["credits_awarded"] == -3.0
        assert abs(ro.get_economy("lumen")["credits"] - (cr_lumen_pre - 3.0)) < 0.01

        # 3. Text compression oracle is disabled by operator policy
        disabled_cmp = ro.submit_compression(
            mind="kestrel",
            corpus="arxiv",
            code="import lzma\ndef compress(d): return lzma.compress(d)\ndef decompress(b): return lzma.decompress(b)\n",
            now_ts=t0,
        )
        assert disabled_cmp["ok"] is False and "disabled" in disabled_cmp["error"].lower()

        # 4. RPC security: direct settle_stream_prediction blocked in sandbox RPC client
        srv, _thr = start_oracle_rpc_server(ro, port=0, tokens_file=tokens_file, epistemic_db_path=epi_db)
        rpc_url = f"http://127.0.0.1:{srv.server_address[1]}"
        try:
            tok = get_or_create_mind_token("vesper", tokens_file=tokens_file)
            cli = RealityOracle(rpc_url=rpc_url, rpc_token=tok)
            cat = cli.stream_catalog()
            assert "weather" in (cat.get("streams") or cat)
            assert len(cli.stream_leaderboard()) >= 4
            with pytest.raises(PermissionError):
                cli.settle_stream_prediction(1, obs_t1=12.0)
        finally:
            srv.shutdown()
            srv.server_close()


def test_stale_stream_expiry_clipped_nats_and_inverted_prob_guard():
    from reality_oracle import RealityOracle

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = RealityOracle(db_path=tdp / "ro.db", commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        t0 = 1_750_000_000.0

        # 1. Self-contradictory NO bet @ 0.98 with --prob 0.99 (inverted P(NO) vs P(YES)) is rejected cleanly
        bad_no = ro.open_trade(
            mind="solon", venue="polymarket", market_ref="btc-dip", side="NO",
            stake_usd=20.0, entry_price=0.98, pred_prob=0.99, thesis="carry", now_ts=t0,
        )
        assert bad_no["ok"] is False and "P(YES)" in bad_no["error"]

        ok_no = ro.open_trade(
            mind="solon", venue="polymarket", market_ref="btc-dip", side="NO",
            stake_usd=20.0, entry_price=0.98, pred_prob=0.01, thesis="carry", now_ts=t0,
        )
        assert ok_no["ok"] is True

        # 2. Overdue 30m forecast settled 11h late (e.g. overnight shutdown) expires cleanly & refunds 0.50 stake
        cr0 = ro.get_economy("solon")["credits"]
        op = ro.open_stream_prediction(
            mind="solon", stream="crypto_vol", target="btc:ret_bps",
            mu=0.0, sigma=300.0, horizon_min=30.0, thesis="wide", obs_t0=50000.0, now_ts=t0,
        )
        assert op["ok"] is True
        res = ro.settle_due_streams(now_ts=t0 + 11 * 3600.0)
        assert len(res) == 1 and res[0]["status"] == "expired_stale" and res[0]["delta_nll_nats"] == 0.0
        assert abs(ro.get_economy("solon")["credits"] - cr0) < 0.01

        # 3. Single extreme delta_nll outlier is clipped to [-4.0, +4.0] in stream_leaderboard
        op2 = ro.open_stream_prediction(
            mind="flint", stream="crypto_vol", target="btc:ret_bps",
            mu=0.0, sigma=300.0, horizon_min=30.0, thesis="tail", obs_t0=50000.0, now_ts=t0,
        )
        s2 = ro.settle_stream_prediction(op2["id"], obs_t1=48000.0, now_ts=t0 + 1800.0)
        assert s2["delta_nll_nats"] > 50.0
        fb = {r["mind"]: r for r in ro.stream_leaderboard()}["flint"]
        assert fb["clipped_delta_nll_nats"] == 4.0



