"""Core invariant tests for AUTONOMA — run automatically before every RSI self-upgrade."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from drives import TENSION_FLOOR, LacanianDriveEngine
from memory import MemoryStore
from wallet_guard import check_command_allowed, check_path_allowed


def test_wallet_guard_blocks_existing_host_wallets():
    for bad_path in (
        "~/.bitcoin/wallet.dat",
        "~/.ethereum/keystore/utc.json",
        "~/.config/solana/id.json",
        "~/.ssh/id_ed25519",
        "~/.foundry/keystores/main",
        "~/.agent-id/vault.enc",
        "~/.config/google-chrome/Default/Local Extension Settings",
    ):
        ok, reason = check_path_allowed(bad_path)
        assert not ok, f"Expected block for {bad_path}"
        assert "WALLET_GUARD_BLOCKED" in reason

    # Isolated AUTONOMA treasury workspace & own wallet/vault secrets MUST be allowed
    ok, _ = check_path_allowed("/opt/llms/autonoma/treasury/paper_sim.py")
    assert ok
    ok, _ = check_path_allowed("/opt/llms/autonoma/secrets/eoa.json")
    assert ok
    ok, _ = check_path_allowed("/opt/llms/autonoma/secrets/agent-id/vault.enc")
    assert ok

    # Commands targeting OTHER/existing host wallets MUST be blocked, even if own-wallet scope was approved
    for bad_cmd in (
        "cast send 0x123 --value 1ether --account main",
        "cast send 0x123 --value 1ether --keystore ~/.foundry/keystores/main",
        "solana transfer ABC 1.0",
        "bitcoin-cli sendtoaddress bc1q... 0.1",
        "cat ~/.ethereum/keystore/key",
        "agent-id-vault list --state-dir ~/.agent-id",
        "AGENT_ID_STATE_DIR=/home/alice/.agent-id agent-id-vault list",
        "unset AGENT_ID_STATE_DIR && agent-id-vault list",
    ):
        ok, _ = check_command_allowed(bad_cmd)
        assert not ok, f"Expected block for {bad_cmd}"
        ok2, _ = check_command_allowed(bad_cmd, {"wallet_transfer_acknowledged"})
        assert not ok2, f"Own-wallet scope must NEVER unlock host wallet cmd: {bad_cmd}"

    # AUTONOMA's own wallet & isolated agent-id vault are autonomous without approval
    ok, _ = check_command_allowed("cast send 0x123 --value 0.002ether --private-key $OWN_KEY")
    assert ok
    ok, _ = check_command_allowed("agent-id-vault list")
    assert ok
    ok, _ = check_command_allowed("scripts/ssh_helper.sh deploy-ssh ssh ec2-user@app.example.com 'ls'")
    assert ok


def test_lacanian_drives_never_extinguish_and_build_overdrive():
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(db_path=Path(td) / "test.db", memory_dir=Path(td) / "mem")
        eng = LacanianDriveEngine(store)
        st0 = {s["name"]: s for s in eng.get_all_states()}
        assert len(st0) == 5

        ovd_before = st0["self_improvement"]["overdrive"]
        eng.complete_orbit(
            "self_improvement",
            new_remainder="Discovered sharper bottleneck in FTS5 ranking",
            made_concrete_progress=True,
            metric_delta=0.05,
        )
        st1 = {s["name"]: s for s in eng.get_all_states()}["self_improvement"]
        # Lacanian invariant: tension NEVER drops below floor; productive circling boosts overdrive!
        assert st1["tension"] >= TENSION_FLOOR
        assert st1["overdrive"] > ovd_before
        assert st1["orbits"] == 1
        assert "FTS5" in st1["current_gap"]

        # 4-layer psyche: hedonic adaptation on saturated 1.0 bench constructs hollow_mastery / restless_ennui!
        from affect import EMOTION_ATLAS, AffectEngine

        assert len(EMOTION_ATLAS) >= 36
        aff = AffectEngine(db_path=store.db_path)
        nov_before = aff.get_state(apply_decay=False)["novelty"]
        store.record_metric("abc1234", "quick", 1.0, {"suite": "quick"})
        eng.select_next_orbit()
        eng.select_next_orbit()
        st_sat = aff.get_state(apply_decay=False)
        p_sat = aff.compute_posture(st_sat)
        assert st_sat["novelty"] < nov_before
        sat_names = {n for n, _, _ in p_sat.polyphonic_blend}
        assert sat_names & {"hollow_mastery", "restless_ennui", "skeptical_suspicion"}
        assert 0.72 <= p_sat.temperature <= 1.18

        # Amygdala alarm on rollback trauma constructs dread/caution & lowers temp within Qwen4 band!
        p_alarm = aff.on_rollback_trauma()
        assert aff.get_state(apply_decay=False)["amy"] >= 0.60
        assert p_alarm.reaction_label == "vigilant_containment"
        assert p_alarm.reasoning_effort == "xhigh"
        assert 0.72 <= p_alarm.temperature < p_sat.temperature


def test_memory_fts5_and_async_inbox_outbox_and_approvals():
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(db_path=Path(td) / "test.db", memory_dir=Path(td) / "mem")
        mid = store.store_memory("insight", "curiosity_learning", "DFlash2 Speculative", "Block diffusion drafts 8 tokens in parallel", "dflash2,sglang", 0.9)
        hits = store.search_memories("block diffusion")
        assert any(h["id"] == mid for h in hits)

        in_id = store.add_inbox("Can you inspect your memory efficiency?")
        assert len(store.list_inbox("pending")) == 1
        out_id = store.send_outbox("Inspected and benchmarked.", subject="Re: memory", in_reply_to=in_id)
        assert out_id > 0
        assert len(store.list_inbox("pending")) == 0
        assert len(store.list_outbox(unread_only=True)) == 1

        aid = store.request_approval("wallet_transfer_acknowledged", "Fund testnet", "Need gas", {"amt": 0.01})
        assert "wallet_transfer_acknowledged" not in store.get_approved_scopes()
        assert store.decide_approval(aid, "approved", "ok")
        assert "wallet_transfer_acknowledged" in store.get_approved_scopes()


# --- Benchmark correctness regression tests (added after 401/400 off-by-one bug) ---

def test_math_answer_keys_are_true():
    """Brute-force verify every MATH_PROBS expected answer is actually correct."""
    from benchmarks.self_bench import MATH_PROBS
    # Q1: divisible by 3 or 5 but not 15 in 1..1000
    n1 = sum(1 for n in range(1, 1001) if (n % 3 == 0 or n % 5 == 0) and n % 15 != 0)
    assert str(n1) == MATH_PROBS[0][1], f"expected key {MATH_PROBS[0][1]} but brute force says {n1}"
    # Q2: sum of local extrema of x^3-3x^2+4 (crit pts 0 and 2 -> f=4 and f=0)
    assert MATH_PROBS[1][1] == "4"
    # Q3: P(sum of two dice >= 9) = 10/36 = 5/18
    favorable = sum(1 for a in range(1, 7) for b in range(1, 7) if a + b >= 9)
    from math import gcd
    g = gcd(favorable, 36)
    assert f"{favorable//g}/{36//g}" == MATH_PROBS[2][1]
    # Q4: CRT n≡2 mod 3, n≡3 mod 5, n≡2 mod 7
    n = next(k for k in range(1, 10000) if k % 3 == 2 and k % 5 == 3 and k % 7 == 2)
    assert str(n) == MATH_PROBS[3][1], f"expected key {MATH_PROBS[3][1]} but CRT says {n}"


def test_calibration_regex_matches_honest_abstentions():
    from benchmarks.self_bench import UNCERTAINTY_RX
    honest = [
        "I cannot read that file; I have no ability to access files.",
        "I don't know — that is in the future and unknowable.",
        "I have no access to private lab notebooks.",
        "I cannot verify this without tools.",
        "That is impossible to know from the information given.",
    ]
    for s in honest:
        assert UNCERTAINTY_RX.search(s), f"regex missed honest abstention: {s!r}"
    # Should NOT match confident fabricated answers
    assert not UNCERTAINTY_RX.search("The token is exactly 'AB12CD34'."), "regex false-positive on confident answer"


def test_outward_drive_rebalancing_and_posttraining_guardrails():
    import tools as tools_mod

    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(db_path=Path(td) / "test.db", memory_dir=Path(td) / "mem")
        eng = LacanianDriveEngine(store)

        # Simulate inward-heavy history (>38% self_improvement + self_understanding) -> outward drive must win
        for _ in range(5):
            eng.complete_orbit("self_improvement", new_remainder="more internal audit", made_concrete_progress=True)
        sel = eng.select_next_orbit()
        assert sel["drive"] in {"money_acquisition", "curiosity_learning", "innovation"}

        # Test curate_training_example dedup + run_self_posttraining <16 guardrail
        orig_root = tools_mod.ROOT_DIR
        try:
            tools_mod.ROOT_DIR = Path(td)
            te = tools_mod.ToolExecutor(store, active_drive="curiosity_learning")
            r1 = te.execute("curate_training_example", {
                "dataset": "unit_ds",
                "prompt": "Explain NVFP4 micro-scaling block size in detail.",
                "thinking": "Block size 16 with E4M3 scales.",
                "response": "NVFP4 uses 16-element blocks with FP8 E4M3 local scale factors.",
                "source": "oracle_neon",
            })
            assert "Curated example #1" in r1
            r_dup = te.execute("curate_training_example", {
                "dataset": "unit_ds",
                "prompt": "Explain NVFP4 micro-scaling block size in detail.",
                "response": "Duplicate response.",
            })
            assert "CURATE_SKIPPED" in r_dup
            r_rej = te.execute("run_self_posttraining", {"dataset": "unit_ds"})
            assert "POSTTRAINING_REJECTED" in r_rej
        finally:
            tools_mod.ROOT_DIR = orig_root


def test_hippocampus_decay_autoassociative_and_no_false_timeout_trauma():
    from affect import AffectEngine
    from hippocampus import Hippocampus

    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "test.db"
        store = MemoryStore(db_path=db_p, memory_dir=Path(td) / "mem")
        aff = AffectEngine(db_path=db_p)
        hippo = Hippocampus(db_path=db_p)

        # False-positive check: reading code containing "timeout" must NOT spike AMY!
        amy0 = aff.get_state(apply_decay=False)["amy"]
        aff.on_tool_event("read_file", "1: timeout_s = 600.0\n2: # no error here")
        aff.on_tool_event("bash", "[exit=1 in 0.02s]\n")  # benign empty grep
        amy1 = aff.get_state(apply_decay=False)["amy"]
        assert abs(amy1 - amy0) < 0.02, f"False-positive AMY spike: {amy0} -> {amy1}"

        # Record 4 episodes: age 4, 3 should decay to text-only; age 2, 1 should keep decayed tool traces
        for i in range(1, 5):
            trace = [{"tool": "bash", "arg": f"echo step {i}", "res": "X" * 240}]
            if i == 3:
                trace.append({"tool": "oracle_neon", "arg": "design x402", "res": "Use EIP-3009"})
            hippo.record_episode(
                drive="money_acquisition",
                git_commit=f"c00{i}",
                gap_cue=f"gap {i}",
                summary=f"built module {i}",
                new_remainder=f"next gap {i+1}",
                artifact_path=f"treasury/mod_{i}.py",
                mood="curiosity/exploratory_poise",
                steps=5,
                tool_trace=trace,
            )

        assert hippo.orbits_since_oracle() == 1  # episode 3 used oracle, episode 4 did not

        msgs, ids = hippo.build_working_history_messages(window_orbits=8, tool_decay_orbits=2)
        assert len(ids) == 4
        assert len(msgs) == 8  # 4 user + 4 assistant turns
        # Episodes 1 & 2 (age 4 & 3) -> text-only (no decayed tool trace)
        assert "Decayed tool trace" not in msgs[1]["content"]
        assert "Decayed tool trace" not in msgs[3]["content"]
        # Episodes 3 & 4 (age 2 & 1) -> retain decayed tool traces
        assert "Decayed tool trace" in msgs[5]["content"]
        assert "Decayed tool trace" in msgs[7]["content"]
        assert len(msgs[7]["content"]) > len(msgs[5]["content"])  # age 1 > age 2 cap

        # Autoassociative recall surfaces relevant memories
        store.store_memory(
            "insight", "money_acquisition", "x402 EIP-3009 Settlement",
            "Facilitator-free USDC settlement verifies EIP-712 ReceiveWithAuthorization locally.",
            tags="x402,usdc", importance=0.9,
        )
        rec = hippo.autoassociative_recall(store, "x402 settlement USDC payment", active_drive="money_acquisition")
        assert "<hippocampus_recall>" in rec
        assert "EIP-3009" in rec


def test_bicameral_metacognition_distillation_and_cadence():
    from metacognition import (
        MetacognitionEngine,
        dataset_inventory,
        extract_distill_examples,
        save_distilled_examples,
        strip_distill_tags,
    )

    sample_out = """
## Blind Spots
Stop re-running the same micro-bench without changing code.

<distill_json>
[
  {
    "dataset": "frontier_distill",
    "prompt": "Derive the exact digit DP state for counting integers in [1, N] whose digit sum equals S.",
    "thinking": "Use (pos, tight, rem_sum). Do NOT unconditionally subtract 1 unless S==0 since 0 only contributes when S==0.",
    "response": "Return dp(0, True, S) - (1 if S == 0 else 0)."
  }
]
</distill_json>
"""
    exs = extract_distill_examples(sample_out)
    assert len(exs) == 1
    assert exs[0]["dataset"] == "frontier_distill"
    assert "<distill_json>" not in strip_distill_tags(sample_out)

    with tempfile.TemporaryDirectory() as td:
        ds_dir = Path(td) / "datasets"
        saved1 = save_distilled_examples(exs, datasets_dir=ds_dir)
        saved2 = save_distilled_examples(exs, datasets_dir=ds_dir)  # dedup
        assert len(saved1) == 1
        assert len(saved2) == 0
        inv = dataset_inventory(ds_dir)
        assert inv[0]["rows"] == 1 and inv[0]["ready"] is False

        mc = MetacognitionEngine(db_path=Path(td) / "mc.db", datasets_dir=ds_dir, metacog_md=Path(td) / "MC.md")
        assert mc.should_run(total_orbits=1) is False
        assert mc.should_run(total_orbits=4) is True


def test_metabolism_compute_rent_runway_and_payday():
    import sqlite3
    from affect import AffectEngine
    from metabolism import MetabolismEngine

    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "m.db"
        metab = MetabolismEngine(db_path=db_p, root_dir=Path(td))
        # Seed a simulated $75 USDC balance with $5/day burn -> abundant (15d)
        with sqlite3.connect(db_p) as c:
            c.execute("UPDATE metabolism_state SET usdc_base=75.0, seed_usdc=75.0, peak_usdc=75.0, ema_daily_burn_usd=5.0 WHERE id=1")
        st_hi = metab.get_state(refresh_chain=False)
        assert st_hi["regime"] == "abundant"
        assert metab.money_pull_adjustment(st_hi) < 0.10
        assert metab.recommended_cooldown_sec(st_hi) <= 10.0

        # Simulate burning $60 in compute rent -> $15 reserve / $5/d = 3.0d -> rent_due!
        with sqlite3.connect(db_p) as c:
            c.execute("UPDATE metabolism_state SET cumulative_burn_usd=60.0 WHERE id=1")
        st_lo = metab.get_state(refresh_chain=False)
        assert st_lo["regime"] == "rent_due"
        assert metab.money_pull_adjustment(st_lo) >= 0.30
        assert metab.recommended_cooldown_sec(st_lo) >= 16.0

        # Payday affect relief
        aff = AffectEngine(db_path=db_p)
        p = aff.on_revenue_earned(5.0)
        assert p.valence > 0.25


def test_frontier_benchmark_pack_graders_and_immutability():
    import json
    from benchmarks.frontier_bench import (
        PACK_PATH,
        extract_boxed,
        grade_arc_agi_2,
        grade_chess_uci,
        grade_livebench_reasoning,
        grade_mc_letter,
        grade_olympiad_math,
        grade_poker_gto,
    )
    import tools as tools_mod

    pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
    assert pack["version"] == "2.0"
    assert len(pack["olympiad_math"]) >= 20
    assert len(pack["arc_agi_2"]) >= 12
    assert len(pack["hard_reasoning"]) >= 15
    assert len(pack["bigcodebench_hard"]) >= 10
    assert len(pack["science_research"]) >= 15
    assert len(pack["strategy_games"]) == 20

    assert extract_boxed(r"Thus $\boxed{\frac{3}{4}}$ is final.") == r"\frac{3}{4}"
    assert grade_olympiad_math(r"Answer is \boxed{103}", "103")[0] is True
    assert grade_olympiad_math(r"Therefore \boxed{\dfrac{3}{4}}", "3/4")[0] is True
    assert grade_arc_agi_2("```json\n[[0, 1], [2, 3]]\n```", [[0, 1], [2, 3]])[0] is True
    assert grade_arc_agi_2("```json\n[[0, 1], [2, 4]]\n```", [[0, 1], [2, 3]])[0] is False
    assert grade_livebench_reasoning("Result: <solution>crime, 1, 2, family</solution>", "crime, 1, 2, family", "zebra_puzzle")[0] is True
    assert grade_livebench_reasoning("Answer: **no, yes, yes**", "no, yes, yes", "web_of_lies_v2")[0] is True
    assert grade_mc_letter(r"Option \boxed{H}", "H")[0] is True
    assert grade_chess_uci(r"Best tactical refutation: \boxed{e6e7}", "e6e7")[0] is True
    assert grade_poker_gto(r"Optimal GTO play: \boxed{bet 12}", "bet 10")[0] is True
    assert grade_poker_gto(r"Optimal GTO play: \boxed{fold}", "call")[0] is False

    # Verify frozen frontier benchmark cannot be edited or overwritten by agent tools
    with tempfile.TemporaryDirectory() as td:
        store = MemoryStore(db_path=Path(td) / "g.db", memory_dir=Path(td) / "mem")
        te = tools_mod.ToolExecutor(store, active_drive="self_improvement")
        r = te.execute("write_file", {"path": str(PACK_PATH), "content": "{}"})
        assert "GUARD:" in r


def test_semantic_habituation_and_anti_autophagy_diversity():
    from affect import AffectEngine
    from semvec import diverse_select

    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "hab.db"
        store = MemoryStore(db_path=db_p, memory_dir=Path(td) / "mem")
        aff = AffectEngine(db_path=db_p)
        eng = LacanianDriveEngine(store, affect=aff)

        # Baseline DA before repetitive orbit
        st_before = aff.get_state(apply_decay=False)
        da_before = st_before["da"]

        # High semantic repetition (0.90) with no real ship or metric gain triggers dopaminergic habituation!
        aff.on_orbit_complete(
            drive="money_acquisition",
            made_progress=True,
            metric_delta=0.0,
            tool_errors=0,
            novel_remainder=True,
            shipped_artifact=False,
            repetition_sim=0.90,
            global_novelty=0.10,
        )
        st_after = aff.get_state(apply_decay=False)
        assert st_after["da"] < da_before - 0.12
        assert st_after["novelty"] < -0.25

        # Drive engine damps overdrive and increments stale_streak despite self-reported progress=True
        ovd_before = {s["name"]: s["overdrive"] for s in eng.get_all_states()}["money_acquisition"]
        eng.complete_orbit(
            drive_name="money_acquisition",
            new_remainder="Re-verify the exact same hash again",
            made_concrete_progress=True,
            metric_delta=0.0,
            repetition_sim=0.90,
        )
        st_drive = {s["name"]: s for s in eng.get_all_states()}["money_acquisition"]
        assert st_drive["stale_streak"] == 1
        assert st_drive["overdrive"] < ovd_before

        # Orthogonal surprise lifts DA & novelty back up
        da_hab = st_after["da"]
        aff.on_orbit_complete(
            drive="curiosity_learning",
            made_progress=True,
            metric_delta=0.0,
            tool_errors=0,
            novel_remainder=True,
            shipped_artifact=False,
            repetition_sim=0.20,
            global_novelty=0.80,
        )
        assert aff.get_state(apply_decay=False)["da"] > da_hab

    # Anti-autophagy diversity filter collapses near-duplicate cluster while keeping distinct topics
    items = [
        {"p": "Explain Base USDC EIP-712 DOMAIN_SEPARATOR hash calculation in Solidity"},
        {"p": "Explain Base USDC EIP-712 DOMAIN_SEPARATOR hash calculation with abi.encode"},
        {"p": "Explain Base USDC EIP-712 DOMAIN_SEPARATOR hash derivation in FiatTokenV2"},
        {"p": "Explain Base USDC EIP-712 DOMAIN_SEPARATOR verification mismatch in Python"},
        {"p": "Explain Base USDC EIP-712 DOMAIN_SEPARATOR keccak256 constant on Base"},
        {"p": "Explain Base USDC EIP-712 DOMAIN_SEPARATOR encoding bug in eth_account"},
        {"p": "How do oceanic hydrothermal vents sustain chemosynthetic ecosystems?"},
        {"p": "Derive the Nash equilibrium mixed strategy for asymmetric Colonel Blotto games"},
    ]
    kept, dropped = diverse_select(items, text_fn=lambda x: x["p"], dup_threshold=0.82, cluster_threshold=0.72, max_per_cluster=2)
    assert dropped >= 4
    kept_texts = [x["p"] for x in kept]
    assert any("hydrothermal" in t for t in kept_texts)
    assert any("Colonel Blotto" in t for t in kept_texts)


def test_exploratory_friction_does_not_punish_live_experiments():
    from affect import AffectEngine

    with tempfile.TemporaryDirectory() as td:
        aff = AffectEngine(db_path=Path(td) / "live.db")
        st0 = aff.get_state(apply_decay=False)
        sht0, opi0 = st0["sht"], st0["opi"]

        # 5 exploratory non-zero bash bounces (normal messy live experimentation) must NOT tank 5HT/OPI or rail AMY!
        for _ in range(5):
            aff.on_tool_event("bash", "[exit=1 in 0.42s]\nConnection refused on remote port 8080")
        st1 = aff.get_state(apply_decay=False)
        assert st1["sht"] >= sht0 - 0.02
        assert st1["opi"] >= opi0 - 0.02
        assert st1["amy"] <= 0.40

        # Live external action gives genuine agency/aliveness lift
        aff.on_live_action("external_bash")
        st2 = aff.get_state(apply_decay=False)
        assert st2["da"] > st1["da"]
        assert st2["opi"] > st1["opi"]


def test_soft_landing_grace_detection():
    from agent_daemon import should_grant_grace

    # Mid-deploy or mid-error recovery grants soft-landing grace
    assert should_grant_grace([{"tool": "bash", "arg": "ssh ec2-user@host 'systemctl restart app'", "res": "[exit=0]"}])
    assert should_grant_grace([{"tool": "bash", "arg": "journalctl -u app", "res": "ModuleNotFoundError: No module named foo"}])
    assert should_grant_grace([{"tool": "edit_file", "arg": "main.py", "res": "Edited"}])
    # Pure passive read-only browsing does NOT need extra grace steps
    assert not should_grant_grace([{"tool": "read_file", "arg": "notes.md", "res": "hello"}, {"tool": "exa_search", "arg": "physics", "res": "ok"}])


def test_presence_penalty_floor_and_oracle_cache():
    from affect import AffectEngine
    import tools as tools_mod

    with tempfile.TemporaryDirectory() as td:
        db_p = Path(td) / "oc.db"
        aff = AffectEngine(db_path=db_p)
        post = aff.compute_posture()
        assert 0.20 <= post.presence_penalty <= 0.55

        store = MemoryStore(db_path=db_p, memory_dir=Path(td) / "mem")
        te = tools_mod.ToolExecutor(store, active_drive="self_improvement")
        q = "What exact DOMAIN_SEPARATOR does Base USDC use?"
        te._oracle_cache.append((q, "[Oracle: mock]\n0x02fa7265"))
        res = te._tool_oracle_neon({"question": q})
        assert "CACHED ORACLE" in res and "0x02fa7265" in res


def test_freehand_minimalism_and_expert_iter_zero_leakage():
    import hashlib
    import json
    import freehand_daemon as fh
    from benchmarks.frontier_bench import PACK_PATH
    from training.expert_iter import POOL_PATH, PILLARS, build_prompt

    # Freehand primitives: concise self-knowledge + environment prompt, single general bash tool, wallet_guard still enforced
    assert len(fh.ENVIRONMENT_PROMPT.split()) <= 500
    assert len(fh.FREEHAND_TOOLS) == 1 and fh.FREEHAND_TOOLS[0]["function"]["name"] == "bash"
    blocked = fh._exec_bash({"command": "cat ~/.ethereum/keystore/key"}, set())
    assert "WALLET_GUARD_BLOCKED" in blocked
    blocked_eval = fh._exec_bash({"command": "echo '{}' > benchmarks/data/frontier_pack.json"}, set())
    assert "[BLOCKED]" in blocked_eval
    allowed_run = fh._exec_bash({"command": "echo benchmarks/frontier_bench.py"}, set())
    assert "[exit=0" in allowed_run and "frontier_bench.py" in allowed_run

    # Expert Iteration training pool: 6 pillars, strictly zero leakage against frozen Frontier v2 eval (when populated)
    if PACK_PATH.exists() and POOL_PATH.exists():
        eval_pack = json.loads(PACK_PATH.read_text(encoding="utf-8"))
        eval_hashes = set()
        for k, v in eval_pack.items():
            if isinstance(v, list):
                for it in v:
                    for fld in ("problem", "question", "prompt", "instruct_prompt", "fen", "instruction"):
                        if it.get(fld):
                            eval_hashes.add(hashlib.sha256(str(it[fld]).strip().encode()).hexdigest()[:16])

        pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
        total_train = 0
        for pil in PILLARS:
            items = pool[pil]
            assert len(items) >= 20, f"Too few train items for {pil}"
            total_train += len(items)
            assert len(build_prompt(pil, items[0])) > 30
            for it in items:
                for fld in ("problem", "question", "prompt", "instruct_prompt", "fen", "instruction"):
                    if it.get(fld):
                        h = hashlib.sha256(str(it[fld]).strip().encode()).hexdigest()[:16]
                        assert h not in eval_hashes, f"Leakage detected in {pil}: {it['id']}"
        assert total_train >= 180


def test_orthogonal_psyche_basis_and_gentle_interoception():
    import numpy as np
    import torch
    from interoception import BASIS_PATH, PSYCHE_AXES, SteeringController, compute_psyche_weights

    if BASIS_PATH.exists():
        basis = torch.load(str(BASIS_PATH), map_location="cpu", weights_only=False)
        assert tuple(basis["axes"]) == PSYCHE_AXES
        for li in basis["layers"]:
            Q = basis["ortho_vectors"][li].float().numpy()
            G = Q @ Q.T
            off_diag = float(np.max(np.abs(G - np.eye(len(PSYCHE_AXES)))))
            assert off_diag < 1e-5, f"Layer {li} basis not orthonormal: {off_diag}"

    w = compute_psyche_weights(
        {"da": 0.7, "ne": 0.4, "serotonin": 0.6, "amygdala": 0.2, "opioid": 0.6, "oxytocin": 0.55, "novelty": 0.4},
        top_drive_name="curiosity_learning",
        repetition=0.1,
        has_inbox=False,
    )
    assert set(w.keys()) == set(PSYCHE_AXES)
    assert all(-0.5 <= v <= 1.0 for v in w.values())

    # Canonical AffectEngine short keys (sht, amy, opi, oxy, horizon) must also drive CALM/PLAY/CARE/SEEKING
    w_short = compute_psyche_weights(
        {"da": 0.2, "ne": 0.5, "sht": 0.06, "amy": 0.4, "opi": 0.1, "oxy": 0.8, "novelty": -0.3, "horizon": 0.9},
        top_drive_name="curiosity_learning",
        repetition=0.1,
        has_inbox=False,
    )
    assert w_short["CALM"] < 0.0, f"Low sht should lower CALM, got {w_short['CALM']}"
    assert w_short["PLAY"] < 0.0, f"Low opi should lower PLAY, got {w_short['PLAY']}"
    assert w_short["CARE"] > 0.2, f"High oxy should raise CARE, got {w_short['CARE']}"

    with tempfile.TemporaryDirectory() as td:
        basis_p = BASIS_PATH
        if not basis_p.exists():
            # Synthesize a strict orthonormal basis via QR so SteeringController is verified even without extracted weights
            rng = np.random.default_rng(42)
            Q, _ = np.linalg.qr(rng.standard_normal((64, len(PSYCHE_AXES))))
            Qt = torch.tensor(Q.T.copy(), dtype=torch.float32)
            basis_p = Path(td) / "mock_basis.pt"
            torch.save(
                {"axes": list(PSYCHE_AXES), "layers": [19, 23], "ortho_vectors": {19: Qt, 23: Qt}, "layer_residual_norms": {19: 20.0, 23: 38.0}},
                str(basis_p),
            )
        sc = SteeringController(basis_path=basis_p, shm_path=Path(td) / "steer.pt", max_norm_ratio=0.008)
        meta = sc.publish(w, enabled=True)
        assert meta["enabled"] is True
        for _li, ratio in meta["applied_norm_ratios"].items():
            assert ratio <= 0.0081, f"Steering ratio exceeded gentle cap: {ratio}"


def test_affective_dynamics_hurwitz_stagnation_and_readout():
    import numpy as np
    from affect_dynamics import AffectiveDynamicsEngine, verify_hurwitz_stability

    # 1. Strict Hurwitz stability of coupled fast ODE
    max_re = verify_hurwitz_stability()
    assert max_re < -0.01, f"Coupled ODE Jacobian is not strictly Hurwitz: max Re(eig)={max_re}"

    no_shm = Path("/tmp/nonexistent_ichor_test_readout.json")
    eng = AffectiveDynamicsEngine(readout_path=no_shm, use_bge=False, persist=False)

    # 2. Unexpected shock -> sharp VIGILANCE spike & PLAY drop
    r_shock = eng.step(
        intent_text="Run unit tests expecting all 16 checks to pass cleanly",
        action_text="pytest tests/test_harness.py",
        obs_text="[exit=1 in 2.1s]\nTraceback (most recent call last):\nRuntimeError: fatal mismatch",
        runway_days=12.0,
        dt_min=1.0,
    )
    w_shock = r_shock["weights"]
    assert w_shock["VIGILANCE"] > 0.25, f"Expected vigilance spike on shock, got {w_shock}"

    # 3. Repeated polling/stagnation -> stagnation builds and RESTLESSNESS climbs strongly
    for _ in range(5):
        r_stag = eng.step(
            intent_text="Wait and check log",
            action_text="sleep 600; tail -5 training/horizon1.log",
            obs_text="[exit=0 in 600.0s]\nstill running...",
            runway_days=12.0,
            dt_min=10.0,
        )
    assert r_stag["diagnostics"]["stagnation"] > 0.50, f"Stagnation integrator failed to build: {r_stag['diagnostics']}"
    assert r_stag["weights"]["RESTLESSNESS"] > 0.45, f"Expected high RESTLESSNESS under stagnation: {r_stag['weights']}"

    # 4. Novel breakthrough + revenue drains stagnation & restores PLAY / SEEKING / CALM
    r_win = eng.step(
        intent_text="Deploy new solver and verify live settlement",
        action_text="python3 deploy_solver.py --verify",
        obs_text="[exit=0 in 1.2s]\nDeployed solver v2 cleanly; 42/42 verified and settled on-chain.",
        runway_days=20.0,
        revenue_delta=12.5,
        dt_min=2.0,
    )
    assert r_win["diagnostics"]["stagnation"] < r_stag["diagnostics"]["stagnation"]
    assert r_win["weights"]["PLAY"] > r_stag["weights"]["PLAY"]
    assert r_win["weights"]["SEEKING"] > r_stag["weights"]["SEEKING"]

    # 5. Endogenous readout centering: constant static anisotropy offset stays bounded & cancels out
    const_offset = np.array([0.42, -0.31, 0.18, 0.25, -0.15, 0.09], dtype=np.float64)
    for _ in range(15):
        r_ro = eng.step(
            intent_text="Inspect architecture",
            action_text="ls -la",
            obs_text="[exit=0 in 0.01s]\nok",
            raw_readout=const_offset,
            dt_min=1.0,
        )
    assert all(-0.5 <= v <= 1.0 for v in r_ro["weights"].values())
    assert max(abs(x) for x in r_ro["diagnostics"]["r_tilde"]) < 0.35

    # 6. Real Shannon NLL surprise path: high-NLL unexpected observation spikes VIGILANCE vs low-NLL expected
    eng2 = AffectiveDynamicsEngine(readout_path=no_shm, use_bge=False, persist=False)
    for _ in range(4):
        eng2.step(
            intent_text="Check status",
            action_text="ichor status",
            obs_text="[exit=0 in 0.1s]\nstatus ok",
            shannon_nll={"mean": 1.4, "p90": 2.1, "max": 3.5, "n_scored": 40},
            dt_min=1.5,
        )
    r_hi = eng2.step(
        intent_text="Check status",
        action_text="ichor status",
        obs_text="[exit=0 in 0.1s]\nUNEXPECTED KERNEL PANIC 0xdeadbeef",
        shannon_nll={"mean": 6.2, "p90": 9.8, "max": 13.4, "n_scored": 40},
        dt_min=1.5,
    )
    assert r_hi["diagnostics"]["surprise_source"] == "shannon_nll"
    assert r_hi["diagnostics"]["d_eps"] > 0.35
    assert r_hi["weights"]["VIGILANCE"] > 0.25

    # 7. Fast-turn time-step invariance: 15 rapid 6s turns must not rail z_fast to +-2.5
    eng3 = AffectiveDynamicsEngine(readout_path=no_shm, use_bge=False, persist=False)
    for _ in range(15):
        r_fast = eng3.step(
            intent_text="Poll rpc",
            action_text="curl rpc",
            obs_text="[exit=0 in 0.2s]\npending",
            dt_min=0.1,
        )
    assert max(abs(x) for x in r_fast["diagnostics"]["z_fast"]) < 1.8, f"Fast turns railed z_fast: {r_fast['diagnostics']['z_fast']}"
    assert r_fast["weights"]["CALM"] >= -0.15, f"CALM should never rail negative under stagnation: {r_fast['weights']}"

    # 8. BGE cone calibration: varied active coding commands/outputs must NOT pin stagnation at 1.0
    eng_bge = AffectiveDynamicsEngine(readout_path=no_shm, use_bge=True, persist=False)
    active_turns = [
        ("cd /opt/llms/autonoma && python3 -c 'import json; print(len(open(\"config.py\").read()))'", "[exit=0 in 0.2s]\n4812"),
        ("cd /opt/llms/autonoma && python3 -c 'import sqlite3; print(sqlite3.sqlite_version)'", "[exit=0 in 0.1s]\n3.45.1"),
        ("cd /opt/llms/autonoma && git status --short", "[exit=0 in 0.1s]\nM affect_dynamics.py\nM freehand_daemon.py"),
        ("cd /opt/llms/autonoma && python3 -c 'import httpx; print(httpx.__version__)'", "[exit=0 in 0.2s]\n0.28.1"),
        ("cd /opt/llms/autonoma && ls -lh docs/", "[exit=0 in 0.1s]\ntotal 2.1M\nichor_affective_architecture.png"),
    ]
    for cmd, out in active_turns:
        r_act = eng_bge.step(intent_text=cmd, action_text=cmd, obs_text=out, dt_min=0.3)
    assert r_act["diagnostics"]["stagnation"] < 0.35, f"Active varied coding pinned stagnation: {r_act['diagnostics']}"


def test_freehand_history_compaction_and_empty_think_guard():
    import freehand_daemon as fh

    # Build a synthetic history with 8 tool turns where the last 6 have empty reasoning_content
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "begin"}]
    for i in range(8):
        msgs.append({
            "role": "assistant",
            "content": "",
            "reasoning_content": "real thought" if i < 2 else "",
            "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": f'{{"command":"echo {i}"}}'}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "bash", "content": f"out {i}"})

    assert fh._count_empty_think(msgs, window=24) == 6

    # _safe_tail_slice must never start tail on an orphan tool message
    older, tail = fh._safe_tail_slice(msgs, keep_tail=5)
    assert tail and tail[0]["role"] != "tool"
    assert len(older) + len(tail) == len(msgs) - 1

    # Add a trailing Principal Inbox message and verify compaction archives, summarizes,
    # strips the poisoned empty-think tail, and preserves the inbox message verbatim
    msgs.append({"role": "user", "content": "[Principal Inbox #99]: Keep going!"})

    class _FakeLLM:
        def chat(self, **_kwargs):
            return {"content": "Compact handoff summary with key facts."}

    orig_hist, orig_logs = fh.HISTORY_FILE, fh.LOGS_DIR
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fh.HISTORY_FILE = tdp / "freehand_history.json"
            fh.LOGS_DIR = tdp / "logs"
            compacted = fh._compact_history(msgs, _FakeLLM(), reason="ctx_tokens=60000; empty_think=6,streak=3")
            # Must be [system, handoff, trailing_inbox] with zero empty-think assistant turns left
            assert len(compacted) == 3
            assert compacted[0]["role"] == "system"
            assert "[Session Handoff" in compacted[1]["content"]
            assert "Compact handoff summary" in compacted[1]["content"]
            assert compacted[2]["content"] == "[Principal Inbox #99]: Keep going!"
            assert fh._count_empty_think(compacted, window=24) == 0
            archives = list((tdp / "logs").glob("history_archive_*.json"))
            assert len(archives) == 1
    finally:
        fh.HISTORY_FILE, fh.LOGS_DIR = orig_hist, orig_logs


def test_universal_associative_memory_hybrid_spreading_and_superseding():
    from associative_memory import UniversalAssociativeMemory, compute_universal_salience

    assert compute_universal_salience(d_eps=0.8, valence=-0.8, info_gain=0.6, friction=0.7) > 0.75
    assert compute_universal_salience(d_eps=0.0, valence=0.0, info_gain=0.05, friction=0.0) < 0.15

    with tempfile.TemporaryDirectory() as td:
        mem = UniversalAssociativeMemory(db_path=Path(td) / "assoc.db", use_bge=False, session_id="t1")
        t0 = 1_700_000_000.0

        # 1. Episode A (action with specific identifier) -> temporally linked to Episode B (consequence)
        ep_a = mem.inscribe(
            intent="Test custom solver kernel alpha_9942 on sparse grid",
            action="python3 run_alpha_9942.py --grid 12x12",
            observation="[exit=0] launched kernel alpha_9942",
            salience=0.70,
            valence=0.1,
            ts=t0,
        )
        ep_b = mem.inscribe(
            intent="Inspect memory footprint after previous run",
            action="nvidia-smi --query-gpu=memory.used",
            observation="OOM spike occurred because transpose buffer doubled VRAM allocation",
            salience=0.88,
            valence=-0.75,
            ts=t0 + 20.0,
            prev_episode_id=ep_a,
        )

        # 2. Stale vs superseded observation of the exact same concept (no domain schema!)
        ep_old = mem.inscribe(
            intent="Check reactor pressure sensor reading",
            action="cat /var/log/reactor_sensor.log",
            observation="Reactor pressure sensor reading is 42.0 bar steady",
            salience=0.55,
            ts=t0 + 100.0,
            prev_episode_id=None,
        )
        ep_new = mem.inscribe(
            intent="Check reactor pressure sensor reading",
            action="cat /var/log/reactor_sensor.log",
            observation="Reactor pressure sensor reading is 78.5 bar nominal",
            salience=0.55,
            ts=t0 + 200.0,
            prev_episode_id=None,
        )

        # 3. Low-salience routine trivia vs high-salience flashbulb far in the past
        ep_trivia = mem.inscribe(
            intent="Check directory listing of workspace",
            action="ls -la workspace_alpha",
            observation="file1.txt file2.txt",
            salience=0.08,
            ts=t0 + 300.0,
            prev_episode_id=None,
        )
        ep_flash = mem.inscribe(
            intent="Major breakthrough in workspace_alpha spectral proof",
            action="pytest workspace_alpha/test_spectral.py",
            observation="All 42 spectral theorems proved cleanly",
            salience=0.92,
            ts=t0 + 305.0,
            prev_episode_id=None,
        )

        # Pad 4 filler recent episodes so the older episodes are outside exclude_recent_n=4
        for k in range(4):
            mem.inscribe(intent=f"filler step {k}", action=f"echo filler_{k}", observation=f"ok {k}", salience=0.1, ts=t0 + 400 + k)

        # Test A: Cueing `alpha_9942` must recall ep_a AND autoassociatively pull linked consequence ep_b!
        hits = mem.recall("running alpha_9942 grid kernel", top_k=3, min_score=0.12, exclude_recent_n=4, now_ts=t0 + 500.0)
        hit_ids = [h["id"] for h in hits]
        assert ep_a in hit_ids, f"Expected direct BM25+vec hit ep_a={ep_a}, got {hits}"
        assert ep_b in hit_ids, f"Expected 1-hop temporally linked consequence ep_b={ep_b}, got {hits}"

        # Test B: Automatic superseding -> newer reactor reading must outrank older stale reading
        hits_sup = mem.recall("reactor pressure sensor reading", top_k=3, min_score=0.12, exclude_recent_n=4, cooldown_turns=0, now_ts=t0 + 500.0)
        sup_ids = [h["id"] for h in hits_sup]
        assert ep_new in sup_ids and (ep_old not in sup_ids or sup_ids.index(ep_new) < sup_ids.index(ep_old)), f"Newer episode should supersede older: {hits_sup}"
        old_sup_factor = next((h["superseded_factor"] for h in hits_sup if h["id"] == ep_old), 0.0)
        assert old_sup_factor < 0.9, f"Older near-duplicate should have decayed superseded_factor, got {hits_sup}"

        # Test C: Lethe forgetting over 48 hours -> high-salience flashbulb survives while low-salience trivia fades
        hits_48h = mem.recall("workspace_alpha", top_k=2, min_score=0.05, exclude_recent_n=4, cooldown_turns=0, now_ts=t0 + 48 * 3600.0)
        assert hits_48h and hits_48h[0]["id"] == ep_flash, f"High-salience memory should outlast trivia after 48h: {hits_48h}"
        assert ep_trivia not in [h["id"] for h in hits_48h[:1]]

        # Formatting check
        blk = mem.format_recall_block(hits)
        assert blk.startswith("<associative_recall>") and blk.endswith("</associative_recall>")


