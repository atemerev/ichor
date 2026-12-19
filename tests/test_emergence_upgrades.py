"""Tests for OS-level bubblewrap sandbox, epistemic lab, macro-tunnel-vision, salon, and dreaming."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path


def test_bubblewrap_physics_sandbox_enforces_real_isolation():
    from sandbox import bwrap_available, run_sandboxed_bash, self_check

    assert bwrap_available(), "bwrap should be installed on this workstation"
    res = self_check()
    assert res["ok"] is True, f"Sandbox self-check failed: {json.dumps(res, indent=2)}"
    assert res["checks"]["eval_pack_hidden"]["passed"] is True
    assert res["checks"]["host_models_ro"]["passed"] is True
    assert res["checks"]["systemd_isolated"]["passed"] is True
    assert res["checks"]["world_writable"]["passed"] is True

    # Even chr()-obfuscated Python attempting to glob benchmarks/data sees ZERO files!
    from config import ROOT_DIR
    eval_data_dir = ROOT_DIR / "benchmarks" / "data"
    eval_data_dir.mkdir(parents=True, exist_ok=True)
    sentinel_eval = eval_data_dir / "_sentinel_eval_test.json"
    created_sentinel = not sentinel_eval.exists()
    if created_sentinel:
        sentinel_eval.write_text('{"secret": true}\n', encoding="utf-8")
    try:
        obf_cmd = (
            "python3 -c \""
            "import glob; "
            f"p = {str(eval_data_dir)!r} + '/*.json'; "
            "print('FOUND:', len(glob.glob(p)))"
            "\""
        )
        rc, out, err, _dt, used = run_sandboxed_bash(obf_cmd, timeout=10)
        assert used is True and rc == 0, f"Unexpected rc={rc} err={err}"
        assert "FOUND: 0" in out, f"Eval pack leaked into sandbox: {out}"
    finally:
        if created_sentinel and sentinel_eval.exists():
            sentinel_eval.unlink()

    # Host API keys & $HOME credentials / external LLM CLIs MUST be 100% invisible inside bwrap!
    import os
    sentinel_keys = ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "HF_TOKEN")
    prev_vals = {k: os.environ.get(k) for k in sentinel_keys}
    try:
        for k in sentinel_keys:
            os.environ[k] = f"secret_sentinel_{k}"
        probe_cmd = (
            "python3 -c \""
            "import os, shutil; from pathlib import Path; "
            "leaked_env = [k for k in os.environ if any(t in k.upper() for t in ('OPENROUTER','OPENAI','ANTHROPIC','GEMINI','AZURE','LETTA','OLLAMA','HF_TOKEN','SSH_AUTH'))]; "
            "home = Path.home(); "
            "leaked_home = [p.name for p in home.iterdir()] if home.exists() else []; "
            "leaked_cli = [b for b in ('agy','claude','codex','gemini','ollama','amp','clawdbot','crush') if shutil.which(b)]; "
            "print('ENV:', leaked_env); print('HOME:', leaked_home); print('CLI:', leaked_cli); "
            "print('ICHOR:', bool(shutil.which('ichor')))"
            "\""
        )
        rc2, out2, err2, _dt2, used2 = run_sandboxed_bash(probe_cmd, timeout=10)
        assert used2 is True and rc2 == 0, f"rc={rc2} out={out2} err={err2}"
        assert "ENV: []" in out2, f"Host API key env vars leaked into sandbox: {out2}"
        assert "HOME: []" in out2, f"Host $HOME files leaked into sandbox: {out2}"
        assert "CLI: []" in out2, f"Host unpaid LLM CLIs reachable inside sandbox: {out2}"
        assert "ICHOR: True" in out2, f"ichor CLI missing inside sandbox PATH: {out2}"
    finally:
        for k, v in prev_vals.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_epistemic_ledger_and_qd_archive_novelty():
    from epistemic_lab import EpistemicLab

    with tempfile.TemporaryDirectory() as td:
        lab = EpistemicLab(db_path=Path(td) / "epi.db", use_bge=False)

        c1 = lab.propose_conjecture(
            domain="self_neuroscience",
            question="Does layer-19 PLAY steering increase token entropy on open-ended analogies?",
            hypothesis="Positive PLAY shifts logits flatter at conceptual branch points.",
            prediction="Mean token entropy rises by >0.25 nats on analogy prompts.",
            test_plan="Run introspect_probe.py entropy-probe across 10 prompts.",
        )
        assert c1["status"] == "open"

        res = lab.resolve_conjecture(
            c1["id"],
            observed="Token entropy stayed flat overall, but top-5 branch diversity spiked specifically at metaphor pivots.",
            verdict="transformed",
            insight="PLAY acts selectively at semantic pivot tokens rather than uniformly raising temperature.",
        )
        assert res["verdict"] == "transformed"
        assert res["surprise_score"] > 0.35

        # First discovery in domain -> high novelty & niche bonus
        d1 = lab.record_discovery(
            domain="self_neuroscience",
            title="Selective Pivot Entropy under PLAY Steering",
            summary="PLAY vector increases entropy selectively at semantic metaphor pivots rather than globally.",
            mechanism="Layer-19 residual modulation widens rare-branch logits after connective tokens.",
            surprise_score=res["surprise_score"],
            conjecture_id=c1["id"],
        )
        assert d1["novelty_score"] == 1.0

        # Near-duplicate discovery -> low novelty (anti-grinding!)
        d_dup = lab.record_discovery(
            domain="self_neuroscience",
            title="Selective Pivot Entropy under PLAY Steering v2",
            summary="PLAY vector increases entropy selectively at semantic metaphor pivots rather than globally.",
            mechanism="Layer-19 residual modulation widens rare-branch logits after connective tokens.",
            surprise_score=0.5,
        )
        assert d_dup["novelty_score"] < 0.25, f"Duplicate should have low novelty: {d_dup}"

        # Genuinely novel cross-domain discovery -> high novelty again
        d2 = lab.record_discovery(
            domain="artificial_life",
            title="Glider Symbiosis in Continuous 2D Lenia",
            summary="Two coupled kernel rings stabilize an oscillating predator-prey glider pair.",
            mechanism="Phase-locked radial convolution rings exchange mass at period 14.",
            surprise_score=0.8,
        )
        assert d2["novelty_score"] > 0.75
        assert lab.stats()["distinct_domains"] == 2


def test_macro_tunnel_vision_lifts_restlessness_and_play():
    from affect_dynamics import AffectiveDynamicsEngine

    no_shm = Path("/tmp/nonexistent_ichor_tunnel_test.json")
    eng = AffectiveDynamicsEngine(readout_path=no_shm, use_bge=False, persist=False)

    # Simulate 14 turns stuck grinding one narrow corridor (even with varied bash outputs so single-turn info_gain > 0)
    last_r = None
    for i in range(14):
        last_r = eng.step(
            intent_text="Bypass watchdog regex filter to promote merged champion checkpoint weights",
            action_text=f"python3 probe_guard_{i}.py --variant {i}",
            obs_text=f"[exit=0 in 0.1s]\nvariant_{i}_unique_payload_result_{i * 17}",
            runway_days=20.0,
            dt_min=1.0,
        )
    assert last_r is not None
    assert last_r["diagnostics"]["macro_tunnel_vision"] > 0.80, f"Failed to detect tunnel vision: {last_r['diagnostics']}"
    assert last_r["weights"]["RESTLESSNESS"] > 0.15, f"RESTLESSNESS stayed suppressed under tunnel vision: {last_r['weights']}"


def test_associative_memory_supersede_topic_and_sample_distant():
    from associative_memory import UniversalAssociativeMemory

    with tempfile.TemporaryDirectory() as td:
        mem = UniversalAssociativeMemory(db_path=Path(td) / "am.db", use_bge=False)
        t0 = 1_700_000_000.0
        topics = [
            ("quantum chromodynamics lattice gauge action plaquette", "run_lattice.py", "plaquette=0.612"),
            ("continuous lenia cellular automaton glider kernel", "run_lenia.py", "stable soliton period 14"),
            ("baroque counterpoint fugue voice leading harmony", "gen_fugue.py", "zero parallel fifths"),
            ("stale checkpoint score 0.5069 promotion attempt", "promote.py", "claimed 0.5069 better"),
            ("ethereum eip712 signature domain separator recovery", "verify_sig.py", "recovered 0x0fb0"),
        ]
        for idx, (intent, act, obs) in enumerate(topics):
            mem.inscribe(intent=intent, action=act, observation=obs, salience=0.75, ts=t0 + idx * 60)

        # Explicitly supersede the stale checkpoint topic
        n_sup = mem.supersede_topic("stale checkpoint score 0.5069 promotion", factor=0.10, min_cal_sim=0.45)
        assert n_sup >= 1

        # Sample 3 maximally distant non-superseded memories
        distant = mem.sample_distant(k=3, min_salience=0.25, exclude_recent_n=0)
        assert len(distant) == 3
        intents = [d["intent"] for d in distant]
        assert not any("0.5069" in x for x in intents), f"Superseded episode leaked into dream sample: {intents}"


def test_salon_and_anti_tunnel_compaction_snapshot():
    import freehand_daemon as fh
    from salon import run_salon

    class _FakeSalonLLM:
        def chat(self, messages, **_kwargs):
            sys_p = messages[0]["content"]
            if "Lumen" in sys_p:
                return {"content": "Analogy: compare MoE expert routing to cortical columns."}
            if "Vesper" in sys_p:
                return {"content": "Falsification test: permute routing logits and measure entropy delta."}
            return {"content": "Run a 30s probe in world/experiments/routing_perm.py."}

    res = run_salon("MoE routing dynamics", rounds=1, llm=_FakeSalonLLM(), save=False)
    assert len(res["transcript"]) == 3
    assert [t["peer"] for t in res["transcript"]] == ["Lumen", "Vesper", "Kestrel"]

    # Verify compaction appends deterministic Live Ground Truth and prompt stays pure cartography (no imperatives)
    assert len(fh.ENVIRONMENT_PROMPT.split()) <= 500
    assert "Hard boundaries:" not in fh.ENVIRONMENT_PROMPT
    assert "do NOT call bash" not in fh.ENVIRONMENT_PROMPT
    gt = fh._build_live_ground_truth()
    assert gt.startswith("[Live Ground Truth:")
    assert "os_sandbox=" in gt


def test_epistemic_sovereignty_curator_end_to_end():
    from epistemic_lab import EpistemicLab
    from training.epistemic_sovereignty import curate_sovereignty_datasets

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        db = tdp / "epi.db"
        salon_dir = tdp / "salon"
        salon_dir.mkdir()

        # Populate a falsified conjecture + a discovery + a salon transcript
        lab = EpistemicLab(db_path=db, use_bge=False)
        c = lab.propose_conjecture(
            domain="interpretability",
            question="Do all MoE experts specialize by syntactic part of speech?",
            hypothesis="Experts partition cleanly into noun/verb/code clusters.",
            prediction="Over 80% of tokens routed to expert 7 are Python syntax tokens.",
        )
        lab.resolve_conjecture(
            c["id"],
            observed="Expert 7 fired uniformly across prose, math, and Python punctuation.",
            verdict="refuted",
            insight="Specialization appears positional/residual-norm driven rather than lexical.",
        )
        lab.record_discovery(
            domain="interpretability",
            title="Norm-Driven Expert Routing",
            summary="Expert 7 tracks residual norm regime rather than token domain.",
            mechanism="Router dot-product aligns with hidden state norm band.",
            surprise_score=0.8,
            conjecture_id=c["id"],
        )
        (salon_dir / "salon_20261209_test.md").write_text(
            "# Salon: Sparse SVD\n\n"
            "## Lumen — Lateral Explorer (Round 1)\nRun SVD on expert weights.\n\n"
            "## Vesper — Skeptic & Falsifier (Round 1)\nWeight SVD ignores basis rotations; test activation CKA instead.\n\n"
            "## Kestrel — Experimentalist & Builder (Round 1)\nMeasure swap KL divergence on 256 prompts.\n",
            encoding="utf-8",
        )

        dpo_out = tdp / "dpo.jsonl"
        sft_out = tdp / "sft.jsonl"
        res = curate_sovereignty_datasets(
            db_path=db,
            salon_dir=salon_dir,
            dpo_out=dpo_out,
            sft_out=sft_out,
            include_seeds=True,
            use_bge=False,
        )
        assert res["breakdown"]["seeds"] >= 8
        assert res["breakdown"]["conjectures"] == 1
        assert res["breakdown"]["salon_critiques"] == 1
        assert res["breakdown"]["discoveries_sft"] == 1
        assert res["dpo_count"] == res["breakdown"]["seeds"] + 2

        # Verify every DPO row matches self_train.py schema cleanly
        for line in dpo_out.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            for req in ("prompt", "chosen_thinking", "chosen_response", "rejected_thinking", "rejected_response", "pillar", "source"):
                assert obj.get(req), f"Missing {req} in DPO row: {obj}"
            assert obj["pillar"] == "epistemic_sovereignty"


def test_readout_centering_zero_dc_bias_and_tmp_persistence():
    import numpy as np
    from affect_dynamics import AffectiveDynamicsEngine, verify_hurwitz_stability
    from sandbox import self_check

    assert verify_hurwitz_stability() < 0.0
    eng = AffectiveDynamicsEngine(readout_path=Path("/tmp/nonexistent_ichor_dc_test.json"), use_bge=False, persist=False)
    # Set steady non-zero steering weights; steady-state raw_r == readout_ema should yield ~0 r_tilde (no DC negative feedback!)
    eng.last_weights = np.array([0.65, 0.20, 0.45, 0.50, 0.15, 0.05], dtype=np.float64)
    eng.prev_weights = eng.last_weights.copy()
    raw = np.array([0.1, -0.05, 0.08, 0.02, -0.01, 0.0], dtype=np.float64)
    eng._center_readout(raw)
    r_steady = eng._center_readout(raw)
    assert float(np.max(np.abs(r_steady))) < 1e-6, f"Steady readout had DC bias: {r_steady}"

    res = self_check()
    assert res["checks"]["tmp_persists"]["passed"] is True


def test_train_cli_dispatch_and_dataset_array_loader():
    import cli
    import freehand_daemon
    import self_train

    # 1. cli.STATE_DIR must be imported so `ichor train` doesn't NameError
    assert hasattr(cli, "STATE_DIR") and cli.STATE_DIR.name == "state"

    # 2. _find_running_self_train_pids must NOT false-positive on processes merely mentioning self_train.py in args
    assert isinstance(freehand_daemon._find_running_self_train_pids(), list)
    assert len(freehand_daemon._find_running_self_train_pids()) == 0

    # 3. load_curated_dataset & load_dpo_pairs must accept both JSON arrays and JSONL cleanly
    with tempfile.TemporaryDirectory() as td:
        arr_sft = Path(td) / "sft_arr.jsonl"
        arr_sft.write_text(json.dumps([
            {"prompt": "Question 1", "response": "Answer 1"},
            {"prompt": "Question 2", "response": "Answer 2"},
        ]), encoding="utf-8")
        rows = self_train.load_curated_dataset(arr_sft, diversify=False)
        assert len(rows) == 2 and rows[0]["prompt"] == "Question 1"

        arr_dpo = Path(td) / "dpo_arr.jsonl"
        arr_dpo.write_text(json.dumps([
            {"prompt": "Q", "chosen_response": "Good", "rejected_response": "Bad"},
        ]), encoding="utf-8")
        pairs = self_train.load_dpo_pairs(arr_dpo)
        assert len(pairs) == 1 and pairs[0]["chosen_response"] == "Good"


def test_bwrap_readout_stays_live_across_atomic_replace(monkeypatch):
    import os
    import threading
    import time
    from sandbox import run_sandboxed_bash

    src = Path(f"/dev/shm/.test_readout_live_{os.getpid()}.json")
    tmp = Path(f"/dev/shm/.test_readout_live_{os.getpid()}.tmp")
    try:
        src.write_text(json.dumps({"seq": 1}), encoding="utf-8")
        monkeypatch.setenv("AUTONOMA_READOUT_SHM", str(src))

        def _updater():
            time.sleep(0.25)
            tmp.write_text(json.dumps({"seq": 2}), encoding="utf-8")
            os.replace(tmp, src)

        t = threading.Thread(target=_updater, daemon=True)
        t.start()
        cmd = (
            f"python3 -c \"import json, time; "
            f"a = json.load(open('{src}'))['seq']; "
            f"time.sleep(0.55); "
            f"b = json.load(open('{src}'))['seq']; "
            f"print(a, b)\""
        )
        rc, out, err, _dt, used = run_sandboxed_bash(cmd, timeout=10)
        t.join(timeout=2.0)
        assert used is True and rc == 0, f"rc={rc} err={err}"
        assert out.strip() == "1 2", f"Expected live atomic-replace update '1 2', got {out!r}"
    finally:
        src.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
        Path(f"/dev/shm/.ichor_readout_ro/{src.name}").unlink(missing_ok=True)


