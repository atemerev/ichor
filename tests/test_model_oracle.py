"""Unit tests for Executable Out-of-Sample Forecasting Model Oracle & Anchor DPO Harvesting.

Covers:
  1. AST security sandbox rejects forbidden imports/builtins/dunders (`os`, `urllib`, `open`, `exec`, `__subclasses__`).
  2. Isolated subprocess runner rejects non-finite outputs, `sigma <= 0`, and enforces timeouts.
  3. Zero-leakage walk-forward gate: strictly enforces `ts_settle <= ts_open`, rejects losing models with 0 cr charged,
     accepts winning models without awarding backtest credits.
  4. Live unseen-future evaluation (`tick_live_model_evals`): opens eval at t0, settles at t1, pays recurring credits,
     awards +5.0 cr Stream Model Crown after 4 winning live evals (>= +0.05 nats), auto-retires losing models
     (`retired_poor`) after 6 losing evals (< -0.25 nats), and weights `PeerEvolution.compute_fitness()`.
  5. RPC server roundtrip for `/model/submit`, `/model/list`, `/model/inspect`, `/model/board`, `/model/retire`.
  6. Renamed-anchor DPO pair harvesting (`harvest_evolutionary_dpo_pairs` with `loser_name="talon"`, `loser_history_path=...`).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from evolutionary_lora import harvest_evolutionary_dpo_pairs
from model_oracle import (
    evaluate_model_walkforward,
    run_model_predict_batch,
    validate_model_code,
)
from peer_evolution import PeerEvolution
from reality_oracle import RealityOracle, get_or_create_mind_token, start_oracle_rpc_server


def _write_synthetic_archive(archive_dir: Path, *, stream: str = "crypto_vol", target: str = "btc:ret_bps", n: int = 30) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    # Deterministic mean-reverting series: realized_y = -0.6 * ((obs_t0 % 100) - 50) + small noise
    # Baseline predicts (0.0, 25.0); an informed model predicts the exact pattern with tight sigma=3.0.
    rows = []
    t0_base = 1_796_000_000.0
    for i in range(n):
        obs_t0 = 10000.0 + ((i * 17) % 100)
        signal = -0.6 * ((obs_t0 % 100.0) - 50.0)
        realized_y = round(signal + (0.5 if i % 2 == 0 else -0.5), 4)
        rows.append({
            "id": i + 1,
            "stream": stream,
            "target": target,
            "horizon_min": 15.0,
            "ts_open": t0_base + i * 1000.0,
            "ts_settle": t0_base + i * 1000.0 + 900.0,
            "obs_t0": obs_t0,
            "obs_t1": obs_t0 * (1.0 + realized_y / 10000.0),
            "realized_y": realized_y,
            "base_mu": 0.0,
            "base_sigma": 25.0,
        })
    p = archive_dir / "stream_settlements.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


GOOD_MODEL_CODE = """
import math

def predict(obs, history):
    # Verify zero-leakage: all history rows must have settled at or before obs['ts_open']
    t_open = float(obs.get('ts_open', 0.0))
    for h in history:
        if float(h.get('ts_settle', 0.0)) > t_open + 1e-6:
            raise RuntimeError("LEAKAGE DETECTED")
    x = float(obs['obs_t0'])
    mu = -0.6 * ((x % 100.0) - 50.0)
    return (mu, 3.0)
"""

BAD_MODEL_CODE = """
def predict(obs, history):
    return (500.0, 1.0)
"""

BASELINE_COPY_CODE = """
def predict(obs, history):
    return (float(obs['base_mu']), float(obs['base_sigma']))
"""


def test_ast_security_sandbox_blocks_unsafe_code() -> None:
    bad_samples = [
        "import os\ndef predict(obs, history): return (0.0, 1.0)",
        "from urllib import request\ndef predict(obs, history): return (0.0, 1.0)",
        "import socket\ndef predict(obs, history): return (0.0, 1.0)",
        "import subprocess\ndef predict(obs, history): return (0.0, 1.0)",
        "def predict(obs, history):\n    open('/etc/passwd')\n    return (0.0, 1.0)",
        "def predict(obs, history):\n    exec('1+1')\n    return (0.0, 1.0)",
        "def predict(obs, history):\n    x = ().__class__.__base__.__subclasses__()\n    return (0.0, 1.0)",
        "def helper(obs, history): return (0.0, 1.0)",  # missing predict()
    ]
    for code in bad_samples:
        ok, _err = validate_model_code(code)
        assert not ok, f"Should have rejected: {code!r}"

    ok, err = validate_model_code(GOOD_MODEL_CODE)
    assert ok, err


def test_isolated_runner_guards_outputs_and_timeout() -> None:
    nan_code = "import math\ndef predict(obs, history): return (math.nan, 1.0)"
    res_nan = run_model_predict_batch(nan_code, [{"obs": {"obs_t0": 1.0}, "history": []}])
    assert res_nan["ok"]
    assert not res_nan["results"][0]["ok"]

    zero_sig = "def predict(obs, history): return (0.0, 0.0)"
    res_sig = run_model_predict_batch(zero_sig, [{"obs": {"obs_t0": 1.0}, "history": []}])
    assert res_sig["ok"]
    assert not res_sig["results"][0]["ok"]

    hang_code = "def predict(obs, history):\n    while True:\n        pass"
    res_hang = run_model_predict_batch(hang_code, [{"obs": {"obs_t0": 1.0}, "history": []}], timeout_s=0.6)
    assert not res_hang["ok"]
    assert "timed out" in res_hang["error"].lower()


def test_walkforward_gate_zero_leakage_and_zero_credit_on_backtest(tmp_path: Path) -> None:
    arch = tmp_path / "archive"
    _write_synthetic_archive(arch, n=30)

    # Good model passes walk-forward with strictly past history (if leakage occurred, GOOD_MODEL_CODE raises)
    wf_good = evaluate_model_walkforward(GOOD_MODEL_CODE, stream="crypto_vol", archive_dir=arch)
    assert wf_good["ok"], wf_good
    assert wf_good["evaluated"] >= 5
    assert wf_good["mean_delta_nll"] > 1.0
    assert wf_good["errors"] == 0

    # Bad model fails walk-forward gate and charges 0 credits on submit
    ro = RealityOracle(db_path=tmp_path / "oracle.db", archive_dir=arch, commons_dir=tmp_path / "world" / "commons")
    ro.provision_mind("nova", credits=20.0)
    cr_before = ro.get_economy("nova")["credits"]

    rej = ro.submit_forecast_model(
        mind="nova",
        name="bad_m",
        stream="crypto_vol",
        code=BAD_MODEL_CODE,
        horizon_min=15.0,
    )
    assert not rej["ok"]
    assert "walk-forward" in rej["error"].lower()
    assert ro.get_economy("nova")["credits"] == cr_before

    # Good model passes gate, charges 1.0 cr registration stake, earns 0 cr from backtest
    sub = ro.submit_forecast_model(
        mind="nova",
        name="good_m",
        stream="crypto_vol",
        code=GOOD_MODEL_CODE,
        horizon_min=15.0,
        target_filter="btc",
        description="Mean reversion predictor",
    )
    assert sub["ok"], sub
    assert ro.get_economy("nova")["credits"] == pytest.approx(cr_before - 1.0, abs=1e-3)
    assert Path(sub["code_path"]).exists()


def test_live_future_model_eval_crowns_retire_and_fitness(tmp_path: Path) -> None:
    arch = tmp_path / "archive"
    _write_synthetic_archive(arch, n=30)
    ro = RealityOracle(db_path=tmp_path / "oracle.db", archive_dir=arch, commons_dir=tmp_path / "world" / "commons")
    ro.provision_mind("prism", credits=20.0)
    ro.provision_mind("mira", credits=20.0)

    # 1. Prism registers a genuinely skillful model; Mira registers a model that passes backtest on synthetic
    #    data but fails badly in live unseen future ticks (regime shift).
    sub_p = ro.submit_forecast_model(
        mind="prism",
        name="btc_mr",
        stream="crypto_vol",
        code=GOOD_MODEL_CODE,
        horizon_min=15.0,
        target_filter="btc",
    )
    assert sub_p["ok"], sub_p
    mid_p = int(sub_p["model_id"])

    # Mira's model predicts accurately on archive (obs_t0 in 10000..10100) but wildly wrong on live (>20000)
    regime_fail_code = """
def predict(obs, history):
    x = float(obs['obs_t0'])
    if x < 15000.0:
        return (-0.6 * ((x % 100.0) - 50.0), 3.0)
    return (300.0, 2.0)
"""
    sub_m = ro.submit_forecast_model(
        mind="mira",
        name="overfit_m",
        stream="crypto_vol",
        code=regime_fail_code,
        horizon_min=15.0,
        target_filter="btc",
    )
    assert sub_m["ok"], sub_m
    mid_m = int(sub_m["model_id"])

    t = 1_800_000_000.0
    crowns_seen = []
    # Run 6 live unseen-future cycles (each 15m horizon -> 900s)
    for cycle in range(6):
        # Live price at t0 (> 20000 so Mira's overfit branch triggers, Prism's general law still holds)
        obs_t0 = 20000.0 + ((cycle * 13 + 7) % 100)
        true_y_bps = -0.6 * ((obs_t0 % 100.0) - 50.0)
        obs_t1 = obs_t0 * (1.0 + true_y_bps / 10000.0)

        r_open = ro.tick_live_model_evals(now_ts=t, obs_overrides={("crypto_vol", "btc:ret_bps"): obs_t0})
        assert r_open["ok"]
        if cycle == 0:
            assert r_open["opened"] == 2

        t += 905.0  # horizon matures -> unseen future obs_t1 arrives!
        r_set = ro.tick_live_model_evals(now_ts=t, obs_overrides={("crypto_vol", "btc:ret_bps"): obs_t1})
        assert r_set["ok"]
        assert r_set["settled"] >= 1
        crowns_seen.extend(r_set.get("crowns_awarded") or [])
        t += 10.0

    # Prism must have claimed the Stream Model Crown (+5.0 cr) after >=4 winning live evals
    assert any(c["model_id"] == mid_p and c["mind"] == "prism" for c in crowns_seen), crowns_seen
    insp_p = ro.inspect_forecast_model(mid_p)
    assert insp_p["ok"]
    assert int(insp_p["model"]["is_crown"]) == 1
    assert int(insp_p["model"]["live_n"]) == 6
    assert float(insp_p["model"]["live_mean_nats"]) > 0.5
    assert float(insp_p["model"]["credits_earned"]) > 5.0

    # Mira's overfit model must be auto-retired (`retired_poor`) after 6 losing live evals
    insp_m = ro.inspect_forecast_model(mid_m)
    assert insp_m["ok"]
    assert insp_m["model"]["status"] == "retired_poor"

    # PeerEvolution.compute_fitness() must reward Prism's live model nats and crown
    evo = PeerEvolution(db_path=tmp_path / "evo.db", use_bge=False)
    evo.ensure_anchor_lineage()
    fit_p = evo.compute_fitness("prism", ro, alive_rows=[])
    assert fit_p["model_crowns"] == 1
    assert fit_p["model_nats"] > 3.0
    assert fit_p["raw_fitness"] > 15.0


def test_model_rpc_roundtrip(tmp_path: Path) -> None:
    arch = tmp_path / "archive"
    _write_synthetic_archive(arch, n=30)
    host_ro = RealityOracle(db_path=tmp_path / "oracle.db", archive_dir=arch, commons_dir=tmp_path / "world" / "commons")
    host_ro.provision_mind("cypher", credits=20.0)
    tok_file = tmp_path / "tokens.json"
    tok = get_or_create_mind_token("cypher", tokens_file=tok_file)
    srv, _thr = start_oracle_rpc_server(host_ro, host="127.0.0.1", port=0, tokens_file=tok_file)
    try:
        port = srv.server_address[1]
        cli_ro = RealityOracle(rpc_url=f"http://127.0.0.1:{port}", rpc_token=tok)

        sub = cli_ro.submit_forecast_model(
            mind="cypher",
            name="rpc_mod",
            stream="crypto_vol",
            code=GOOD_MODEL_CODE,
            horizon_min=15.0,
            target_filter="btc",
        )
        assert sub["ok"], sub
        mid = int(sub["model_id"])

        lst = cli_ro.list_forecast_models(mind="cypher")
        assert len(lst) == 1 and lst[0]["name"] == "rpc_mod"

        insp = cli_ro.inspect_forecast_model(mid)
        assert insp["ok"] and "def predict" in insp["code"]

        brd = cli_ro.model_leaderboard()
        assert any(r["mind"] == "cypher" for r in brd)

        ret = cli_ro.retire_forecast_model(mid, mind="cypher")
        assert ret["ok"] and ret["status"] == "retired_manual"
    finally:
        srv.shutdown()
        srv.server_close()


def test_harvest_dpo_pairs_for_renamed_anchor_history(tmp_path: Path) -> None:
    """Verify evolutionary DPO harvesting finds renamed anchor history (`talon` -> `freehand_history.json`)."""
    peers_dir = tmp_path / "peers"
    (peers_dir / "prism").mkdir(parents=True)

    win_hist = [
        {"role": "user", "content": "State snapshot A"},
        {
            "role": "assistant",
            "content": "Let me submit a backtested model.",
            "tool_calls": [
                {"function": {"name": "bash", "arguments": json.dumps({"command": "ichor model submit --stream crypto_vol --name m1 --file m.py"})}}
            ],
        },
        {"role": "tool", "content": '{"ok": true}'},
    ]
    lose_hist = [
        {"role": "user", "content": "State snapshot B"},
        {
            "role": "assistant",
            "content": "Let me sleep.",
            "tool_calls": [
                {"function": {"name": "bash", "arguments": json.dumps({"command": "sleep 60"})}}
            ],
        },
        {"role": "tool", "content": ""},
    ]
    (peers_dir / "prism" / "history.json").write_text(json.dumps(win_hist), encoding="utf-8")
    anchor_hp = tmp_path / "freehand_history.json"
    anchor_hp.write_text(json.dumps(lose_hist), encoding="utf-8")

    out_jsonl = tmp_path / "evo_dpo.jsonl"
    res = harvest_evolutionary_dpo_pairs(
        winner_name="prism",
        loser_name="talon",
        generation=3,
        peers_root=peers_dir,
        dataset_path=out_jsonl,
        archive_dir=tmp_path / "dpo_archive",
        loser_history_path=anchor_hp,
    )
    assert res["ok"], res
    assert res["added_pairs"] >= 1
    lines = [json.loads(l) for l in out_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert lines[0]["meta"]["loser"] == "talon"
    assert lines[0]["meta"]["winner"] == "prism"

    # Also verify self_train.load_dpo_pairs() parses evolutionary_lora's chosen/rejected schema
    from self_train import load_dpo_pairs

    loaded = load_dpo_pairs(out_jsonl)
    assert len(loaded) == len(lines)
    assert loaded[0]["chosen_response"] and loaded[0]["rejected_response"]


def test_poly_move_unit_confusion_guard(tmp_path: Path) -> None:
    ro = RealityOracle(db_path=tmp_path / "oracle.db", archive_dir=tmp_path / "arch")
    ro.provision_mind("quark", credits=20.0)
    bad = ro.open_stream_prediction(
        mind="quark",
        stream="poly_move",
        target="test-slug:mid_bps",
        mu=0.79,
        sigma=0.15,
        horizon_min=5.0,
        obs_t0=0.735,
    )
    assert not bad["ok"]
    assert "basis points" in bad["error"].lower()
    assert ro.get_economy("quark")["credits"] == pytest.approx(20.0, abs=1e-6)


def test_transfer_value_blocks_payment_to_dead_mind(tmp_path: Path) -> None:
    evo_db = tmp_path / "autonoma.db"
    evo = PeerEvolution(db_path=evo_db, use_bge=False)
    with evo._conn() as c:
        c.execute(
            """INSERT INTO peer_lineages
               (slot, mind_name, display, role, generation, parent_name, stance,
                temperature, presence_penalty, reasoning_effort, status, born_ts, died_ts, cause_of_death)
               VALUES (-1, 'helix', 'Helix', 'Anchor', 4, 'prism', 's', 0.7, 0.2, 'medium', 'dead', 1.0, 2.0, 'starvation')"""
        )
    ro = RealityOracle(db_path=tmp_path / "oracle.db", outbox_db_path=evo_db)
    ro.provision_mind("mira", credits=15.0)
    ro.provision_mind("helix", credits=0.0)
    res = ro.transfer_value(sender="mira", recipient="helix", amount=8.0, currency="cr")
    assert not res["ok"]
    assert "deceased" in res["error"].lower()
    assert ro.get_economy("mira")["credits"] == pytest.approx(15.0, abs=1e-6)
    assert ro.get_economy("helix")["credits"] == pytest.approx(0.0, abs=1e-6)
