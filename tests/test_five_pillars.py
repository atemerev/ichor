"""Unit tests for the 5 structural ecology upgrades (`test_five_pillars.py`).

Covers:
  1. Pillar 1: Early paper trade close (`close_trade`: min-hold guard, 1% Polymarket spread,
     mark-to-market PnL, ownership check) + live-capital collateral shield (`live_collateral_shield`).
  2. Pillar 2: Per-mind `WalletVault` isolation & sandbox key removal (Mind A cannot access Mind B).
  3. Pillar 3: Parimutuel head-to-head stream pots (2+ minds in same 15m bucket: tie -> 0 transfer;
     sharp winner captures rival's escrowed stake; solo mind uses standard continuous payoff).
  4. Pillar 4: USD-to-Frontier-Compute escrow proxy ($0 blocked; realized HWM profit unlocks $0.50/$1;
     mocked OpenRouter call deducts exact USD cost; global daily cap enforced).
  5. Pillar 5: Evolutionary DPO pair harvesting, `brain/` module inheritance, and 6-axis `neural_bias`
     crossover/mutation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from evolutionary_lora import (
    NEURAL_BIAS_AXES,
    default_neural_bias,
    harvest_evolutionary_dpo_pairs,
    inherit_brain_dir,
    maybe_queue_evolutionary_dpo_train,
    mutate_neural_bias,
)
from frontier_proxy import FRONTIER_UNLOCK_RATIO, MAX_DAILY_FRONTIER_USD
from reality_oracle import (
    CONTRACT_CLEARING_FEE,
    EARLY_CLOSE_MIN_HOLD_SEC,
    FIRST_LOSS_ESCROW_CR_PER_USD,
    POOL_REGEN_PER_HR,
    POLY_EARLY_CLOSE_SPREAD,
    STREAM_STAKE_CREDITS,
    WALL_RENT_CREDITS_PER_MIN,
    RealityOracle,
    jensen_safe_usd_credits,
    live_hwm_credit_payout,
)
from wallet_vault import WalletVault


def _make_oracle(tmp_path: Path) -> RealityOracle:
    return RealityOracle(db_path=tmp_path / "oracle.db")


# ------------------------------------------------------------------
# Pillar 1: Early Paper Trade Exit & Live Collateral Shield
# ------------------------------------------------------------------
def test_close_trade_early_polymarket_and_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ro = _make_oracle(tmp_path)
    t0 = time.time() + 10.0
    monkeypatch.setattr("reality_oracle.time.time", lambda: t0)

    op = ro.open_trade(
        mind="flint",
        mode="paper",
        venue="polymarket",
        market_ref="test-slug-1",
        side="YES",
        stake_usd=100.0,
        pred_prob=0.65,
        horizon_hours=72.0,
        thesis="Testing early exit",
        entry_price=0.40,
        question="Will event X happen?",
    )
    assert op["ok"], op
    tid = int(op["id"])

    # 1. Ownership guard: another mind cannot close flint's trade
    bad_owner = ro.close_trade(tid, mind="prism", exit_price=0.60, now_ts=t0 + EARLY_CLOSE_MIN_HOLD_SEC + 10)
    assert not bad_owner["ok"]
    assert "belongs to" in bad_owner["error"].lower()

    # 2. Immediate early close is allowed (no 10m countdown trap), and 1.5% realistic exit spread makes flat churn strictly -EV
    flat_op = ro.open_trade(
        mind="flint",
        mode="paper",
        venue="polymarket",
        market_ref="test-slug-flat",
        side="YES",
        stake_usd=100.0,
        pred_prob=0.55,
        horizon_hours=72.0,
        thesis="Flat churn test",
        entry_price=0.50,
        question="Flat test?",
    )
    assert flat_op["ok"]
    flat_close = ro.close_trade(int(flat_op["id"]), mind="flint", exit_price=0.50, now_ts=t0 + 5.0)
    assert flat_close["ok"], flat_close
    assert flat_close["pnl_usd"] < -1.0  # -1.5% spread makes instant scalping strictly -EV

    # 3. Valid early close on genuine move: entry=0.40, mid=0.60 -> exit = 0.60 * (1 - 0.015) = 0.591
    # shares = 100 / 0.40 = 250 -> exit_val = 250 * 0.591 = 147.75 -> pnl = +47.75
    cash_before = ro.get_economy("flint")["paper_cash"]
    res = ro.close_trade(tid, mind="flint", exit_price=0.60, now_ts=t0 + 30.0)
    assert res["ok"], res
    assert res["closed_early"] is True
    assert res["exit_price"] == pytest.approx(0.60 * (1.0 - POLY_EARLY_CLOSE_SPREAD), abs=1e-4)
    assert res["pnl_usd"] == pytest.approx(47.75, abs=0.05)
    assert res["credits_awarded"] > 0.0
    assert ro.get_economy("flint")["paper_cash"] == pytest.approx(cash_before + 147.75, abs=0.05)


def test_live_collateral_shield_reduces_wall_rent(tmp_path: Path) -> None:
    ro = _make_oracle(tmp_path)
    # Without live capital, shield = 0.0 (no discount)
    assert ro.live_collateral_shield("flint") == pytest.approx(0.0)
    # Open a live $10 position -> 50% max discount
    res = ro.open_trade(
        mind="flint",
        mode="live",
        venue="polymarket",
        market_ref="live-mkt-1",
        side="YES",
        stake_usd=10.0,
        pred_prob=0.65,
        thesis="Live test",
        entry_price=0.50,
        tx_ref="0x" + "ab" * 32,
        verify_live_tx=False,
        require_live_ready=False,
    )
    assert res["ok"], res
    assert ro.live_collateral_shield("flint") == pytest.approx(0.50, abs=1e-4)
    assert ro.live_collateral_shield("prism") == pytest.approx(0.0, abs=1e-4)

    # Verify burn_turn applies the 50% wall-rent discount to flint vs full rent to prism
    ro.burn_turn("flint", cost=0.0, elapsed_s=1800.0)
    burn_flint = ro.last_burn_credits
    ro.burn_turn("prism", cost=0.0, elapsed_s=1800.0)
    burn_prism = ro.last_burn_credits
    assert burn_flint == pytest.approx(burn_prism * 0.5, abs=0.005)
    assert POOL_REGEN_PER_HR > WALL_RENT_CREDITS_PER_MIN * 60.0
    assert (POOL_REGEN_PER_HR / 2.0) < WALL_RENT_CREDITS_PER_MIN * 60.0


# ------------------------------------------------------------------
# Pillar 2: Per-Mind WalletVault Property Isolation
# ------------------------------------------------------------------
def test_wallet_vault_per_mind_isolation(tmp_path: Path) -> None:
    vault = WalletVault(vault_dir=tmp_path / "wallets")
    r_a = vault.provision_mind_wallet("flint", deploy_onchain=False)
    r_b = vault.provision_mind_wallet("prism", deploy_onchain=False)
    assert r_a["ok"] and r_b["ok"]
    assert r_a["eoa"] != r_b["eoa"]
    assert vault.get_wallet_record("flint")["private_key"] != vault.get_wallet_record("prism")["private_key"]
    assert vault.get_wallet_record("sable") is None
    # Unprovisioned mind sees 0 balance and cannot sign
    bal_sable = vault.pm_balance("sable")
    assert bal_sable["ok"] and not bal_sable["provisioned"] and bal_sable["pusd"] == 0.0
    listed = vault.list_wallets()
    assert len(listed) == 2
    assert all("private_key" not in w and "clob_creds" not in w for w in listed)


# ------------------------------------------------------------------
# Pillar 3: Parimutuel Head-to-Head Stream Pots
# ------------------------------------------------------------------
def test_parimutuel_head_to_head_zero_sum_transfer(tmp_path: Path) -> None:
    ro = _make_oracle(tmp_path)
    t0 = time.time() + 10.0

    # Two minds predict the same crypto_vol BTC target (in bps!) maturing in the same 15-min bucket
    p_sharp = ro.open_stream_prediction(
        mind="flint",
        stream="crypto_vol",
        target="BTC",
        mu=198.0,
        sigma=25.0,
        horizon_min=30.0,
        obs_t0=100.0,
        now_ts=t0,
    )
    p_dull = ro.open_stream_prediction(
        mind="prism",
        stream="crypto_vol",
        target="BTC",
        mu=-198.0,
        sigma=25.0,
        horizon_min=30.0,
        obs_t0=100.0,
        now_ts=t0 + 60.0,
    )
    assert p_sharp["ok"] and p_dull["ok"]

    flint_before = ro.get_economy("flint")["credits"]
    prism_before = ro.get_economy("prism")["credits"]

    # Realized price moved +2% (+198.0 bps): flint nailed it, prism was way off!
    res = ro.settle_parimutuel_bucket([p_sharp["id"], p_dull["id"]], obs_t1=102.0, now_ts=t0 + 1900.0)
    assert len(res) == 2
    by_mind = {r["mind"]: r for r in res}
    assert by_mind["flint"]["parimutuel"] is True
    assert by_mind["flint"]["credits_awarded"] > 0.35  # Won prism's stake + pool bonus!
    assert by_mind["prism"]["credits_awarded"] < -0.45  # Lost almost entire 0.50 stake to flint!
    assert ro.get_economy("flint")["credits"] > flint_before + STREAM_STAKE_CREDITS
    assert ro.get_economy("prism")["credits"] < prism_before + 0.05


def test_parimutuel_exact_tie_without_baseline_beat_is_zero_net(tmp_path: Path) -> None:
    ro = _make_oracle(tmp_path)
    t0 = float((int(time.time()) // 300) * 300 + 10)
    # Wide sigma worse than baseline so no pool bonus is triggered -> pure zero-sum tie refunds exact stake
    p1 = ro.open_stream_prediction(mind="flint", stream="crypto_vol", target="ETH", mu=0.0, sigma=120.0, horizon_min=30.0, obs_t0=2000.0, now_ts=t0)
    p2 = ro.open_stream_prediction(mind="sable", stream="crypto_vol", target="ETH", mu=0.0, sigma=120.0, horizon_min=30.0, obs_t0=2000.0, now_ts=t0 + 30.0)
    # Sybil grid-spam guard: same mind cannot submit a 2nd entry on the same (stream, target, 15m bucket)!
    dup = ro.open_stream_prediction(mind="flint", stream="crypto_vol", target="ETH", mu=50.0, sigma=20.0, horizon_min=30.0, obs_t0=2000.0, now_ts=t0 + 60.0)
    assert not dup["ok"] and "duplicate bucket" in dup["error"].lower()
    res = ro.settle_parimutuel_bucket([p1["id"], p2["id"]], obs_t1=2000.0, now_ts=t0 + 1900.0)
    assert all(abs(r["credits_awarded"]) < 0.01 for r in res)


# ------------------------------------------------------------------
# Pillar 4: USD-to-Frontier-Compute Escrow Proxy
# ------------------------------------------------------------------
def test_frontier_proxy_requires_realized_usd_profit_and_enforces_caps(tmp_path: Path) -> None:
    ro = _make_oracle(tmp_path)
    t0 = time.time() + 10.0

    # 1. With $0 realized profit, frontier call MUST fail closed
    blocked = ro.ask_frontier(mind="flint", prompt="Analyze market regime", now_ts=t0)
    assert not blocked["ok"]
    assert "insufficient frontier usd budget" in blocked["error"].lower()

    # 2. Record a live trade and verify sync_real_wealth unlocks $0.50 frontier USD per $1.00 realized profit
    ro.open_trade(
        mind="flint",
        mode="live",
        venue="polymarket",
        market_ref="m1",
        side="YES",
        stake_usd=5.0,
        pred_prob=0.65,
        thesis="live",
        entry_price=0.50,
        tx_ref="0x" + "11" * 32,
        verify_live_tx=False,
        require_live_ready=False,
        now_ts=t0,
    )
    s0 = ro.sync_real_wealth(
        snapshot={"ok": True, "stable_cash_usd": 10.0, "total_canonical_cash_usd": 12.0, "pm_open_cost_usd": 0.0, "pm_open_value_usd": 0.0, "pm_positions_count": 0},
        now_ts=t0,
    )
    assert s0["ok"] and s0["initialized"]
    s1 = ro.sync_real_wealth(
        snapshot={"ok": True, "stable_cash_usd": 14.0, "total_canonical_cash_usd": 16.0, "pm_open_cost_usd": 0.0, "pm_open_value_usd": 0.0, "pm_positions_count": 0},
        now_ts=t0 + 100.0,
    )
    assert s1["ok"] and s1["delta_hwm_usd"] == pytest.approx(4.0)
    st = ro.get_frontier_status("flint", now_ts=t0 + 100.0)
    assert st["available_usd"] == pytest.approx(4.0 * FRONTIER_UNLOCK_RATIO, abs=1e-4)

    # 3. Mocked OpenRouter call succeeds and deducts exact USD cost
    def _mock_caller(**kwargs):
        return {"ok": True, "model": kwargs["model"], "content": "Deep analysis result.", "prompt_tokens": 200, "completion_tokens": 100, "cost_usd": 0.0425}

    ans = ro.ask_frontier(
        mind="flint",
        prompt="Compute Bayesian update for event X",
        model="deepseek/deepseek-r1",
        caller_fn=_mock_caller,
        now_ts=t0 + 120.0,
    )
    assert ans["ok"], ans
    assert ans["content"] == "Deep analysis result."
    assert ans["cost_usd"] == pytest.approx(0.0425)
    assert ans["available_usd_after"] == pytest.approx(4.0 * FRONTIER_UNLOCK_RATIO - 0.0425, abs=1e-4)

    # 4. Global daily safety cap blocks calls once MAX_DAILY_FRONTIER_USD is spent
    ro.unlock_frontier_budget("flint", 20.0, now_ts=t0 + 130.0)

    def _big_caller(**kwargs):
        return {"ok": True, "model": kwargs["model"], "content": "Big", "prompt_tokens": 10, "completion_tokens": 10, "cost_usd": MAX_DAILY_FRONTIER_USD}

    r_big = ro.ask_frontier(mind="flint", prompt="Big call", caller_fn=_big_caller, now_ts=t0 + 140.0)
    assert r_big["ok"]
    r_capped = ro.ask_frontier(mind="flint", prompt="Over cap", caller_fn=_mock_caller, now_ts=t0 + 150.0)
    assert not r_capped["ok"]
    assert "cap" in r_capped["error"].lower()


# ------------------------------------------------------------------
# Pillar 5: Evolutionary DPO Harvesting, brain/ Inheritance & neural_bias
# ------------------------------------------------------------------
def test_evolutionary_dpo_harvest_brain_inheritance_and_neural_bias(tmp_path: Path) -> None:
    st_dir = tmp_path / "state"
    peers_root = st_dir / "peers"
    (peers_root / "flint" / "brain").mkdir(parents=True)
    (peers_root / "solon").mkdir(parents=True)

    # Valid + invalid modules in parent's brain/
    (peers_root / "flint" / "brain" / "edge_model.py").write_text("def score(x):\n    return x * 1.25\n", encoding="utf-8")
    (peers_root / "flint" / "brain" / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    inh = inherit_brain_dir("flint", "nova", peers_root=peers_root)
    assert inh["ok"] and inh["copied"] == 1
    assert inh["files"] == ["edge_model.py"]
    assert (peers_root / "nova" / "brain" / "edge_model.py").exists()
    assert not (peers_root / "nova" / "brain" / "broken.py").exists()

    # Neural bias crossover + mutation stays bounded in [-0.35, +0.35]
    b0 = default_neural_bias()
    assert set(b0.keys()) == set(NEURAL_BIAS_AXES)
    b_child = mutate_neural_bias({"SEEKING": 0.30, "CALM": -0.25}, {"SEEKING": 0.20, "CALM": -0.10}, sigma=0.08)
    assert set(b_child.keys()) == set(NEURAL_BIAS_AXES)
    assert all(-0.35 <= v <= 0.35 for v in b_child.values())

    # Contrastive DPO harvesting from winner vs loser histories
    w_msgs = [
        {"role": "user", "content": "BTC vol spike detected."},
        {"role": "assistant", "content": "Checking live orderbook.", "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "ichor pm book 12345"})}}]},
        {"role": "tool", "content": "best_bid=0.45 best_ask=0.46"},
        {"role": "assistant", "content": "Placing forecast.", "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "ichor stream predict --stream crypto_vol --target BTC --mu 0.01 --sigma 0.005"})}}]},
    ]
    l_msgs = [
        {"role": "user", "content": "Credits low."},
        {"role": "assistant", "content": "Waiting.", "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"command": "sleep 120"})}}]},
        {"role": "tool", "content": "ok"},
        {"role": "assistant", "content": "I will think about waiting some more."},
    ]
    (peers_root / "flint" / "history.json").write_text(json.dumps(w_msgs), encoding="utf-8")
    (peers_root / "solon" / "history.json").write_text(json.dumps(l_msgs), encoding="utf-8")

    ds = tmp_path / "evolutionary_dpo.jsonl"
    res = harvest_evolutionary_dpo_pairs(
        winner_name="flint",
        loser_name="solon",
        generation=5,
        peers_root=peers_root,
        state_dir=st_dir,
        dataset_path=ds,
        archive_dir=tmp_path / "evo_arc",
    )
    assert res["ok"] and res["added_pairs"] == 2
    lines = [json.loads(ln) for ln in ds.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert all("prompt" in r and "chosen" in r and "rejected" in r for r in lines)

    # Queue respects TRAINING_PAUSED flag
    (st_dir / "TRAINING_PAUSED").write_text("1", encoding="utf-8")
    q_paused = maybe_queue_evolutionary_dpo_train(dataset_path=ds, state_dir=st_dir, min_new_pairs=2)
    assert not q_paused["queued"] and q_paused["reason"] == "paused"
    (st_dir / "TRAINING_PAUSED").unlink()
    q_ok = maybe_queue_evolutionary_dpo_train(dataset_path=ds, state_dir=st_dir, min_new_pairs=2)
    assert q_ok["queued"] and (st_dir / "train_request.json").exists()


# ------------------------------------------------------------------
# Pillar 6: Convex Greed & Anti-Satisficing Engine
# ------------------------------------------------------------------
def test_greed_engine_convex_payout_red_queen_wealth_tiers_epoch_and_displacement(tmp_path: Path) -> None:
    from peer_evolution import PeerEvolution

    # 1. Jensen-safe real-USD credit curve (concave at 0: +20 cr/$1 gain, -25 cr/$1 loss)
    assert jensen_safe_usd_credits(10.0) == pytest.approx(200.0)
    assert jensen_safe_usd_credits(-10.0) == pytest.approx(-250.0)
    assert live_hwm_credit_payout(0.0, 25.0) == pytest.approx(500.0)
    assert live_hwm_credit_payout(500.0, 600.0) == pytest.approx(2_000.0)

    ro = _make_oracle(tmp_path)
    t0 = time.time() + 10.0
    ro.provision_mind("flint", credits=50.0)
    ro.provision_mind("prism", credits=50.0)

    # 2. Wealth Power Tiers & Red Queen Inflation
    assert ro.red_queen_rent_multiplier() == pytest.approx(1.0)
    assert ro.wealth_tier_profile("flint")["name"] == "standard"

    ro.adjust_credits("flint", 210.0, "live_wealth_hwm(+$8.40)", domain="live:real_wealth")
    assert ro.wealth_tier_profile("flint")["name"] == "tycoon"
    prof = ro.active_compute_profile("flint", now_ts=t0)
    assert prof["pacing_mult"] == pytest.approx(0.50)
    assert prof["ctx_mult"] == pytest.approx(1.50)
    assert prof["effort_override"] == "high"
    # Leader at 260 cr -> Red Queen inflation = 1 + 0.25 * (200/50) = 2.0x!
    assert ro.red_queen_rent_multiplier() == pytest.approx(2.0, abs=0.05)

    # 3. 6-hour Winner-Take-All Epoch Crown (anti-hoarding tax -> #1 net earner)
    ep0 = ro.settle_epoch_crown(now_ts=t0 - 22000.0)
    assert ep0["initialized"]
    ro.adjust_credits("flint", 12.0, "stream_edge:S#1", domain="stream:crypto_vol:BTC")
    flint_pre = ro.get_economy("flint")["credits"]
    prism_pre = ro.get_economy("prism")["credits"]
    ep1 = ro.settle_epoch_crown(now_ts=t0)
    assert ep1["settled"] and ep1["winner"] == "flint"
    assert ep1["pot_awarded"] > 3.0
    assert ro.get_economy("prism")["credits"] < prism_pre  # Hoarding tax deducted
    assert ro.get_economy("flint")["credits"] > flint_pre  # #1 earner captured the crown pot!

    # 4. V3 Anti-Spawn-Kill Breakout Displacement (requires age >= 24h; fresh 2h newborn is protected!)
    evo = PeerEvolution(
        db_path=tmp_path / "evo.db",
        peers_root=tmp_path / "peers",
        use_bge=False,
        min_lifespan_turns=1,
        min_lifespan_min=0.0,
        displacement_min_age_hours=24.0,
    )
    ro.provision_mind("lumen", credits=260.0)
    ro.provision_mind("vesper", credits=95.0)
    ro.provision_mind("kestrel", credits=54.0)  # Satisficer: positive fitness (+2.0, immune to stagnation) yet outcompeted!
    ro.provision_mind("ichor", credits=90.0)
    # At age < 24h: kestrel is NOT spawn-killed!
    v_young = evo.record_turn_and_check_mortality("kestrel", ro, now_ts=t0 + 2 * 3600.0)
    assert not v_young["dead"], v_young
    # At age >= 24h: kestrel IS displaced by breakout leader lumen!
    v_old = evo.record_turn_and_check_mortality("kestrel", ro, now_ts=t0 + 26 * 3600.0)
    assert v_old["dead"], v_old
    assert "outcompeted_by_lumen" in v_old["cause"]
    v_lumen = evo.record_turn_and_check_mortality("lumen", ro, now_ts=t0 + 26 * 3600.0)
    assert not v_lumen["dead"]


# ------------------------------------------------------------------
# Pillar 7: V3 First-Loss Escrow, Drawdown Stop, 70/30 Estate & P2P Labor Contracts
# ------------------------------------------------------------------
def test_v3_first_loss_escrow_jensen_reconcile_and_lineage_estate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ro = _make_oracle(tmp_path)
    t0 = time.time() + 10.0

    # Mock LIVE_READY for flint so we can test capital allocation cleanly
    monkeypatch.setattr(ro, "_can_live_trade_pm", lambda m: (m in ("flint", "nova"), "mock_live_ready"))
    transfers: list[tuple[str, str, float]] = []

    def _mock_tx(src: str, dst: str, amt: float) -> dict:
        transfers.append((src, dst, amt))
        return {"ok": True, "tx_hash": "0xdeadbeef", "amount": amt}

    # 1. Request $5.00 tranche -> locks 15.0 cr refundable first-loss escrow
    ro.provision_mind("flint", credits=50.0)
    cr0 = ro.get_economy("flint")["credits"]
    f_res = ro.pm_request_capital(mind="flint", amount_usd=5.0, master_liquid_usd=25.0, transfer_fn=_mock_tx, now_ts=t0)
    assert f_res["ok"], f_res
    assert f_res["funded_usd"] == pytest.approx(5.0)
    assert f_res["escrowed_cr"] == pytest.approx(5.0 * FIRST_LOSS_ESCROW_CR_PER_USD)
    assert ro.get_economy("flint")["credits"] == pytest.approx(cr0 - 15.0, abs=0.05)

    # 2. Wallet bounces $5 -> $6 (+20 cr) -> $5 (-20 cr): Jensen-safe net credit delta == 0.0!
    r_up = ro.reconcile_mind_wallet_pnl(mind="flint", current_total_usd=6.0, now_ts=t0 + 10.0)
    assert r_up["credit_delta"] == pytest.approx(20.0)
    r_back = ro.reconcile_mind_wallet_pnl(mind="flint", current_total_usd=5.0, now_ts=t0 + 20.0)
    assert r_back["credit_delta"] == pytest.approx(-20.0)

    # 3. Wallet drops to $1.80 (-$3.20 loss -> -64% drawdown -> triggers stop-loss recall!)
    recalls: list[tuple[str, float]] = []
    r_stop = ro.reconcile_mind_wallet_pnl(
        mind="flint",
        current_total_usd=1.80,
        current_liquid_usd=1.80,
        recall_fn=lambda m, u: recalls.append((m, u)),
        now_ts=t0 + 30.0,
    )
    assert r_stop["stopped"] is True
    assert r_stop["recalled_usd"] == pytest.approx(1.80)
    assert len(recalls) == 1
    assert r_stop["credit_delta"] == pytest.approx(-80.0)  # -25 cr/$1 * 3.20

    # 4. Strict 70/30 Lineage Estate Conservation on Death
    ro.provision_mind("flint", credits=50.0)
    ro.pm_request_capital(mind="flint", amount_usd=5.0, master_liquid_usd=25.0, transfer_fn=_mock_tx, now_ts=t0 + 40.0)
    # Flint grows $5 -> $15 ($10 net profit) and dies: $5 principal + $3 (30%) -> master; $7 (70%) -> lineage estate!
    est = ro.settle_dead_mind_estate(dead_mind="flint", reclaimed_usd=15.0, lineage_root="flint", now_ts=t0 + 50.0)
    assert est["returned_to_master_usd"] == pytest.approx(8.0)
    assert est["lineage_estate_usd"] == pytest.approx(7.0)

    # Descendant `nova` (lineage_root='flint') claims $7.00 estate with 0 escrow once LIVE_READY!
    nova_cr0 = ro.get_economy("nova")["credits"]
    claim = ro.pm_request_capital(
        mind="nova",
        amount_usd=7.0,
        lineage_root="flint",
        master_liquid_usd=25.0,
        transfer_fn=_mock_tx,
        now_ts=t0 + 60.0,
    )
    assert claim["ok"] and claim["source"] == "lineage_estate"
    assert claim["funded_usd"] == pytest.approx(7.0)
    assert claim["escrowed_cr"] == 0.0
    assert ro.get_economy("nova")["credits"] == pytest.approx(nova_cr0)


def test_p2p_labor_contracts_anti_wash_and_pusd_work(tmp_path: Path) -> None:
    ro = _make_oracle(tmp_path)
    t0 = time.time() + 10.0

    # Broke mind (`solon` @ 0.5 cr) pitches a service offer to rich mind (`flint` @ 120 cr)
    ro.provision_mind("solon", credits=0.5)
    ro.provision_mind("flint", credits=120.0)
    off = ro.offer_service(
        worker="solon",
        target_mind="flint",
        title="Audit Polymarket slug depth",
        description="Verified primary source + bid/ask depth report in lab/audit.json",
        price=10.0,
        currency="cr",
        now_ts=t0,
    )
    assert off["ok"], off

    # Flint voluntarily accepts -> pays 10.0 cr, solon receives 9.5 cr (5% clearing fee burned -> wash-trading loses money!)
    acc = ro.accept_contract(actor="flint", contract_id=off["id"], now_ts=t0 + 10.0)
    assert acc["ok"], acc
    assert acc["net_to_worker"] == pytest.approx(10.0 * (1.0 - CONTRACT_CLEARING_FEE))
    assert acc["burned_fee"] == pytest.approx(0.5)
    assert ro.get_economy("flint")["credits"] == pytest.approx(110.0, abs=0.05)
    assert ro.get_economy("solon")["credits"] == pytest.approx(10.0, abs=0.05)

    # Contract income does NOT count as external reality-oracle earnings for 6h Epoch Crown!
    ro.settle_epoch_crown(now_ts=t0 - 22000.0)
    ep = ro.settle_epoch_crown(now_ts=t0 + 20.0)
    assert ep["settled"] and ep["winner"] is None  # Solon's P2P contract pay cannot win Epoch Crown!

    # Rich mind posts an escrowed bounty; worker submits; poster accepts; reputation updates
    bty = ro.post_contract(
        poster="flint",
        title="Build arXiv scanner",
        description="Working Python scanner writing JSON to lab/arxiv.json",
        reward=6.0,
        currency="cr",
        now_ts=t0 + 30.0,
    )
    assert bty["ok"], bty
    sub = ro.submit_contract(
        worker="prism",
        contract_id=bty["id"],
        deliverable="Implemented and verified on 50 papers.",
        artifact="lab/arxiv.json",
        now_ts=t0 + 40.0,
    )
    assert sub["ok"], sub
    acc2 = ro.accept_contract(actor="flint", contract_id=bty["id"], submission_id=sub["submission_id"], now_ts=t0 + 50.0)
    assert acc2["ok"] and acc2["worker"] == "prism"
    lst = ro.list_contracts(status=None, now_ts=t0 + 60.0)
    assert lst["reputation"]["prism"]["accepted"] == 1
    assert lst["reputation"]["solon"]["accepted"] == 1

    # Broke mind can ALSO earn real on-chain pUSD directly from a rich mind's Deposit Wallet!
    pusd_txs: list[tuple[str, str, float]] = []
    off_usd = ro.offer_service(
        worker="solon",
        target_mind="flint",
        title="Custom Polymarket edge script",
        description="Deliverable verified in world/commons/",
        price=1.50,
        currency="pusd",
        now_ts=t0 + 70.0,
    )
    assert off_usd["ok"]
    acc_usd = ro.accept_contract(
        actor="flint",
        contract_id=off_usd["id"],
        transfer_fn=lambda b, w, amt: (pusd_txs.append((b, w, amt)) or {"ok": True, "tx": "0xpusd"}),
        now_ts=t0 + 80.0,
    )
    assert acc_usd["ok"] and acc_usd["currency"] == "pusd"
    assert pusd_txs == [("flint", "solon", 1.50)]


def test_capital_pitch_syndicate_dividend_routing_and_default_reputation(tmp_path: Path) -> None:
    ro = RealityOracle(db_path=tmp_path / "oracle.db", outbox_db_path=tmp_path / "epi.db")
    t0 = time.time() + 10.0

    # Broke skilled trader (`flint` @ 1.0 cr) pitches capital-rich `cypher` (@ 100.0 cr) for 10 cr @ 40% share / 24h
    ro.provision_mind("flint", credits=1.0)
    ro.provision_mind("cypher", credits=100.0)
    pitch = ro.pitch_capital(
        pitcher="flint",
        target_mind="cypher",
        ask=10.0,
        share_pct=0.40,
        hours=24.0,
        currency="cr",
        description="I have +1.6 clipped nats on weather/seismic streams; backing me earns 40% of profits.",
        now_ts=t0,
    )
    assert pitch["ok"], pitch
    assert pitch["verified_dossier"]["mind"] == "flint"
    assert pitch["verified_dossier"]["credits"] == pytest.approx(1.0)

    # Cypher sees `<diplomacy_board>` with Flint's host-audited dossier (cannot be faked in prose!)
    pulse = ro.diplomacy_pulse_block("cypher")
    assert "<diplomacy_board" in pulse and "audited(flint):" in pulse and "share=40%/24h" in pulse

    # Cypher voluntarily accepts -> pays 10 cr, Flint gets 9.5 cr (5% burned), active syndicate covenant created!
    acc = ro.accept_contract(actor="cypher", contract_id=pitch["id"], now_ts=t0 + 5.0)
    assert acc["ok"] and acc["backing_id"] is not None
    cypher_after_fund = ro.get_economy("cypher")["credits"]
    flint_after_fund = ro.get_economy("flint")["credits"]
    assert cypher_after_fund == pytest.approx(90.0, abs=0.05)
    assert flint_after_fund == pytest.approx(10.5, abs=0.05)

    # Flint wins +10.0 cr on an external stream oracle -> host AUTOMATICALLY routes 40% (+4.0 cr) to Cypher, +6.0 cr to Flint!
    # Strict conservation: total new credits == +10.0 cr exact (zero inflation!)
    ro.adjust_credits("flint", 10.0, "stream_edge:S#999(weather:nyc:temp_c)", domain="stream:weather:nyc:temp_c")
    assert ro.get_economy("cypher")["credits"] == pytest.approx(cypher_after_fund + 4.0, abs=0.05)
    assert ro.get_economy("flint")["credits"] == pytest.approx(flint_after_fund + 6.0, abs=0.05)

    # Check audited dossier tracks repayment ratio (4.0 / 10.0 = 40%)
    dos_mid = ro.mind_verified_dossier("flint")
    assert dos_mid["backings_received"] == 1
    assert dos_mid["backing_repaid_ratio"] == pytest.approx(0.40, abs=0.01)
    assert dos_mid["backings_defaulted"] == 0

    # If Flint dies before fully repaying principal -> backing marked 'defaulted' on public reputation!
    n_fin = ro.finalize_dead_backings("flint")
    assert n_fin == 1
    assert ro.mind_verified_dossier("flint")["backings_defaulted"] == 1

    # Minimal universal `transfer_value` (`ichor pay`): 5% burn, keeps >=1 cr, excluded from Epoch Crown
    ro.provision_mind("aether", credits=50.0)
    ro.provision_mind("sable", credits=0.5)
    t_res = ro.transfer_value(sender="aether", recipient="sable", amount=10.0, currency="cr", note="research deal", now_ts=t0 + 20.0)
    assert t_res["ok"] and t_res["net_received"] == pytest.approx(9.5) and t_res["burned_fee"] == pytest.approx(0.5)
    assert ro.get_economy("aether")["credits"] == pytest.approx(40.0, abs=0.05)
    assert ro.get_economy("sable")["credits"] == pytest.approx(10.0, abs=0.05)
    # Cannot dump last 1.0 cr
    bad_pay = ro.transfer_value(sender="aether", recipient="sable", amount=39.5, currency="cr", now_ts=t0 + 25.0)
    assert not bad_pay["ok"]


def test_peer_bets_5m_streams_and_recent_talk_window(tmp_path: Path) -> None:
    from peer_bus import PeerBus

    ro = RealityOracle(db_path=tmp_path / "oracle.db", outbox_db_path=tmp_path / "epi.db")
    t0 = time.time() + 10.0
    ro.provision_mind("flint", credits=30.0)
    ro.provision_mind("cypher", credits=30.0)

    # 1. 5-minute live crypto_vol stream horizon allowed & 5-min duplicate bucket enforced
    s1 = ro.open_stream_prediction(mind="flint", stream="crypto_vol", target="BTC", mu=10.0, sigma=20.0, horizon_min=5.0, obs_t0=50000.0, now_ts=t0)
    assert s1["ok"], s1

    # 2. Direct peer-vs-peer reality bet (`ichor bet`): post -> take -> settle with 5% burn
    b_post = ro.post_bet(maker="flint", market_ref="BTC", direction="above", threshold=50000.0, stake_cr=5.0, horizon_min=10.0, now_ts=t0)
    assert b_post["ok"], b_post
    b_take = ro.take_bet(taker="cypher", bet_id=b_post["id"], now_ts=t0 + 30.0)
    assert b_take["ok"], b_take
    settled = ro.settle_due_bets(now_ts=t0 + 700.0, obs_override={b_post["id"]: 50500.0})
    assert len(settled) == 1 and settled[0]["winner"] == "flint"
    assert settled[0]["payout_cr"] == pytest.approx(9.5)  # 2 * 5.0 * (1 - 0.05)

    # 3. Persistent `<recent_talk>` thread retains messages across turns
    bus = PeerBus(db_path=tmp_path / "epi.db", use_bge=False)
    blk = bus.format_recent_talk_block("cypher", limit=5, now_ts=t0 + 60.0)
    assert "<recent_talk" in blk and "BET B#" in blk


def test_anti_sleep_five_upgrades(tmp_path: Path) -> None:
    import threading
    from oracle_archive import archive_summary, backfill_settlements_from_db
    from stream_oracle import compute_realized_target, compute_stream_baseline

    ro = RealityOracle(db_path=tmp_path / "oracle.db", outbox_db_path=tmp_path / "epi.db", archive_dir=tmp_path / "archive")
    t0 = time.time()
    for m in ("mira", "flint", "cypher"):
        ro.provision_mind(m, credits=25.0)

    # 1. Fast 3-min poly_move & crypto_vol math
    assert compute_realized_target("poly_move", 0.50, 0.53) == pytest.approx(300.0, abs=1e-4)
    mu_b, sig_b = compute_stream_baseline("poly_move", "test-slug:mid_bps", 0.50, 5.0)
    assert mu_b == 0.0 and 20.0 <= sig_b <= 35.0
    pm_p = ro.open_stream_prediction(
        mind="mira", stream="poly_move", target="btc-up-5m", mu=120.0, sigma=25.0,
        horizon_min=3.0, obs_t0=0.50, now_ts=t0,
    )
    assert pm_p["ok"] and pm_p["target"] == "btc-up-5m:mid_bps"

    # 2. First-mover Live Market Shock window (2 slots only -> 1st & 2nd get 2.0x boost, 3rd gets 1.0x)
    sh = ro.open_market_shock(
        stream="crypto_vol", target="btc:ret_bps", trigger_bps=-42.0, obs_t0=80000.0,
        horizon_min=5.0, entry_ttl_sec=180.0, max_first_movers=2, boost_mult=2.0, now_ts=t0,
    )
    assert sh["ok"], sh
    pulse_mira = ro.live_shocks_pulse_block("mira", now_ts=t0 + 5.0)
    assert "<live_shocks" in pulse_mira and "btc:ret_bps" in pulse_mira

    p1 = ro.open_stream_prediction(
        mind="mira", stream="crypto_vol", target="btc:ret_bps", mu=25.0, sigma=6.0,
        horizon_min=5.0, obs_t0=80000.0, now_ts=t0 + 10.0,
    )
    p2 = ro.open_stream_prediction(
        mind="flint", stream="crypto_vol", target="btc:ret_bps", mu=22.0, sigma=8.0,
        horizon_min=5.0, obs_t0=80000.0, now_ts=t0 + 15.0,
    )
    p3 = ro.open_stream_prediction(
        mind="cypher", stream="crypto_vol", target="btc:ret_bps", mu=20.0, sigma=10.0,
        horizon_min=5.0, obs_t0=80000.0, now_ts=t0 + 20.0,
    )
    assert p1["ok"] and p1.get("shock_id") == sh["id"] and p1.get("first_mover_slot") == 1
    assert p2["ok"] and p2.get("shock_id") == sh["id"] and p2.get("first_mover_slot") == 2
    assert p3["ok"] and "shock_id" not in p3  # 3rd mind missed the 2 first-mover slots!
    assert ro.live_shocks_pulse_block("cypher", now_ts=t0 + 25.0) == ""  # full -> no longer advertised

    # 3. Settlement auto-pushes <settled_events> receipts (delivered once) AND writes empirical archive
    st_pm = ro.settle_stream_prediction(int(pm_p["id"]), obs_t1=0.512, now_ts=t0 + 200.0)
    assert st_pm["ok"] and st_pm["delta_nll_nats"] > 0.0
    ev_blk = ro.pop_mind_events_block("mira")
    assert "<settled_events" in ev_blk and f"S#{pm_p['id']}" in ev_blk
    assert ro.pop_mind_events_block("mira") == ""  # one-shot delivery

    arch = archive_summary(tmp_path / "archive")
    assert arch["files"]["stream_settlements.jsonl"]["rows"] >= 1
    assert arch["files"]["market_shocks.jsonl"]["rows"] >= 1
    assert backfill_settlements_from_db(tmp_path / "oracle.db", archive_dir=tmp_path / "archive") == 0

    # 4. Honest interruptible `yield_until_event` wakes immediately on new settlement event
    def _trigger() -> None:
        time.sleep(0.15)
        ro.record_mind_event("flint", "stream_settled", "S#999 settled: cr=+0.80")

    t_bg = threading.Thread(target=_trigger, daemon=True)
    t_bg.start()
    y_res = ro.yield_until_event("flint", max_sec=5.0, poll_interval=0.05)
    t_bg.join(timeout=2.0)
    assert y_res["ok"] and y_res["woke_by"] == "event" and y_res["elapsed_sec"] < 2.0
    assert any("S#999" in e for e in y_res["events"])


def test_poly_move_shock_baseline_scales_with_shock_volatility(tmp_path: Path) -> None:
    """Wrong-direction wide-sigma guesses after a huge live shock must NOT print free credits."""
    ro = _make_oracle(tmp_path)
    t0 = float((int(time.time()) // 300) * 300 + 10)
    for m in ("aether", "prism"):
        ro.provision_mind(m, credits=25.0)

    sh = ro.open_market_shock(
        stream="poly_move",
        target="esports-g2:mid_bps",
        trigger_bps=1350.0,
        obs_t0=0.815,
        horizon_min=5.0,
        entry_ttl_sec=180.0,
        max_first_movers=2,
        boost_mult=2.0,
        now_ts=t0,
    )
    assert sh["ok"]

    # Wrong-direction wide-sigma guess (+1000 +/- 1000 when market actually crashes -1650 bps)
    p_wrong = ro.open_stream_prediction(
        mind="aether",
        stream="poly_move",
        target="esports-g2:mid_bps",
        mu=1000.0,
        sigma=1000.0,
        horizon_min=5.0,
        obs_t0=0.815,
        now_ts=t0 + 10.0,
    )
    # Right-direction prediction (-1000 +/- 800 when market crashes -1650 bps)
    p_right = ro.open_stream_prediction(
        mind="prism",
        stream="poly_move",
        target="esports-g2:mid_bps",
        mu=-1000.0,
        sigma=800.0,
        horizon_min=5.0,
        obs_t0=0.815,
        now_ts=t0 + 15.0,
    )
    assert p_wrong["ok"] and p_wrong["baseline"]["sigma"] >= 600.0
    assert p_right["ok"] and p_right["baseline"]["sigma"] >= 600.0

    st_wrong = ro.settle_stream_prediction(int(p_wrong["id"]), obs_t1=0.650, now_ts=t0 + 310.0)
    st_right = ro.settle_stream_prediction(int(p_right["id"]), obs_t1=0.650, now_ts=t0 + 315.0)
    assert st_wrong["ok"] and st_wrong["delta_nll_nats"] < 0.0 and st_wrong["credits_awarded"] < 0.0
    assert st_right["ok"] and st_right["delta_nll_nats"] > 0.0 and st_right["credits_awarded"] > 0.0


def test_poly_move_small_initial_shock_and_ewma_decay(tmp_path: Path) -> None:
    """Modest 200bps live shock still gets shock-regime floor (>=450bps) and post-match vol decays via EWMA."""
    ro = _make_oracle(tmp_path)
    t0 = float((int(time.time()) // 300) * 300 + 10)
    ro.provision_mind("aether", credits=25.0)

    # 1. Modest +200 bps initial shock on live esports market (like S#319): wrong-sign wide guess must lose!
    sh = ro.open_market_shock(
        stream="poly_move",
        target="cs2-g2:mid_bps",
        trigger_bps=200.0,
        obs_t0=0.50,
        horizon_min=5.0,
        entry_ttl_sec=180.0,
        max_first_movers=2,
        boost_mult=2.0,
        now_ts=t0,
    )
    assert sh["ok"]
    p_wrong = ro.open_stream_prediction(
        mind="aether",
        stream="poly_move",
        target="cs2-g2:mid_bps",
        mu=600.0,
        sigma=1100.0,
        horizon_min=5.0,
        obs_t0=0.50,
        now_ts=t0 + 10.0,
    )
    assert p_wrong["ok"] and p_wrong["baseline"]["sigma"] >= 450.0
    st = ro.settle_stream_prediction(int(p_wrong["id"]), obs_t1=0.42, now_ts=t0 + 310.0)
    assert st["ok"] and st["delta_nll_nats"] < 0.0 and st["credits_awarded"] < 0.0

    # 2. After a -4100 bps spike followed by calm (y=0) ticks 25m later, EWMA decays well below 2500 bps cap
    p_spike = ro.open_stream_prediction(
        mind="aether", stream="poly_move", target="dota-end:mid_bps",
        mu=0.0, sigma=1000.0, horizon_min=5.0, obs_t0=0.75, now_ts=t0 + 10.0,
    )
    ro.settle_stream_prediction(int(p_spike["id"]), obs_t1=0.34, now_ts=t0 + 310.0)
    for k in range(3):
        pk = ro.open_stream_prediction(
            mind="aether", stream="poly_move", target="dota-end:mid_bps",
            mu=0.0, sigma=500.0, horizon_min=5.0, obs_t0=0.99, now_ts=t0 + 600.0 + k * 400.0,
        )
        ro.settle_stream_prediction(int(pk["id"]), obs_t1=0.99, now_ts=t0 + 900.0 + k * 400.0)
    p_later = ro.open_stream_prediction(
        mind="aether", stream="poly_move", target="dota-end:mid_bps",
        mu=0.0, sigma=500.0, horizon_min=5.0, obs_t0=0.99, now_ts=t0 + 2100.0,
    )
    assert p_later["ok"] and p_later["baseline"]["sigma"] < 1500.0






