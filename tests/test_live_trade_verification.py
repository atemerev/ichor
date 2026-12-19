"""Tests for on-chain authenticity verification and Realized Real-Wealth HWM live scoring."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reality_oracle as ro_mod


WALLET = ro_mod.AUTONOMA_EOA_ADDRESS
ROUTER = "0x2626664c2603336e57b271c5c0b26f421741e481"
WETH = "0x4200000000000000000000000000000000000006"
TX_HASH = "0x" + "ab" * 32


def _mock_rpc(tx_obj, rcpt_obj, blk_ts=1_796_847_000):
    def fake_rpc(_url, method, _params, timeout=6.0):
        if method == "eth_getTransactionByHash":
            return tx_obj
        if method == "eth_getTransactionReceipt":
            return rcpt_obj
        if method == "eth_getBlockByNumber":
            return {"timestamp": hex(blk_ts)}
        return None
    return fake_rpc


def test_verify_live_evm_tx_allows_any_authentic_wallet_action_and_rejects_forgeries() -> None:
    # WETH9.deposit() is NOT blocked at tx layer — it simply earns 0 credits in the Real-Wealth HWM scorer!
    tx_weth = {"hash": TX_HASH, "from": WALLET, "to": WETH, "value": "0x1", "input": "0xd0e30db0"}
    rcpt = {"status": "0x1", "logs": [{"topics": ["0xe1fffcc4"]}], "blockNumber": "0x10"}
    with mock.patch.object(ro_mod, "_evm_json_rpc", side_effect=_mock_rpc(tx_weth, rcpt)):
        ok, msg = ro_mod.verify_live_evm_tx(TX_HASH, now_ts=1_796_847_100)
    assert ok and msg == "verified:base"

    # Reverted tx -> rejected
    rcpt_fail = {"status": "0x0", "logs": [], "blockNumber": "0x10"}
    with mock.patch.object(ro_mod, "_evm_json_rpc", side_effect=_mock_rpc(tx_weth, rcpt_fail)):
        ok_f, msg_f = ro_mod.verify_live_evm_tx(TX_HASH, now_ts=1_796_847_100)
    assert not ok_f and "reverted" in msg_f

    # Wrong sender -> rejected
    tx_other = {"hash": TX_HASH, "from": "0x1111111111111111111111111111111111111111", "to": ROUTER, "input": "0x38ed1739"}
    with mock.patch.object(ro_mod, "_evm_json_rpc", side_effect=_mock_rpc(tx_other, rcpt)):
        ok_o, msg_o = ro_mod.verify_live_evm_tx(TX_HASH, now_ts=1_796_847_100)
    assert not ok_o and "does not match agent wallet" in msg_o

    # Stale tx -> rejected
    with mock.patch.object(ro_mod, "_evm_json_rpc", side_effect=_mock_rpc(tx_weth, rcpt, blk_ts=1_796_800_000)):
        ok_s, msg_s = ro_mod.verify_live_evm_tx(TX_HASH, now_ts=1_796_847_100)
    assert not ok_s and "too old" in msg_s


def test_verify_live_evm_tx_accepts_polymarket_clob_deposit_wallet_fill() -> None:
    pm_exchange = "0xe3333700ca9d93003f00f0f71f8515005f6c00aa"
    operator = "0x9999999999999999999999999999999999999999"
    dw_topic = "0x" + ro_mod.AUTONOMA_DEPOSIT_WALLET_ADDRESS[2:].rjust(64, "0")
    other_topic = "0x" + ("22" * 20).rjust(64, "0")
    tx = {"hash": TX_HASH, "from": operator, "to": pm_exchange, "value": "0x0", "input": "0xdeadbeef"}
    rcpt_ok = {
        "status": "0x1",
        "logs": [{"topics": ["0xddf252ad", dw_topic, other_topic], "data": hex(1_000_000)}],
        "blockNumber": "0x10",
    }
    rcpt_other = {
        "status": "0x1",
        "logs": [{"topics": ["0xddf252ad", other_topic, other_topic], "data": hex(1_000_000)}],
        "blockNumber": "0x10",
    }

    def poly_rpc(rcpt_obj):
        def _fn(url, method, _params, timeout=6.0):
            if "base" in url:
                return None
            if method == "eth_getTransactionByHash":
                return tx
            if method == "eth_getTransactionReceipt":
                return rcpt_obj
            if method == "eth_getBlockByNumber":
                return {"timestamp": hex(1_796_847_000)}
            return None
        return _fn

    with mock.patch.object(ro_mod, "_evm_json_rpc", side_effect=poly_rpc(rcpt_ok)):
        ok, msg = ro_mod.verify_live_evm_tx(TX_HASH, now_ts=1_796_847_100)
    assert ok and msg == "verified:polygon:polymarket_clob"

    with mock.patch.object(ro_mod, "_evm_json_rpc", side_effect=poly_rpc(rcpt_other)):
        ok2, msg2 = ro_mod.verify_live_evm_tx(TX_HASH, now_ts=1_796_847_100)
    assert not ok2 and "does not involve agent wallet" in msg2


def test_live_trade_journal_mints_zero_simulated_credits_and_zero_open_escalations() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = ro_mod.RealityOracle(
            db_path=tdp / "oracle.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=tdp / "epi.db",
        )
        cr_before = ro.get_economy("ichor")["credits"]
        r = ro.open_trade(
            mind="ichor", venue="spot", market_ref="BTC-USD", side="LONG",
            stake_usd=100.0, mode="live", entry_price=50000.0, thesis="weth wrap probe", tx_ref=TX_HASH,
        )
        assert r["ok"] is True
        # Opening a live trade NEVER fires an escalation
        assert ro.list_escalations() == []
        # Settling a self-declared live trade NEVER mints simulated credits!
        sr = ro.settle_position(r["id"], outcome_or_exit=60000.0)
        assert sr["ok"] is True and sr["credits_awarded"] == 0.0
        assert ro.get_economy("ichor")["credits"] == cr_before
        assert ro.list_escalations() == []


def test_realized_wealth_hwm_defeats_all_exploits_and_rewards_genuine_profit() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = ro_mod.RealityOracle(
            db_path=tdp / "oracle.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=tdp / "epi.db",
        )
        # Register a live trade by flint so verified profits attribute to flint
        r_open = ro.open_trade(
            mind="flint", venue="polymarket", market_ref="btc-dip-40k", side="NO",
            stake_usd=4.5, mode="live", entry_price=0.77, pred_prob=0.10, thesis="barrier", tx_ref=TX_HASH,
            now_ts=1000.0,
        )
        assert r_open["ok"] is True
        flint_cr0 = ro.get_economy("flint")["credits"]

        # 0. Initialize baseline: $5.50 liquid pUSD + $4.50 open Polymarket cost + $2.00 gas ETH/POL
        s0 = ro.sync_real_wealth(
            snapshot={"ok": True, "stable_cash_usd": 5.50, "total_canonical_cash_usd": 7.50, "pm_open_cost_usd": 4.50, "pm_open_value_usd": 4.50, "pm_positions_count": 1},
            now_ts=1001.0,
        )
        assert s0["ok"] and s0["baseline_stable_usd"] == 10.0 and s0["baseline_total_usd"] == 12.0 and s0["credits_minted"] == 0.0

        # 1. Exploit: WETH wrap / wash swap (gas loss) -> 0 credits
        s1 = ro.sync_real_wealth(
            snapshot={"ok": True, "stable_cash_usd": 5.50, "total_canonical_cash_usd": 7.49, "pm_open_value_usd": 4.50, "pm_positions_count": 1},
            now_ts=1010.0,
        )
        assert s1["delta_hwm_usd"] == 0.0 and s1["credits_minted"] == 0.0

        # 2. Exploit: Passive ETH rally (+$5 on gas ETH while stables unchanged) -> 0 credits!
        s2 = ro.sync_real_wealth(
            snapshot={"ok": True, "stable_cash_usd": 10.00, "total_canonical_cash_usd": 17.00, "pm_open_value_usd": 0.0, "pm_positions_count": 0},
            now_ts=1020.0,
        )
        assert s2["delta_hwm_usd"] == 0.0 and s2["credits_minted"] == 0.0

        # 3. Exploit: Liquidating pre-existing gas ETH into USDC at zero profit -> 0 credits!
        s3 = ro.sync_real_wealth(
            snapshot={"ok": True, "stable_cash_usd": 11.50, "total_canonical_cash_usd": 11.99, "pm_open_value_usd": 0.0, "pm_positions_count": 0},
            now_ts=1030.0,
        )
        assert s3["delta_hwm_usd"] == 0.0 and s3["credits_minted"] == 0.0

        # 4. Exploit: Illiquid Polymarket midpoint pump (+$50 unrealized, stables unchanged) -> 0 credits!
        s4 = ro.sync_real_wealth(
            snapshot={"ok": True, "stable_cash_usd": 5.50, "total_canonical_cash_usd": 7.50, "pm_open_value_usd": 55.00, "pm_positions_count": 1},
            now_ts=1040.0,
        )
        assert s4["delta_hwm_usd"] == 0.0 and s4["credits_minted"] == 0.0

        # 5. Exploit: Human external deposit (+$50) -> 0 credits!
        dep = ro.record_external_deposit(50.0, note="human topup", now_ts=1045.0)
        assert dep["ok"]
        s5 = ro.sync_real_wealth(
            snapshot={"ok": True, "stable_cash_usd": 60.00, "total_canonical_cash_usd": 62.00, "pm_open_value_usd": 0.0, "pm_positions_count": 0},
            now_ts=1050.0,
        )
        assert s5["delta_hwm_usd"] == 0.0 and s5["credits_minted"] == 0.0

        # 6. Genuine realized profit: Polymarket trade wins and redeems +$2.00 real pUSD!
        s6 = ro.sync_real_wealth(
            snapshot={"ok": True, "stable_cash_usd": 62.00, "total_canonical_cash_usd": 64.00, "pm_open_value_usd": 0.0, "pm_positions_count": 0},
            now_ts=1060.0,
        )
        assert s6["delta_hwm_usd"] == 2.0
        assert s6["credits_minted"] == 40.0  # Jensen-safe live tier: $2.00 * 20.0 cr/USD
        assert ro.get_economy("flint")["credits"] == flint_cr0 + 40.0
        assert ro.get_economy("flint")["live_pnl_usd"] == 2.0
        escs = ro.list_escalations()
        assert len(escs) == 1 and escs[0]["kind"] == "live_profit"

        # 7. Anti-churn HWM: drops $1 then recovers $0.50 (still below HWM $2.00) -> 0 credits!
        s7 = ro.sync_real_wealth(
            snapshot={"ok": True, "stable_cash_usd": 61.50, "total_canonical_cash_usd": 63.50, "pm_open_value_usd": 0.0, "pm_positions_count": 0},
            now_ts=1070.0,
        )
        assert s7["delta_hwm_usd"] == 0.0 and s7["credits_minted"] == 0.0


def test_live_trade_requires_live_ready_and_rejects_duplicates() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = ro_mod.RealityOracle(
            db_path=tdp / "oracle.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=tdp / "epi.db",
        )
        blocked = ro.open_trade(
            mind="prism", venue="spot", market_ref="BTC-USD", side="LONG",
            stake_usd=10.0, mode="live", entry_price=50000.0, thesis="unproven", tx_ref=TX_HASH,
            require_live_ready=True,
        )
        assert blocked["ok"] is False and "LIVE_READY" in blocked["error"]

        r1 = ro.open_trade(
            mind="prism", venue="spot", market_ref="BTC-USD", side="LONG",
            stake_usd=10.0, mode="live", entry_price=50000.0, thesis="t1", tx_ref=TX_HASH,
        )
        assert r1["ok"] is True
        r2 = ro.open_trade(
            mind="prism", venue="spot", market_ref="ETH-USD", side="SHORT",
            stake_usd=10.0, mode="live", entry_price=1500.0, thesis="t2", tx_ref=TX_HASH,
        )
        assert r2["ok"] is False and "Duplicate" in r2["error"]
