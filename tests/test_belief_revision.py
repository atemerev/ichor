"""Tests for falsifiable CoreMemory, staleness framing, belief revision, and immediate pinned prompt refresh."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from associative_memory import CoreMemory, UniversalAssociativeMemory, refresh_pinned_core_memory


def test_core_memory_working_beliefs_staleness_and_revision() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cm = CoreMemory(path=tdp / "core_memory.json")
        assoc = UniversalAssociativeMemory(db_path=tdp / "assoc.db")
        t0 = 1_700_000_000.0

        cm.apply_ops(
            {"add_facts": ["The settlement backend is completely stalled and never settles trades."]},
            assoc_mem=assoc,
            now_ts=t0,
        )

        # 1. Rendered header must frame beliefs as fallible working beliefs, NEVER 'Verified Facts:'
        r_fresh = cm.render(now_ts=t0 + 600.0)
        assert "Working Beliefs" in r_fresh
        assert "Verified Facts:" not in r_fresh
        assert "stale" not in r_fresh

        # 2. After >2h without confirmation, unverified working belief is automatically tagged stale
        r_stale = cm.render(now_ts=t0 + 3 * 3600.0)
        assert "stale" in r_stale

        # 3. Challenge marks belief CONTESTED and queues an open verification thread
        ch = cm.challenge("f1", note="ichor and sable settled trades today", now_ts=t0 + 3 * 3600.0)
        assert ch["ok"] and ch["status"] == "contested"
        r_con = cm.render(now_ts=t0 + 3 * 3600.0)
        assert "CONTESTED" in r_con
        assert "Re-test [f1]" in r_con

        # 4. Revise updates text in-place, clears contested state, marks confirmed, increments revisions
        rev = cm.revise(
            "f1",
            new_text="Settlement works; my Polymarket trades simply expire weeks from now.",
            assoc_mem=assoc,
            now_ts=t0 + 3.1 * 3600.0,
        )
        assert rev["ok"] and rev["revisions"] == 1
        r_rev = cm.render(now_ts=t0 + 3.2 * 3600.0)
        assert "confirmed" in r_rev
        assert "CONTESTED" not in r_rev
        assert "expire weeks from now" in r_rev

        # 5. Retract moves belief to ruled_out with refuted=True and blocks compactor resurrection!
        ret = cm.retract("f1", reason="no longer relevant after switching to 1h spot", assoc_mem=assoc, now_ts=t0 + 4 * 3600.0)
        assert ret["ok"]
        cm.apply_ops(
            {"add_facts": ["Settlement works; my Polymarket trades simply expire weeks from now."]},
            assoc_mem=assoc,
            now_ts=t0 + 4.1 * 3600.0,
        )
        # Anti-resurrection guard blocks re-adding the retracted belief
        assert len(cm.data["facts"]) == 0
        assert any(it.get("refuted") for it in cm.data["ruled_out"])


def test_refresh_pinned_core_memory_updates_messages_in_place() -> None:
    with tempfile.TemporaryDirectory() as td:
        cm_path = Path(td) / "core_memory.json"
        cm = CoreMemory(path=cm_path)
        cm.apply_ops({"add_facts": ["Initial untested assumption about RPC latency."]}, now_ts=1_700_000_000.0)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"[Session Handoff]\n\n{cm.render(now_ts=1_700_000_000.0)}\n\n[Ground Truth]"},
        ]
        # External CLI mutation on disk
        cm_cli = CoreMemory(path=cm_path)
        cm_cli.challenge("f1", note="ping was 120ms today")
        changed = refresh_pinned_core_memory(messages, cm)
        assert changed is True
        assert "CONTESTED" in messages[1]["content"]
        assert "[Ground Truth]" in messages[1]["content"]
