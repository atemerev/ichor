"""Tests for asynchronous anti-spam PeerBus, ignorable `<peer_mail>`, and parallel Peer Ecology."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path


def test_peer_bus_rate_limit_novelty_and_one_shot_ignorable_delivery():
    from peer_bus import MAX_MESSAGE_CHARS, PeerBus

    with tempfile.TemporaryDirectory() as td:
        bus = PeerBus(
            db_path=Path(td) / "peers.db",
            use_bge=False,
            base_cooldown_sec=600.0,
            reply_cooldown_sec=180.0,
            max_per_hour=4,
            novelty_max_sim=0.72,
        )
        t0 = 1_700_000_000.0

        # Self-send rejected
        bad = bus.send(sender="vesper", recipient="vesper", message="Talking to myself about entropy.", now_ts=t0)
        assert bad["ok"] is False and bad["reason"] == "self_send"

        # Valid broadcast from Vesper
        r1 = bus.send(
            sender="vesper",
            recipient="all",
            kind="challenge",
            message="Port-53 CVE counts may reflect Ubuntu/Debian backported banners rather than unpatched binaries.",
            now_ts=t0,
        )
        assert r1["ok"] is True

        # Immediate second send within cooldown blocked
        r_cd = bus.send(
            sender="vesper",
            recipient="all",
            kind="anomaly",
            message="Completely unrelated quantum lattice plaquette observation.",
            now_ts=t0 + 60.0,
        )
        assert r_cd["ok"] is False and r_cd["reason"] == "cooldown"

        # Near-duplicate from ANOTHER peer blocked by novelty gate
        r_dup = bus.send(
            sender="lumen",
            recipient="ichor",
            kind="challenge",
            message="Port-53 CVE counts may reflect Debian/Ubuntu backported version banners rather than unpatched binaries.",
            now_ts=t0 + 10.0,
        )
        assert r_dup["ok"] is False and r_dup["reason"] == "low_novelty_duplicate"

        # Overlong message cleanly truncated to MAX_MESSAGE_CHARS
        r_long = bus.send(
            sender="kestrel",
            recipient="ichor",
            kind="experiment",
            message="X" * 500 + " unique_experiment_probe_991",
            now_ts=t0 + 20.0,
        )
        assert r_long["ok"] is True
        assert len(r_long["message"]) <= MAX_MESSAGE_CHARS

        # One-shot ignorable delivery: Vesper NEVER receives own broadcast; ICHOR gets both once, then []
        assert bus.pop_mail("vesper", now_ts=t0 + 30.0) == []
        mail_ichor = bus.pop_mail("ichor", max_items=2, now_ts=t0 + 30.0)
        assert len(mail_ichor) == 2
        blk = bus.format_mail_block(mail_ichor)
        assert '<peer_mail optional="true"' in blk and "from Vesper" in blk and "from Kestrel" in blk
        # Second pop returns empty — ignored messages never repeat!
        assert bus.pop_mail("ichor", max_items=2, now_ts=t0 + 40.0) == []
        # Lumen still receives Vesper's broadcast once
        mail_lumen = bus.pop_mail("lumen", max_items=2, now_ts=t0 + 45.0)
        assert len(mail_lumen) == 1 and mail_lumen[0]["sender"] == "vesper"
        assert bus.pop_mail("lumen", max_items=2, now_ts=t0 + 50.0) == []


def test_peer_bus_adaptive_resonance_backoff_and_reply_reset():
    from peer_bus import PeerBus

    with tempfile.TemporaryDirectory() as td:
        bus = PeerBus(
            db_path=Path(td) / "peers.db",
            use_bge=False,
            base_cooldown_sec=300.0,
            reply_cooldown_sec=60.0,
            max_per_hour=20,
            novelty_max_sim=0.80,
        )
        t = 1_700_000_000.0
        topics = [
            "Topological defects in 2D XY spin lattice phase transition.",
            "BGP route leak propagation latency across tier-1 autonomous systems.",
            "Spectral gap scaling of sparse random regular expander graphs.",
            "Superconducting niobium cavity quality factor degradation under flux.",
        ]
        # Send 3 messages from Lumen -> ICHOR, all surfaced and ignored (zero replies)
        for i in range(3):
            res = bus.send(sender="lumen", recipient="ichor", kind="analogy", message=topics[i], now_ts=t)
            assert res["ok"] is True
            assert len(bus.pop_mail("ichor", now_ts=t + 5.0)) == 1
            t += 310.0

        # After 3 ignored messages, effective cooldown doubled to 600s -> sending at +350s must be blocked!
        r_backed = bus.send(sender="lumen", recipient="ichor", kind="analogy", message=topics[3], now_ts=t + 40.0)
        assert r_backed["ok"] is False and r_backed["reason"] == "cooldown"

        # Now ICHOR replies to Lumen -> marks resonance and resets Lumen's cooldown back to 300s!
        rep = bus.send(
            sender="ichor",
            recipient="lumen",
            kind="reply",
            message="Good pointer on expander graphs — running spectral probe now.",
            now_ts=t + 50.0,
        )
        assert rep["ok"] is True
        assert bus.stats()["reply_rate"] > 0.0

        # With cooldown reset to 300s (and >360s elapsed since Lumen's last send), Lumen can send again
        r_ok = bus.send(sender="lumen", recipient="ichor", kind="insight", message=topics[3], now_ts=t + 60.0)
        assert r_ok["ok"] is True


def test_peer_ecology_isolated_compaction_and_sandbox_mind_env():
    import peer_ecology as pe
    from associative_memory import CoreMemory
    from sandbox import run_sandboxed_bash

    # 1. Verify AUTONOMA_MIND_NAME propagates cleanly inside real bwrap sandbox
    rc, out, err, _dt, used = run_sandboxed_bash(
        'echo "MIND=$AUTONOMA_MIND_NAME"',
        timeout=10,
        extra_env={"AUTONOMA_MIND_NAME": "vesper"},
    )
    assert used is True and rc == 0, f"Sandbox failed: rc={rc} err={err}"
    assert "MIND=vesper" in out

    # 2. Verify thread-safe peer compaction stays isolated to peer directory
    class _PeerCompactorLLM:
        def chat(self, **_kwargs):
            return {
                "content": json.dumps({
                    "add_facts": ["Vesper verified port-53 Ubuntu banner backport confound."],
                    "episode_bridge": "Audited DNS banner versions against Debian/Ubuntu advisories.",
                })
            }

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        hist_p = tdp / "vesper_history.json"
        cm = CoreMemory(path=tdp / "vesper_core_memory.json")
        sys_p = pe.build_peer_system_prompt(pe.WORKER_PROFILES[1])
        msgs = [{"role": "system", "content": sys_p}]
        for i in range(6):
            msgs.append({
                "role": "assistant",
                "content": f"Check {i}",
                "reasoning_content": f"Auditing DNS banner {i}",
            })
            msgs.append({"role": "user", "content": f"[PEER_METER: turn={i}]"})

        comp = pe.compact_peer_history(
            peer_key="vesper",
            messages=msgs,
            llm=_PeerCompactorLLM(),
            reason="test_compact",
            history_path=hist_p,
            core_mem=cm,
            keep_tail=4,
        )
        assert len(comp) == 6  # [system, handoff, 4 tail msgs]
        assert "Vesper verified port-53 Ubuntu banner backport confound." in comp[1]["content"]
        assert hist_p.exists()
