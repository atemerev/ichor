"""Tests for Shared Resource Pools (Red Ocean Competition), Direct Predation, and Blue-Ocean Custom Niches."""
from __future__ import annotations

import tempfile
from pathlib import Path


def test_shared_resource_pool_competition_and_regeneration():
    from reality_oracle import POOL_CAP_CREDITS, POOL_REGEN_PER_HR, RealityOracle

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = RealityOracle(
            db_path=tdp / "ro.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=tdp / "epi.db",
        )
        t0 = 1_780_000_000.0
        # 3 distinct minds crowd the EXACT SAME stream target -> they share ONE finite pool!
        total_granted = 0.0
        for idx, mind in enumerate(("lumen", "vesper", "kestrel")):
            for j in range(2):
                p = ro.open_stream_prediction(
                    mind=mind,
                    stream="weather",
                    target="zurich:temp_c",
                    mu=12.0,
                    sigma=0.25,
                    horizon_min=60.0,
                    obs_t0=10.0,
                    now_ts=t0 + idx * 10 + j,
                )
                assert p["ok"] is True
                st = ro.settle_stream_prediction(p["id"], obs_t1=12.0, now_ts=t0 + 3600.0 + idx * 10 + j)
                assert st["ok"] is True
                total_granted += float(st["credits_awarded"])

        # Total extracted across ALL 3 minds combined cannot exceed POOL_CAP_CREDITS (+ tiny ~0.01 cr 22s regen)!
        assert total_granted <= POOL_CAP_CREDITS + 0.05
        pools = {r["domain"]: r for r in ro.list_resource_pools(now_ts=t0 + 3650.0)}
        assert "stream:weather:zurich:temp_c" in pools
        assert pools["stream:weather:zurich:temp_c"]["balance"] < 2.0

        # After 2 hours of rest, pool regenerates by 2 * POOL_REGEN_PER_HR
        later = {r["domain"]: r for r in ro.list_resource_pools(now_ts=t0 + 3650.0 + 7200.0)}
        assert later["stream:weather:zurich:temp_c"]["balance"] >= 2.0 * POOL_REGEN_PER_HR - 0.1


def test_direct_predation_on_cross_mind_falsification():
    from epistemic_lab import EpistemicLab
    from reality_oracle import FALSIFICATION_PREDATION_PENALTY, RealityOracle

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        epi_db = tdp / "epi.db"
        ro = RealityOracle(
            db_path=tdp / "ro.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=epi_db,
        )
        lab = EpistemicLab(db_path=epi_db, use_bge=False)
        c1 = lab.propose_conjecture(
            domain="markets",
            question="Does BTC volatility drop to zero on weekends?",
            hypothesis="Yes",
            prediction="Zero movement over 6h.",
            proposer="lumen",
        )
        lab.resolve_conjecture(c1["id"], observed="BTC moved 4.2% in 6h.", verdict="refuted")

        cr_lumen_pre = ro.get_economy("lumen")["credits"]
        res = ro.claim_falsification_bounty(mind="vesper", conjecture_id=c1["id"], epistemic_db_path=epi_db)
        assert res["ok"] is True
        assert res["proposer_penalty"] == FALSIFICATION_PREDATION_PENALTY
        assert abs(ro.get_economy("lumen")["credits"] - (cr_lumen_pre - FALSIFICATION_PREDATION_PENALTY)) < 0.01


def test_blue_ocean_custom_niche_guards_static_clock_and_pioneer_royalty():
    from reality_oracle import NICHE_PIONEER_ROYALTY, RealityOracle
    from stream_oracle import validate_and_fetch_custom_niche

    # 1. SSRF & deterministic clock/timestamp guards reject unsafe or gameable URLs
    bad_http = validate_and_fetch_custom_niche("http://example.com/a.json", "val")
    assert bad_http["ok"] is False and "https" in bad_http["error"].lower()

    bad_local = validate_and_fetch_custom_niche("https://127.0.0.1:30000/v1/models", "0.id")
    assert bad_local["ok"] is False and "public" in bad_local["error"].lower()

    bad_clock = validate_and_fetch_custom_niche("https://worldtimeapi.org/api/ip", "unixtime")
    assert bad_clock["ok"] is False and "clock" in bad_clock["error"].lower()

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = RealityOracle(
            db_path=tdp / "ro.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=tdp / "epi.db",
        )
        t0 = 1_780_000_000.0

        # 2. Register a genuine external Blue-Ocean niche (e.g. live solar flux / mempool gas)
        reg = ro.register_custom_niche(
            mind="kestrel",
            name="noaa_solar_kp",
            url="https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json",
            json_path="1.1",
            description="NOAA planetary geomagnetic Kp index",
            probe_result={
                "ok": True,
                "host": "services.swpc.noaa.gov",
                "url": "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json",
                "json_path": "1.1",
                "value": 3.0,
                "ts": t0,
            },
            now_ts=t0,
        )
        assert reg["ok"] is True and reg["pool_domain"] == "stream:custom:services.swpc.noaa.gov"

        # 3. Non-zero movement gate: static constant feed (obs_t1 == obs_t0) earns ZERO profit!
        p_static = ro.open_stream_prediction(
            mind="kestrel",
            stream="custom",
            target="noaa_solar_kp",
            mu=3.0,
            sigma=0.01,
            horizon_min=60.0,
            obs_t0=3.0,
            now_ts=t0,
        )
        assert p_static["ok"] is True
        st_static = ro.settle_stream_prediction(p_static["id"], obs_t1=3.0, now_ts=t0 + 3600.0)
        assert st_static["ok"] is True and st_static["credits_awarded"] == 0.0 and st_static["delta_nll_nats"] == 0.0

        # 4. Real dynamic movement: pioneer earns 1.5x bonus, and another mind succeeding pays pioneer +1.5 cr royalty!
        p_pioneer = ro.open_stream_prediction(
            mind="kestrel",
            stream="custom",
            target="noaa_solar_kp",
            mu=4.6,
            sigma=0.25,
            horizon_min=60.0,
            obs_t0=3.0,
            now_ts=t0 + 4000.0,
        )
        st_pioneer = ro.settle_stream_prediction(p_pioneer["id"], obs_t1=4.7, now_ts=t0 + 7600.0)
        assert st_pioneer["ok"] is True and st_pioneer["credits_awarded"] > 1.0

        # Second mind (lumen) migrates to kestrel's Blue-Ocean niche and beats baseline -> kestrel earns pioneer royalty!
        cr_k_pre = ro.get_economy("kestrel")["credits"]
        p_other = ro.open_stream_prediction(
            mind="lumen",
            stream="custom",
            target="noaa_solar_kp",
            mu=2.8,
            sigma=0.30,
            horizon_min=60.0,
            obs_t0=4.7,
            now_ts=t0 + 8000.0,
        )
        st_other = ro.settle_stream_prediction(p_other["id"], obs_t1=2.9, now_ts=t0 + 11600.0)
        assert st_other["ok"] is True and st_other["credits_awarded"] > 0.5
        assert abs(ro.get_economy("kestrel")["credits"] - (cr_k_pre + NICHE_PIONEER_ROYALTY)) < 0.01


def test_internal_compute_market_congestion_pricing_and_leases():
    from reality_oracle import RealityOracle

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = RealityOracle(
            db_path=tdp / "ro.db",
            commons_dir=tdp / "commons",
            escalations_log=tdp / "esc.jsonl",
            outbox_db_path=tdp / "epi.db",
        )
        t0 = 1_780_000_000.0
        # Under light load, spot price is 1.0x and no slowdown
        st0 = ro.compute_market_state(now_ts=t0)
        assert st0["spot_price_mult"] == 1.0 and st0["congestion_slowdown"] == 1.0

        # Heavy shared GPU contention drives up spot price AND slows un-leased rivals!
        for i in range(15):
            ro.record_compute_usage("ichor", prompt_tok=24000, completion_tok=1200, effort="high", now_ts=t0 + i * 10)
        st_hot = ro.compute_market_state(now_ts=t0 + 200)
        assert st_hot["utilization_pct"] > 90.0
        assert st_hot["spot_price_mult"] > 1.5
        assert st_hot["congestion_slowdown"] > 1.3

        # Rich mind buys `gpu_burst` at live congestion price -> cuts through congestion (0.35x pacing + high effort)
        cr_pre = ro.get_economy("kestrel")["credits"]
        buy = ro.buy_compute(mind="kestrel", tier="gpu_burst", now_ts=t0 + 200)
        assert buy["ok"] is True and buy["price_paid"] > 3.0
        assert abs(ro.get_economy("kestrel")["credits"] - (cr_pre - buy["price_paid"])) < 0.01

        prof_k = ro.active_compute_profile("kestrel", now_ts=t0 + 210)
        prof_l = ro.active_compute_profile("lumen", now_ts=t0 + 210)
        assert prof_k["tier"] == "gpu_burst" and prof_k["pacing_mult"] == 0.35 and prof_k["effort_override"] == "high"
        assert prof_l["tier"] == "standard" and prof_l["pacing_mult"] > 1.3

        # Bankrupt mind cannot buy compute
        ro.adjust_credits("vesper", -100.0, "bankrupt")
        fail = ro.buy_compute(mind="vesper", tier="priority_fast", now_ts=t0 + 210)
        assert fail["ok"] is False and "Insufficient credits" in fail["error"]


def test_stream_payoff_is_continuous_at_zero_and_lotka_volterra_balanced() -> None:
    """Verify zero cliff discontinuity at delta_nll=0 and proper Lotka-Volterra steady state."""
    from reality_oracle import (
        POOL_REGEN_PER_HR,
        WALL_RENT_CREDITS_PER_MIN,
        RealityOracle,
    )

    basal_hr = WALL_RENT_CREDITS_PER_MIN * 60.0
    # 1 skilled specialist can survive in 1 pool (> basal_hr), while 2 crowding split < basal_hr!
    assert POOL_REGEN_PER_HR > basal_hr
    assert (POOL_REGEN_PER_HR / 2.0) < basal_hr

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        ro = RealityOracle(db_path=tdp / "ro.db", commons_dir=tdp / "commons", escalations_log=tdp / "esc.jsonl")
        t0 = 1_760_000_000.0

        # A tiny negative miss (delta_nll ~ -0.05) should lose ~-0.12 cr (returning ~0.38 of 0.50 escrow), NOT -0.55 cr!
        cr0 = ro.get_economy("lumen")["credits"]
        p = ro.open_stream_prediction(
            mind="lumen", stream="weather", target="zurich:temp_c",
            mu=10.0, sigma=0.50, horizon_min=60.0, obs_t0=10.0, now_ts=t0,
        )
        assert p["ok"] is True
        s = ro.settle_stream_prediction(p["id"], obs_t1=10.0, now_ts=t0 + 3600.0)
        assert -0.15 < s["delta_nll_nats"] < 0.0
        assert -0.35 < s["credits_awarded"] < 0.0  # Continuous small loss, no -0.50 cliff!
        assert abs((ro.get_economy("lumen")["credits"] - cr0) - s["credits_awarded"]) < 0.02

