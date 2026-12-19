"""Tests that fetch_polymarket_market resolves closed/settled Gamma API markets."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reality_oracle as ro_mod


def test_fetch_polymarket_market_queries_slug_endpoint_and_closed_fallback() -> None:
    seen_urls: list[str] = []

    def fake_http(url: str, timeout: float = 10.0):
        seen_urls.append(url)
        if "/markets/slug/" in url:
            return {
                "id": "7697091",
                "slug": "will-bitcoin-reach-54k-on-december-9-2026",
                "question": "Will Bitcoin reach $54,000 on December 9?",
                "closed": True,
                "outcomePrices": '["0", "1"]',
                "outcomes": '["Yes", "No"]',
                "volumeNum": 123456.0,
                "endDate": "2026-12-10T05:00:00Z",
            }
        return []

    with mock.patch.object(ro_mod, "_http_json", side_effect=fake_http):
        mkt = ro_mod.fetch_polymarket_market("will-bitcoin-reach-54k-on-december-9-2026")
    assert mkt is not None
    assert mkt["closed"] is True
    assert mkt["resolved_yes"] == 0.0
    assert seen_urls[0].endswith("/markets/slug/will-bitcoin-reach-54k-on-december-9-2026")


def test_fetch_polymarket_market_falls_back_to_closed_true_query() -> None:
    seen_urls: list[str] = []

    def fake_http(url: str, timeout: float = 10.0):
        seen_urls.append(url)
        if "closed=true" in url and "slug=" in url:
            return [{
                "id": "7697091",
                "slug": "test-closed-market",
                "question": "Closed market?",
                "closed": True,
                "outcomePrices": '["1", "0"]',
                "outcomes": '["Yes", "No"]',
            }]
        return []

    with mock.patch.object(ro_mod, "_http_json", side_effect=fake_http):
        mkt = ro_mod.fetch_polymarket_market("test-closed-market")
    assert mkt is not None
    assert mkt["closed"] is True
    assert mkt["resolved_yes"] == 1.0
    assert any("slug=test-closed-market&closed=true" in u for u in seen_urls)
