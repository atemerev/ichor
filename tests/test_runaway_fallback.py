"""Regression tests for the runaway-reasoning fallback in agent_daemon.py."""
from __future__ import annotations

import pytest

from agent_daemon import chat_with_runaway_fallback
from llm_client import ReasoningRunawayError

OK_RESP = {"content": "hello", "reasoning_content": "", "tool_calls": [], "usage": {}}


class FakeLLM:
    """Raises ReasoningRunawayError on the first N calls, then succeeds."""

    def __init__(self, fail_times: int):
        self.fail_times = fail_times
        self.calls: list[dict] = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) <= self.fail_times:
            raise ReasoningRunawayError(12000, 65536, 30.0)
        return dict(OK_RESP)


def test_no_fallback_when_first_call_succeeds():
    llm = FakeLLM(fail_times=0)
    resp, n_fb = chat_with_runaway_fallback(llm, {"reasoning_effort": "high"})
    assert resp["content"] == "hello"
    assert n_fb == 0
    assert len(llm.calls) == 1


def test_retries_at_low_effort_after_runaway():
    llm = FakeLLM(fail_times=1)
    resp, n_fb = chat_with_runaway_fallback(llm, {"reasoning_effort": "high"})
    assert resp["content"] == "hello"
    assert n_fb == 1
    assert len(llm.calls) == 2
    assert llm.calls[1]["reasoning_effort"] == "low"


def test_falls_back_to_non_thinking_when_low_effort_also_runaways():
    llm = FakeLLM(fail_times=2)
    resp, n_fb = chat_with_runaway_fallback(llm, {"reasoning_effort": "high"})
    assert resp["content"] == "hello"
    assert n_fb == 2
    assert len(llm.calls) == 3
    assert llm.calls[2]["enable_thinking"] is False


def test_returns_none_when_all_fallbacks_fail():
    llm = FakeLLM(fail_times=99)
    resp, n_fb = chat_with_runaway_fallback(llm, {"reasoning_effort": "high"})
    assert resp is None
    assert n_fb == 2
    assert len(llm.calls) == 3


def test_on_runaway_callback_invoked():
    llm = FakeLLM(fail_times=1)
    seen = []
    resp, n_fb = chat_with_runaway_fallback(
        llm, {"reasoning_effort": "high"}, on_runaway=lambda r: seen.append(r.reasoning_chars)
    )
    assert resp is not None
    assert n_fb == 1
    assert seen == [12000]
