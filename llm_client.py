"""OpenAI-compatible streaming client for the local SGLang Qwen4 server.

Replaces the old blocking POST with an SSE stream so the harness gains:
  - live TTFT + decode tok/s telemetry (written to logs/step_telemetry.jsonl)
  - a runaway-reasoning budget guard: if reasoning consumes > GUARD_FRACTION of
    max_tokens without emitting any content or tool call, the stream is aborted
    and a ReasoningRunawayError is raised so the daemon can retry at lower effort
  - incremental tool-call accumulation
The public `chat()` signature and return shape are backward compatible.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_PRESENCE_PENALTY,
    LLM_TEMPERATURE,
    LLM_TOP_K,
    LLM_TOP_P,
    LOGS_DIR,
)

# Runaway-reasoning guard: abort if reasoning exceeds this fraction of max_tokens
# with zero content/tool-call tokens emitted.
REASONING_GUARD_FRACTION = float(os.environ.get("AUTONOMA_REASONING_GUARD", "0.70"))
TELEMETRY_FILE = LOGS_DIR / "step_telemetry.jsonl"


class ReasoningRunawayError(RuntimeError):
    """Raised when reasoning burns the token budget without producing an answer."""

    def __init__(self, reasoning_chars: int, max_tokens: int, elapsed_s: float):
        self.reasoning_chars = reasoning_chars
        self.max_tokens = max_tokens
        self.elapsed_s = elapsed_s
        super().__init__(
            f"Runaway reasoning: {reasoning_chars} reasoning chars "
            f"(~{reasoning_chars // 4} tok) exceeded {REASONING_GUARD_FRACTION:.0%} of "
            f"max_tokens={max_tokens} after {elapsed_s:.1f}s with no content/tool call."
        )


class LocalQwenClient:
    def __init__(
        self,
        base_url: str = LLM_BASE_URL,
        model: str = LLM_MODEL,
        api_key: str = LLM_API_KEY,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key

    def health(self) -> bool:
        url = self.base_url.removesuffix("/v1") + "/health"
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = LLM_MAX_TOKENS,
        temperature: float = LLM_TEMPERATURE,
        top_p: float = LLM_TOP_P,
        top_k: int = LLM_TOP_K,
        presence_penalty: float = LLM_PRESENCE_PENALTY,
        reasoning_effort: str = "high",
        enable_thinking: bool = True,
        timeout_s: float = 600.0,
        max_retries: int = 2,
    ) -> dict[str, Any]:
        ctk: dict[str, Any] = {
            "enable_thinking": enable_thinking,
            "preserve_thinking": enable_thinking,
        }
        if enable_thinking and reasoning_effort:
            ctk["reasoning_effort"] = reasoning_effort
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
            "stream": True,
            "chat_template_kwargs": ctk,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(max_retries):
            t0 = time.perf_counter()
            try:
                result = self._stream_once(url, body, headers, timeout_s, max_tokens, t0)
                return result
            except ReasoningRunawayError:
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError) as e:
                last_err = e
                time.sleep(min(10.0, 2.0 * (attempt + 1)))
        raise RuntimeError(f"LocalQwenClient failed after {max_retries} attempts: {last_err}")

    def _stream_once(
        self,
        url: str,
        body: bytes,
        headers: dict[str, str],
        timeout_s: float,
        max_tokens: int,
        t0: float,
    ) -> dict[str, Any]:
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        reasoning_chars = 0
        content_chars = 0
        reasoning_parts: list[str] = []
        content_parts: list[str] = []
        ttft: float | None = None
        first_content_t: float | None = None
        finish_reason: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        # tool-call accumulator: index -> {"id":str,"name":str,"arguments":str}
        tool_calls: dict[int, dict[str, str]] = {}
        guard_limit_chars = int(max_tokens * REASONING_GUARD_FRACTION * 4)  # ~4 chars/tok

        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = chunk.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                delta = choice.get("delta") or {}
                if delta.get("reasoning_content"):
                    reasoning_chars += len(delta["reasoning_content"])
                    reasoning_parts.append(delta["reasoning_content"])
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    # Runaway guard: reasoning alone blew the budget, no answer yet
                    if reasoning_chars > guard_limit_chars and not content_chars and not tool_calls:
                        raise ReasoningRunawayError(reasoning_chars, max_tokens, time.perf_counter() - t0)
                if delta.get("content"):
                    content_chars += len(delta["content"])
                    content_parts.append(delta["content"])
                    if first_content_t is None:
                        first_content_t = time.perf_counter()
                for tc_delta in delta.get("tool_calls") or []:
                    idx = tc_delta.get("index", 0)
                    slot = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
                    if tc_delta.get("id"):
                        slot["id"] = tc_delta["id"]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]

        t1 = time.perf_counter()
        elapsed = t1 - t0
        decode_s = max(0.01, elapsed - (ttft or 0))
        out_chars = reasoning_chars + content_chars
        est_completion = completion_tokens or max(1, out_chars // 4)
        decode_tok_s = est_completion / decode_s

        ordered_tools = [
            {"id": v["id"] or f"call_{i}", "type": "function",
             "function": {"name": v["name"], "arguments": v["arguments"]}}
            for i, v in sorted(tool_calls.items())
        ]
        result = {
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "tool_calls": ordered_tools,
            "finish_reason": finish_reason or ("tool_calls" if ordered_tools else "stop"),
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens or est_completion,
            },
            "elapsed_s": round(elapsed, 3),
            "ttft_s": round(ttft or elapsed, 3),
            "decode_tok_s": round(decode_tok_s, 1),
            "reasoning_chars": reasoning_chars,
            "content_chars": content_chars,
        }
        self._log_telemetry(result, prompt_tokens)
        return result

    def _log_telemetry(self, r: dict[str, Any], prompt_tokens: int | None) -> None:
        try:
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            rec = {
                "ts": time.time(),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": r["usage"]["completion_tokens"],
                "reasoning_chars": r["reasoning_chars"],
                "content_chars": r["content_chars"],
                "ttft_s": r["ttft_s"],
                "elapsed_s": r["elapsed_s"],
                "decode_tok_s": r["decode_tok_s"],
                "finish_reason": r["finish_reason"],
                "n_tool_calls": len(r["tool_calls"]),
            }
            with TELEMETRY_FILE.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except Exception:
            pass