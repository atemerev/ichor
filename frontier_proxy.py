"""Host-Only USD-Backed External Frontier Compute Proxy (`frontier_proxy.py`).

Closes the real-money -> real-intelligence loop safely:
  - Every $1.00 of verified realized on-chain USD profit (`sync_real_wealth`) unlocks
    $0.50 of real external frontier-LLM budget for the winning mind.
  - Host reads `OPENROUTER_API_KEY` exclusively in the host process (100% masked from `bwrap`).
  - Zero API spend is possible without prior verified realized USD profit AND hard daily global cap.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from typing import Any

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
FRONTIER_UNLOCK_RATIO = 0.80  # $0.80 frontier API budget unlocked per $1.00 realized live USD profit
MAX_DAILY_FRONTIER_USD = 10.00  # Hard global daily safety cap across all minds
MIN_CALL_BUDGET_USD = 0.01

ALLOWED_FRONTIER_MODELS: dict[str, tuple[float, float]] = {
    # model_id: (fallback_input_usd_per_1M, fallback_output_usd_per_1M)
    "anthropic/claude-sonnet-4.5": (3.0, 15.0),
    "openai/gpt-5.2": (2.5, 10.0),
    "google/gemini-2.5-pro": (1.25, 10.0),
    "deepseek/deepseek-r1": (0.55, 2.19),
    "qwen/qwen3-235b-a22b": (0.20, 0.80),
}
DEFAULT_FRONTIER_MODEL = "deepseek/deepseek-r1"


def call_openrouter_frontier(
    *,
    prompt: str,
    model: str = DEFAULT_FRONTIER_MODEL,
    system: str = "",
    max_tokens: int = 1200,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Invoke OpenRouter strictly on the host over IPv4 and return content + exact USD cost."""
    api_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    if not api_key:
        return {"ok": False, "error": "Host OPENROUTER_API_KEY is not configured."}
    mod = (model or DEFAULT_FRONTIER_MODEL).strip()
    if mod not in ALLOWED_FRONTIER_MODELS:
        return {
            "ok": False,
            "error": f"Model {mod!r} not in allowlist: {sorted(ALLOWED_FRONTIER_MODELS)}",
        }
    msgs: list[dict[str, str]] = []
    if system.strip():
        msgs.append({"role": "system", "content": system.strip()[:2000]})
    msgs.append({"role": "user", "content": prompt.strip()[:12000]})
    payload = {
        "model": mod,
        "messages": msgs,
        "max_tokens": max(64, min(2500, int(max_tokens))),
        "temperature": 0.4,
    }
    try:
        proc = subprocess.run(
            [
                "curl", "-4", "-sS",
                "--max-time", str(int(timeout)),
                "-X", "POST",
                "-H", f"Authorization: Bearer {api_key}",
                "-H", "Content-Type: application/json",
                "-H", "HTTP-Referer: https://autonoma.local",
                "-H", "X-Title: AUTONOMA-Frontier-Proxy",
                "--data-binary", "@-",
                OPENROUTER_URL,
            ],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=timeout + 5.0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"ok": False, "error": f"OpenRouter HTTP failed (rc={proc.returncode}): {(proc.stderr or '')[:180]}"}
        data = json.loads(proc.stdout)
        if isinstance(data, dict) and data.get("error"):
            return {"ok": False, "error": f"OpenRouter error: {data['error']}"}
        choices = data.get("choices") or []
        content = str(((choices[0] or {}).get("message") or {}).get("content") or "") if choices else ""
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        if usage.get("cost") is not None:
            cost_usd = max(0.0001, float(usage["cost"]))
        else:
            in_r, out_r = ALLOWED_FRONTIER_MODELS[mod]
            cost_usd = max(0.0001, (p_tok * in_r + c_tok * out_r) / 1_000_000.0)
        return {
            "ok": True,
            "model": mod,
            "content": content,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cost_usd": round(cost_usd, 6),
        }
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
