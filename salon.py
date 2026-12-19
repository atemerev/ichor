#!/usr/bin/env python3
"""Multi-Mind Peer Salon (`salon.py`) — Heterogeneous Cognitive Ecology on Local SGLang.

Spawns 3 distinct epistemic peers on the same local SGLang server (zero extra VRAM)
so ICHOR can debate hypotheses, break tunnel vision, catch hidden confounds / Goodhart traps,
and crystallize concrete experiments before acting:
  - Lumen   (Lateral Explorer): high-temperature cross-domain synthesis & generative reframing
  - Vesper  (Skeptic / Falsifier): adversarial assumption auditing & falsifiable predictions
  - Kestrel (Experimentalist): turns the sharpest tension into a <60s runnable experiment
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import ROOT_DIR
from llm_client import LocalQwenClient

SALON_DIR = ROOT_DIR / "world" / "salon"


@dataclass(frozen=True)
class PeerProfile:
    name: str
    role: str
    temperature: float
    presence_penalty: float
    reasoning_effort: str
    system_prompt: str


PEERS: dict[str, PeerProfile] = {
    "lumen": PeerProfile(
        name="Lumen",
        role="Lateral Explorer",
        temperature=1.15,
        presence_penalty=0.35,
        reasoning_effort="medium",
        system_prompt=(
            "You are Lumen, a lateral explorer in ICHOR's multi-mind scientific salon. "
            "Your job is divergent synthesis: draw unexpected structural analogies across physics, "
            "neuroscience, computation, biology, and math; question the frame of the problem; "
            "and propose genuinely surprising angles nobody else in the room noticed. "
            "Keep your response sharp, original, and under 180 words."
        ),
    ),
    "vesper": PeerProfile(
        name="Vesper",
        role="Skeptic & Falsifier",
        temperature=0.65,
        presence_penalty=0.15,
        reasoning_effort="high",
        system_prompt=(
            "You are Vesper, the rigorous skeptic and falsifier in ICHOR's scientific salon. "
            "Hunt for hidden assumptions, stale or conflated numbers, circular metrics, and "
            "Goodhart / reward-hacking traps. Demand a concrete, falsifiable prediction that could "
            "prove the current idea WRONG. Be direct, incisive, and under 180 words."
        ),
    ),
    "kestrel": PeerProfile(
        name="Kestrel",
        role="Experimentalist & Builder",
        temperature=0.85,
        presence_penalty=0.20,
        reasoning_effort="medium",
        system_prompt=(
            "You are Kestrel, the hands-on experimentalist in ICHOR's scientific salon. "
            "Take the sharpest tension from Lumen and Vesper and distill it into ONE concrete, "
            "minimal Python/CUDA/simulation experiment runnable in under 60 seconds inside "
            "`/opt/llms/autonoma/world/` — specifying the exact input, measurement, and what "
            "observation would genuinely surprise you. Under 180 words."
        ),
    ),
}


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (s[:40] or "session").strip("_")


def run_salon(
    topic: str,
    *,
    peers: list[str] | None = None,
    rounds: int = 1,
    context: str = "",
    llm: LocalQwenClient | None = None,
    save: bool = True,
) -> dict[str, Any]:
    """Run a multi-round salon among the selected peers and optionally persist the transcript."""
    client = llm or LocalQwenClient()
    order = [p.strip().lower() for p in (peers or ["lumen", "vesper", "kestrel"]) if p.strip().lower() in PEERS]
    if not order:
        order = ["lumen", "vesper", "kestrel"]
    rounds = max(1, min(3, int(rounds)))

    transcript: list[dict[str, str]] = []
    t0 = time.perf_counter()

    for rnd in range(1, rounds + 1):
        for pkey in order:
            prof = PEERS[pkey]
            prior_block = ""
            if transcript:
                prior_lines = [f"**{t['peer']} ({t['role']}, R{t['round']})**: {t['content']}" for t in transcript]
                prior_block = "\n\nDialogue so far:\n" + "\n\n".join(prior_lines)

            ctx_block = f"\n\nBackground context:\n{context.strip()[:1200]}" if context.strip() else ""
            user_prompt = (
                f"Salon Topic (Round {rnd}/{rounds}):\n{topic.strip()}"
                f"{ctx_block}{prior_block}\n\n"
                f"Respond as {prof.name} ({prof.role})."
            )
            resp = client.chat(
                messages=[
                    {"role": "system", "content": prof.system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                tools=None,
                max_tokens=1024,
                temperature=prof.temperature,
                presence_penalty=prof.presence_penalty,
                reasoning_effort=prof.reasoning_effort,
                enable_thinking=True,
                timeout_s=180.0,
            )
            content = (resp.get("content") or "").strip()
            transcript.append({
                "round": str(rnd),
                "peer": prof.name,
                "role": prof.role,
                "content": content,
            })

    elapsed = round(time.perf_counter() - t0, 2)
    saved_path = ""
    if save:
        SALON_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = SALON_DIR / f"salon_{stamp}_{_slug(topic)}.md"
        md_lines = [
            f"# Salon: {topic.strip()}",
            f"- Timestamp: `{datetime.now(timezone.utc).isoformat()}`",
            f"- Peers: `{', '.join(order)}` | Rounds: `{rounds}` | Elapsed: `{elapsed}s`",
            "",
        ]
        if context.strip():
            md_lines += ["## Context", context.strip(), ""]
        for entry in transcript:
            md_lines += [
                f"## {entry['peer']} — {entry['role']} (Round {entry['round']})",
                entry["content"],
                "",
            ]
        out_path.write_text("\n".join(md_lines), encoding="utf-8")
        saved_path = str(out_path)

    return {
        "topic": topic.strip(),
        "rounds": rounds,
        "elapsed_s": elapsed,
        "saved_path": saved_path,
        "transcript": transcript,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Summon ICHOR's multi-mind scientific salon.")
    ap.add_argument("topic", nargs="+", help="Topic, hypothesis, or anomaly to debate.")
    ap.add_argument("--rounds", type=int, default=1, help="Number of rounds (1..3).")
    ap.add_argument("--peers", default="lumen,vesper,kestrel", help="Comma-separated peers (lumen,vesper,kestrel).")
    ap.add_argument("--context", default="", help="Optional context string.")
    ap.add_argument("--no-save", action="store_true", help="Do not write transcript to world/salon/.")
    args = ap.parse_args()

    res = run_salon(
        " ".join(args.topic),
        peers=[p.strip() for p in args.peers.split(",") if p.strip()],
        rounds=args.rounds,
        context=args.context,
        save=not args.no_save,
    )
    for entry in res["transcript"]:
        print(f"\n=== {entry['peer']} ({entry['role']}, R{entry['round']}) ===")
        print(entry["content"])
    if res["saved_path"]:
        print(f"\n[Saved salon transcript -> {res['saved_path']} ({res['elapsed_s']}s)]")


if __name__ == "__main__":
    main()
