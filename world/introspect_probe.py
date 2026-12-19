#!/usr/bin/env python3
"""Self-Neuroscience Introspection Probe (`world/introspect_probe.py`).

Safe read-only scientific toolkit letting ICHOR study its own live substrate:
  - `psyche-geometry`: inspect orthogonal layer-19/23 steering basis geometry (`state/psyche_basis.pt`)
  - `readout`: inspect live prefill latent projection & Shannon NLL (`/dev/shm/autonoma_readout.json`)
  - `affect-trace`: analyze recent affective ODE & macro-tunnel-vision dynamics (`logs/affect_dynamics.jsonl`)
  - `entropy-probe`: measure token-by-token logprobs, Shannon entropy, and top-5 branching on any prompt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import LLM_BASE_URL, LLM_MODEL, LOGS_DIR, STATE_DIR


def cmd_psyche_geometry(_args: argparse.Namespace) -> None:
    import torch

    basis_path = STATE_DIR / "psyche_basis.pt"
    if not basis_path.exists():
        print(json.dumps({"error": f"missing {basis_path}"}))
        return
    b = torch.load(str(basis_path), map_location="cpu", weights_only=False)
    axes = list(b.get("axes", []))
    layers = list(b.get("layers", []))
    out: dict = {"axes": axes, "layers": layers, "layer_stats": {}}
    for li in layers:
        Q = b["ortho_vectors"][li].float().numpy()
        G = Q @ Q.T
        norms = np.linalg.norm(Q, axis=1)
        off_diag = float(np.max(np.abs(G - np.eye(len(axes)))))
        out["layer_stats"][str(li)] = {
            "shape": list(Q.shape),
            "norms": [round(float(x), 6) for x in norms],
            "max_off_diag_cos": round(off_diag, 8),
        }
    print(json.dumps(out, indent=2))


def cmd_readout(_args: argparse.Namespace) -> None:
    shm = Path(os.environ.get("AUTONOMA_READOUT_SHM", "/dev/shm/autonoma_readout.json"))
    if not shm.exists():
        print(json.dumps({"present": False, "path": str(shm)}))
        return
    print(shm.read_text(encoding="utf-8"))


def cmd_affect_trace(args: argparse.Namespace) -> None:
    p = LOGS_DIR / "affect_dynamics.jsonl"
    if not p.exists():
        print(json.dumps({"entries": 0}))
        return
    lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()[-max(1, args.n):]
    rows = [json.loads(l) for l in lines if l.strip()]
    summary = []
    for r in rows:
        summary.append({
            "ts": round(float(r.get("ts", 0)), 1),
            "weights": r.get("weights", {}),
            "valence": r.get("valence"),
            "info_gain": r.get("info_gain"),
            "stagnation": r.get("stagnation"),
            "macro_tunnel_vision": r.get("macro_tunnel_vision"),
            "eps": r.get("eps"),
        })
    print(json.dumps({"count": len(summary), "tail": summary}, indent=2))


def cmd_entropy_probe(args: argparse.Namespace) -> None:
    prompt = " ".join(args.prompt).strip()
    url = LLM_BASE_URL.rstrip("/") + "/chat/completions"
    payload = {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "logprobs": True,
        "top_logprobs": 5,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    choice = data["choices"][0]
    text = (choice.get("message") or {}).get("content", "")
    lp_items = ((choice.get("logprobs") or {}).get("content")) or []
    entropies = []
    high_branch = []
    for idx, item in enumerate(lp_items):
        tops = item.get("top_logprobs") or []
        probs = [math.exp(float(t["logprob"])) for t in tops if "logprob" in t]
        z = sum(probs)
        h = -sum((p / z) * math.log(max(p / z, 1e-12)) for p in probs) if z > 0 else 0.0
        entropies.append(h)
        if h >= args.branch_threshold:
            high_branch.append({
                "pos": idx,
                "chosen": item.get("token"),
                "entropy_nats": round(h, 3),
                "top5": [(t.get("token"), round(math.exp(float(t["logprob"])), 3)) for t in tops[:5]],
            })
    out = {
        "text": text,
        "n_tokens": len(lp_items),
        "mean_entropy_nats": round(float(np.mean(entropies)), 4) if entropies else 0.0,
        "max_entropy_nats": round(float(np.max(entropies)), 4) if entropies else 0.0,
        "high_entropy_branches": high_branch[:12],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="Self-neuroscience introspection probe for ICHOR.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("psyche-geometry").set_defaults(fn=cmd_psyche_geometry)
    sub.add_parser("readout").set_defaults(fn=cmd_readout)

    p_tr = sub.add_parser("affect-trace")
    p_tr.add_argument("-n", type=int, default=15)
    p_tr.set_defaults(fn=cmd_affect_trace)

    p_en = sub.add_parser("entropy-probe")
    p_en.add_argument("--max-tokens", type=int, default=48)
    p_en.add_argument("--temperature", type=float, default=0.7)
    p_en.add_argument("--branch-threshold", type=float, default=0.8)
    p_en.add_argument("prompt", nargs="+")
    p_en.set_defaults(fn=cmd_entropy_probe)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
