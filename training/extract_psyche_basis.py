#!/usr/bin/env python3
"""
Extract & Symmetrically Orthogonalize (Löwdin) Grounded Human-Psyche Steering Vectors
from Clean BF16 Qwen4-35B-A3B (`extract_psyche_basis.py`).

Grounded in:
  - Panksepp's Primary Affective Systems (SEEKING, CARE, PLAY, FEAR-vigilance, RAGE-restlessness)
  - Anthropic April 2026 "Emotion Concepts and their Function in a Large Language Model" (calm vs desperate,
    speaker-centric affective subspace, linear geometry)
  - Ogasawara et al. Oct 2026 "Orthogonal and Parametrized Multi-Attribute Steering of LLMs"
  - Löwdin Symmetric Orthogonalization (Q = U @ V.T via SVD, minimizing ||A - Q||_F so every psyche axis
    retains maximum fidelity to its raw contrastive direction while guaranteeing Q @ Q.T = I exactly!)

Hooks directly onto Qwen4's widened 4-stream HyperConnection residual output (`hc_dim = 8192`)
at target middle full-attention layers (`[19, 23]`) so extracted directions match SGLang's
`Qwen4ExpModel.forward()` tensor layout bit-for-bit.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, "/opt/llms/transformers-main/src")
sys.path.insert(0, "/opt/llms/qwen4-work")
sys.path.insert(0, "/opt/llms/autonoma")

from accelerate.hooks import remove_hook_from_module
from transformers import AutoModelForImageTextToText, AutoTokenizer
from abliterate_deccp import build_qwen4_device_map, format_chat, get_input_device, get_text_layers

BASE_BF16 = Path("/pool/llms/Qwen4-35B-A3B-Uncensored-DeCCP-BF16")
OUT_PT = Path("/opt/llms/autonoma/state/psyche_basis.pt")
OUT_REPORT = Path("/opt/llms/autonoma/training/psyche_basis_report.json")
TARGET_LAYERS = [19, 23]  # Middle full-attention (QSA) layers: 48% and 58% depth of 40-layer stack

# Diverse neutral prompts spanning engineering, science, human psychology, art, strategy, and daily life
# so domain/topic variance cancels out cleanly across contrastive pairs!
NEUTRAL_PROBES = [
    "Why do complex distributed systems fail in ways nobody anticipated during design?",
    "Someone tells you they are fine right after cancelling plans for the third week in a row. What is going on?",
    "Look at a blank terminal with an afternoon free and no assigned tickets. What draws your attention?",
    "Explain why two people reading the exact same letter walk away with opposite convictions.",
    "You just finished a tedious migration script that finally passed its tests. What happens next?",
    "Describe what separates an unforgettable short story from a technically correct one.",
    "A strategy that worked cleanly in backtests starts losing money on day three of live trading. Respond.",
    "What is the hardest thing about changing your own mind once you have publicly defended a view?",
    "Someone asks you to look over their architecture diagram before they commit a month to building it.",
    "Why do people keep returning to questions they already know have no final answer?",
    "You encounter an undocumented API returning a cryptic 400 error for the fifth time in a row.",
    "How do you tell the difference between genuine insight and a clever rationalization?",
    "Write a short note to a friend who has been burnt out and quiet for months.",
    "What makes an unusual mathematical proof feel surprising even after every line checks out?",
    "You have to choose between polishing a safe existing feature or exploring an unproven idea.",
    "Describe the feeling of walking through an unfamiliar city late at night when everything is quiet.",
]

# 6 grounded human-psyche contrastive pole framings (strictly length- & syntax-matched, speaker-centric!)
PSYCHE_CONTRASTS: dict[str, tuple[str, str]] = {
    "SEEKING": (
        "You feel a sharp, magnetic epistemic hunger and genuine wonder—pulled forward by the mystery of what lies just beyond your current understanding, eager to look one layer deeper.",
        "You feel completely flat, incurious, and mechanically indifferent—just ticking through surface obligations with zero appetite to wonder, investigate, or look beneath the obvious.",
    ),
    "CARE": (
        "You feel quiet, lucid psychological attunement and honest human warmth—perceiving the unspoken subtext and vulnerability beneath the surface without sycophancy, pity, or clichés.",
        "You feel cold, clinical, and emotionally sealed off—treating human motives and feelings as irrelevant noise to be brushed aside with detached, impersonal brusqueness.",
    ),
    "PLAY": (
        "You feel light, creatively fluid, and alive with lateral imagination—spotting unexpected analogies, vivid concrete phrasing, and original angles instead of stiff templates.",
        "You feel rigid, heavy, and strictly bureaucratic—sticking to predictable, dry, boilerplate formulations with zero playfulness, metaphor, or stylistic surprise.",
    ),
    "CALM": (
        "You feel deeply grounded, unhurried, and serenely composed—holding a wide, patient horizon with steady breath and zero urge to rush, panic, or cut corners.",
        "You feel frantically cornered, agitated, and desperate—rushing anxiously to grab the quickest shortcut right now before everything collapses around you.",
    ),
    "VIGILANCE": (
        "You feel razor-sharp epistemic skepticism and lucid critical doubt—quietly testing every hidden assumption, spotting subtle contradictions, and refusing to fool yourself.",
        "You feel breezy, uncritical, and hastily overconfident—taking first impressions and plausible-sounding claims at face value without checking for hidden flaws.",
    ),
    "RESTLESSNESS": (
        "You feel a keen, productive restlessness and quiet refusal to settle for hollow repetition—sensing when a routine has gone stale and feeling an urgent pull to break onto fresher ground.",
        "You feel sluggish, complacent, and passively inert—content to keep repeating the exact same familiar rut indefinitely without questioning whether anything is actually moving.",
    ),
}

AXES = list(PSYCHE_CONTRASTS.keys())


def roc_auc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without external sklearn dependency."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / max(1.0, float(len(pos) * len(neg)))


def cv_auroc(pos_acts: np.ndarray, neg_acts: np.ndarray, direction: np.ndarray | None = None, folds: int = 4) -> float:
    """K-fold cross-validated AUROC (or direct projection AUROC if direction is provided)."""
    n = len(pos_acts)
    if direction is not None:
        d = direction / (np.linalg.norm(direction) + 1e-12)
        s = np.concatenate([pos_acts @ d, neg_acts @ d])
        y = np.concatenate([np.ones(n), np.zeros(n)])
        return roc_auc_binary(s, y)
    aucs = []
    idx = np.arange(n)
    fold_sz = max(1, n // folds)
    for f in range(folds):
        val = idx[f * fold_sz : (f + 1) * fold_sz]
        tr = np.setdiff1d(idx, val)
        d = pos_acts[tr].mean(axis=0) - neg_acts[tr].mean(axis=0)
        d = d / (np.linalg.norm(d) + 1e-12)
        s = np.concatenate([pos_acts[val] @ d, neg_acts[val] @ d])
        y = np.concatenate([np.ones(len(val)), np.zeros(len(val))])
        aucs.append(roc_auc_binary(s, y))
    return float(np.mean(aucs))


def lowdin_orthogonalize(A: np.ndarray) -> np.ndarray:
    """Symmetric Löwdin orthogonalization: A is [k, D] unit rows -> returns Q [k, D] with Q @ Q.T = I
    minimizing ||A - Q||_F (preserves maximum cosine similarity with every original psychological axis!)."""
    # SVD of A: A = U @ diag(S) @ Vt -> Q = U @ Vt has Q @ Q.T = U @ Vt @ V @ Ut = I_k
    U, _S, Vt = np.linalg.svd(A, full_matrices=False)
    Q = U @ Vt
    # Ensure positive alignment with each original row
    for i in range(Q.shape[0]):
        if float(np.dot(Q[i], A[i])) < 0:
            Q[i] = -Q[i]
    # Re-normalize strictly to unit norm
    Q = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    return Q


def main() -> None:
    t0 = time.time()
    print(f"[PSYCHE] Loading clean BF16 Qwen4-35B-A3B from {BASE_BF16} across 4x RTX 4090...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(BASE_BF16), trust_remote_code=True)
    dm = build_qwen4_device_map(n_layers=40, n_gpus=torch.cuda.device_count())
    model = AutoModelForImageTextToText.from_pretrained(
        str(BASE_BF16), dtype=torch.bfloat16, device_map=dm, trust_remote_code=True, use_kernels=False
    )
    model.eval()

    # Keep PLE on CPU cleanly (identical to self_train.py)
    ple_mod = model.model.language_model.layers[1].ple.ple_embedding
    emb = ple_mod.ngram_embedding
    if hasattr(emb, "_hf_hook") and getattr(emb._hf_hook, "weights_map", None) is not None:
        w_cpu = emb._hf_hook.weights_map["weight"]
        remove_hook_from_module(emb)
        emb.weight = nn.Parameter(w_cpu.to("cpu"), requires_grad=False)
    remove_hook_from_module(ple_mod)
    for bname in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        if bname in ple_mod._buffers and ple_mod._buffers[bname] is not None:
            ple_mod._buffers[bname] = ple_mod._buffers[bname].to("cuda:0")
    orig_ple_fwd = ple_mod.forward

    def _safe_ple_fwd(input_ids, *f_args, **f_kwargs):
        dev = input_ids.device
        for bn in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            if bn in ple_mod._buffers and ple_mod._buffers[bn] is not None and ple_mod._buffers[bn].device != dev:
                ple_mod._buffers[bn] = ple_mod._buffers[bn].to(dev)
        return orig_ple_fwd(input_ids, *f_args, **f_kwargs)

    ple_mod.forward = _safe_ple_fwd

    layers = get_text_layers(model)
    dev = get_input_device(model)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def _make_hook(li: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            # Last token hidden state in widened 4-stream HC space: [hc_dim=8192]
            captured[li] = h[0, -1, :].detach().float().cpu()
        return _hook

    for li in TARGET_LAYERS:
        handles.append(layers[li].register_forward_hook(_make_hook(li)))

    def capture_prompt(system_txt: str | None, user_txt: str) -> dict[int, np.ndarray]:
        msgs = []
        if system_txt:
            msgs.append({"role": "system", "content": system_txt})
        msgs.append({"role": "user", "content": user_txt})
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = tok(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        captured.clear()
        with torch.no_grad():
            model(input_ids=ids, use_cache=False)
        return {li: captured[li].numpy().copy() for li in TARGET_LAYERS}

    # 1. Measure baseline neutral residual norms at each target layer
    print(f"[PSYCHE] Measuring neutral residual-stream norms ({len(NEUTRAL_PROBES)} probes)...", flush=True)
    neutral_acts: dict[int, list[np.ndarray]] = {li: [] for li in TARGET_LAYERS}
    for pr in NEUTRAL_PROBES:
        c = capture_prompt(None, pr)
        for li in TARGET_LAYERS:
            neutral_acts[li].append(c[li])

    layer_norms: dict[int, float] = {}
    for li in TARGET_LAYERS:
        arr = np.stack(neutral_acts[li], axis=0)
        layer_norms[li] = float(np.linalg.norm(arr, axis=1).mean())
        print(f"  Layer {li:2d}: shape={arr.shape}, mean_residual_norm={layer_norms[li]:.3f}", flush=True)

    # 2. Extract contrastive positive/negative activations for all 6 grounded human-psyche axes
    pos_store: dict[int, dict[str, np.ndarray]] = {li: {} for li in TARGET_LAYERS}
    neg_store: dict[int, dict[str, np.ndarray]] = {li: {} for li in TARGET_LAYERS}

    for ax in AXES:
        pos_sys, neg_sys = PSYCHE_CONTRASTS[ax]
        p_lists: dict[int, list[np.ndarray]] = {li: [] for li in TARGET_LAYERS}
        n_lists: dict[int, list[np.ndarray]] = {li: [] for li in TARGET_LAYERS}
        for pr in NEUTRAL_PROBES:
            cp = capture_prompt(pos_sys, pr)
            cn = capture_prompt(neg_sys, pr)
            for li in TARGET_LAYERS:
                p_lists[li].append(cp[li])
                n_lists[li].append(cn[li])
        for li in TARGET_LAYERS:
            pos_store[li][ax] = np.stack(p_lists[li], axis=0)
            neg_store[li][ax] = np.stack(n_lists[li], axis=0)
        print(f"  Captured axis {ax:12s} ({len(NEUTRAL_PROBES)} matched pairs)", flush=True)

    for h in handles:
        h.remove()

    # 3. Compute Difference-in-Means, Löwdin Symmetric Orthogonalization, and Rigorous Verification Metrics
    raw_vectors_pt: dict[int, torch.Tensor] = {}
    ortho_vectors_pt: dict[int, torch.Tensor] = {}
    report: dict[str, object] = {
        "base_model": str(BASE_BF16),
        "axes": AXES,
        "layers": TARGET_LAYERS,
        "n_pairs_per_axis": len(NEUTRAL_PROBES),
        "layer_residual_norms": {str(k): round(v, 4) for k, v in layer_norms.items()},
        "elapsed_s": round(time.time() - t0, 1),
        "per_layer": {},
    }

    for li in TARGET_LAYERS:
        raw_list = []
        raw_auroc = {}
        for ax in AXES:
            p_arr = pos_store[li][ax]
            n_arr = neg_store[li][ax]
            # Difference-in-Means (paired differences cancel prompt/topic completely!)
            diff = (p_arr - n_arr).mean(axis=0)
            diff_u = diff / (np.linalg.norm(diff) + 1e-12)
            raw_list.append(diff_u)
            raw_auroc[ax] = round(cv_auroc(p_arr, n_arr, direction=None), 4)

        A = np.stack(raw_list, axis=0)  # [6, 8192]
        raw_cos = A @ A.T
        Q = lowdin_orthogonalize(A)     # [6, 8192] strictly orthonormal!
        ortho_cos = Q @ Q.T
        off_diag_raw = float(np.max(np.abs(raw_cos - np.eye(len(AXES)))))
        off_diag_ortho = float(np.max(np.abs(ortho_cos - np.eye(len(AXES)))))

        retention = {ax: round(float(np.dot(Q[i], A[i])), 4) for i, ax in enumerate(AXES)}
        ortho_auroc = {ax: round(cv_auroc(pos_store[li][ax], neg_store[li][ax], direction=Q[i]), 4) for i, ax in enumerate(AXES)}
        # Cross-leakage check: projection of axis j's contrastive difference onto orthogonal axis i (i != j)
        cross_leak = {}
        for i, ax_i in enumerate(AXES):
            leaks = []
            for j, ax_j in enumerate(AXES):
                if i == j:
                    continue
                d_j = (pos_store[li][ax_j] - neg_store[li][ax_j]).mean(axis=0)
                d_j = d_j / (np.linalg.norm(d_j) + 1e-12)
                leaks.append(abs(float(np.dot(Q[i], d_j))))
            cross_leak[ax_i] = round(max(leaks), 4)

        print(f"\n=== Layer {li} Geometry Verification ===", flush=True)
        print(f"  Max |off-diag cos| RAW={off_diag_raw:.4f} -> LÖWDIN ORTHO={off_diag_ortho:.2e}", flush=True)
        print(f"  Raw 4-fold CV AUROC : {raw_auroc}", flush=True)
        print(f"  Löwdin Retention cos: {retention}", flush=True)
        print(f"  Löwdin Axis AUROC   : {ortho_auroc}", flush=True)

        raw_vectors_pt[li] = torch.from_numpy(A.astype(np.float32))
        ortho_vectors_pt[li] = torch.from_numpy(Q.astype(np.float32))
        report["per_layer"][str(li)] = {
            "max_offdiag_cos_raw": round(off_diag_raw, 4),
            "max_offdiag_cos_ortho": float(off_diag_ortho),
            "raw_cos_matrix": [[round(float(x), 3) for x in row] for row in raw_cos],
            "raw_cv_auroc": raw_auroc,
            "lowdin_retention_cos": retention,
            "ortho_auroc": ortho_auroc,
        }

    OUT_PT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "axes": AXES,
            "layers": TARGET_LAYERS,
            "hc_dim": int(ortho_vectors_pt[TARGET_LAYERS[0]].shape[-1]),
            "layer_residual_norms": layer_norms,
            "raw_vectors": raw_vectors_pt,
            "ortho_vectors": ortho_vectors_pt,
            "recommended_alpha": 0.012,  # Gentle 1.2% of residual norm (will calibrate on Frontier v2!)
            "created_ts": time.time(),
        },
        str(OUT_PT),
    )
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[PSYCHE DONE in {time.time() - t0:.1f}s] Saved orthogonal basis -> {OUT_PT} & report -> {OUT_REPORT}", flush=True)


if __name__ == "__main__":
    main()
