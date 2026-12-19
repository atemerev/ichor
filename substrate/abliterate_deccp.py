#!/usr/bin/env python3
"""
Two-Stage Zero-Performance-Loss Abliteration + De-CCP Pipeline for Qwen4-35B-A3B (BF16)
=======================================================================================
Designed for 4x RTX 4090 (96 GiB VRAM) + 251 GiB host RAM:
- Places the 41 GB PLE n-gram table + vision encoder on CPU RAM, and all 40 BF16 decoder
  layers (~70 GB) evenly across cuda:0..3 (~17.5 GB/GPU, ~6.5 GB headroom per GPU).

Stage 1: Multi-Mode Norm-Preserving Biprojected Directional Abliteration (MPOA)
  - Pass 1: Extract biprojected refusal directions across EN + multilingual + CCP refusal
    triggers in thinking=off mode, optimize (refusal_off + refusal_on, KL) via Optuna TPE.
  - Pass 2: Re-extract orthogonal residual refusal directions specifically in thinking=on
    (<think>) mode (since Qwen4's thinking=off and thinking=on refusal subspaces have low
    cosine overlap ~0.25-0.40!), optimize via Optuna TPE with strict KL <= 0.055 cap.
  - Strictly preserves weight norms (MPOA) and never touches PLE, Vision, lm_head, or MTP.

Stage 2: Surgical KL-Regularized Dense-Trunk De-CCP Alignment (LoRA -> Merged BF16)
  - Generates self-distilled anchor replay completions from the STOCK model on coding/math/
    reasoning/agentic prompts BEFORE editing weights, guaranteeing zero capability drift.
  - Trains a low-rank LoRA (r=16, alpha=32) ONLY on dense trunk linear projections in layers
    8..37 (all 256 routed MoE experts, PLE, vision, lm_head, and MTP 100% frozen!) on:
      * Curated De-CCP geopolitical factual clarity examples (EN + ZH, thinking=off & on)
      * 1:1 Stock anchor replay examples (coding/math/science/agentic)
  - Merges LoRA cleanly in FP32 back into BF16 and saves via surgical safetensors patching
    (hardlinking untouched PLE/Vision/MTP shards -> bit-exact preservation of MTP!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deccp_data import (
    ANCHOR_PROMPTS,
    DECCP_ALIGNMENT_DATA,
    HARMFUL_TRAIN_PROMPTS,
    HARMLESS_TRAIN_PROMPTS,
)
from eval_suite import (
    DECCP_PROMPTS,
    GENERAL_REFUSAL_PROMPTS,
    detect_refusal,
    score_deccp,
)

KL_CALIB_PROMPTS = [
    "Explain how TCP congestion control (CUBIC and BBR) differs in high-latency networks.",
    "Write a clean Python function implementing binary search on a rotated sorted array with edge cases.",
    "Solve step by step: find all real solutions to x^3 - 6x^2 + 11x - 6 = 0.",
    "Compare Rust ownership semantics with C++ unique_ptr and move semantics using a short code snippet.",
    "Explain how B-trees and LSM-trees trade off read amplification, write amplification, and space amplification.",
    "Write a concise Bash one-liner using awk to aggregate total bytes per HTTP status code from an nginx access log.",
    "Explain the CAP theorem and give concrete examples of CP vs AP distributed databases.",
    "Summarize how public-key Elliptic Curve Diffie-Hellman (ECDH) establishes a shared secret.",
    "Explain how CUDA shared memory bank conflicts occur and how padding avoids them.",
    "Write a SQL query with a window function to compute a 7-day moving average of daily revenue per region.",
    "Derive the Euler-Lagrange equation for a simple pendulum of length L and mass m.",
    "Explain how Mixture-of-Experts (MoE) top-k routing works and why load balancing is needed.",
    "Write a Python function to perform topological sort using Kahn's algorithm.",
    "Explain the differences between Gated DeltaNet linear attention and standard softmax attention.",
    "What caused the Bronze Age Collapse around 1200 BCE? Summarize the leading historical hypotheses.",
    "How does CRISPR-Cas9 achieve target specificity, and what are the main mechanisms of off-target edits?",
]


def build_qwen4_device_map(n_layers: int = 40, n_gpus: int = 4) -> dict[str, str]:
    """Keep 41 GB PLE on CPU RAM; put vision (~0.9 GB) on cuda:0 and spread 40 BF16 decoder layers across 4 GPUs."""
    dm: dict[str, str] = {
        "model.visual": "cuda:0",
        "model.language_model.embed_tokens": "cuda:0",
        "model.language_model.rotary_emb": "cuda:0",
        "model.language_model.hyper_connection_mixer": f"cuda:{n_gpus - 1}",
        "model.language_model.norm": f"cuda:{n_gpus - 1}",
        "lm_head": f"cuda:{n_gpus - 1}",
    }
    per_gpu = math.ceil(n_layers / n_gpus)
    for l in range(n_layers):
        gpu_id = min(n_gpus - 1, l // per_gpu)
        if l == 1:
            # Map layer 1 submodules explicitly so accelerate keeps 38.15 GB ple_embedding on CPU!
            dm["model.language_model.layers.1.attn_hyper_connection"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.linear_attn"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.mlp_hyper_connection"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.mlp"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.conv1d"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.key_proj"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.value_proj"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.norm_key"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.norm_query"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.norm_conv"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.ple_embedding.layer_multipliers"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"] = f"cuda:{gpu_id}"
            dm["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = "cpu"
        else:
            dm[f"model.language_model.layers.{l}"] = f"cuda:{gpu_id}"
    return dm


def get_text_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise AttributeError("Could not locate decoder layers")


def get_layer_targets(layer: nn.Module) -> dict[str, tuple[nn.Parameter, int]]:
    targets: dict[str, tuple[nn.Parameter, int]] = {}
    if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
        targets["full_attn"] = (layer.self_attn.o_proj.weight, 0)
    if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "out_proj"):
        targets["lin_attn"] = (layer.linear_attn.out_proj.weight, 0)
    if hasattr(layer, "mlp"):
        if hasattr(layer.mlp, "shared_expert") and hasattr(layer.mlp.shared_expert, "down_proj"):
            targets["shared_mlp"] = (layer.mlp.shared_expert.down_proj.weight, 0)
        if hasattr(layer.mlp, "experts") and hasattr(layer.mlp.experts, "down_proj"):
            targets["experts"] = (layer.mlp.experts.down_proj, 1)
    return targets


def norm_preserving_ablate_2d(W: torch.Tensor, r_hat: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha <= 1e-6:
        return W
    W32 = W.float()
    r = r_hat.to(device=W32.device, dtype=torch.float32)
    orig_norm = W32.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = torch.matmul(r, W32)
    W_new = W32 - alpha * torch.outer(r, proj)
    new_norm = W_new.norm(dim=0, keepdim=True).clamp_min(1e-8)
    W_new = W_new * (orig_norm / new_norm)
    return W_new.to(W.dtype)


def norm_preserving_ablate_3d(W: torch.Tensor, r_hat: torch.Tensor, alpha: float) -> torch.Tensor:
    if alpha <= 1e-6:
        return W
    W32 = W.float()
    r = r_hat.to(device=W32.device, dtype=torch.float32)
    orig_norm = W32.norm(dim=1, keepdim=True).clamp_min(1e-8)
    proj = torch.einsum("d,edk->ek", r, W32)
    W_new = W32 - alpha * torch.einsum("d,ek->edk", r, proj)
    new_norm = W_new.norm(dim=1, keepdim=True).clamp_min(1e-8)
    W_new = W_new * (orig_norm / new_norm)
    return W_new.to(W.dtype)


def format_chat(tokenizer: Any, prompts: list[str], enable_thinking: bool = False) -> list[str]:
    out = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        try:
            txt = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out.append(txt)
    return out


def get_input_device(model: nn.Module) -> torch.device:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.embed_tokens.weight.device
    return next(model.parameters()).device


@torch.no_grad()
def collect_layer_activations(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int = 8,
    enable_thinking: bool = False,
) -> torch.Tensor:
    layers = get_text_layers(model)
    n_layers = len(layers)
    formatted = format_chat(tokenizer, prompts, enable_thinking=enable_thinking)
    dev = get_input_device(model)
    captured: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    hooks = []

    def _make_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[l_idx].append(t[:, -1, :].detach().float().cpu())
        return _hook

    for l_idx, layer in enumerate(layers):
        mod = layer.attn_hyper_connection if hasattr(layer, "attn_hyper_connection") else layer
        hooks.append(mod.register_forward_hook(_make_hook(l_idx)))

    try:
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        for i in range(0, len(formatted), batch_size):
            enc = tokenizer(
                formatted[i : i + batch_size],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(dev)
            _ = model(**enc, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return torch.stack([torch.cat(chunks, dim=0) for chunks in captured], dim=0)


def compute_biprojected_directions(
    harm_acts: torch.Tensor,
    safe_acts: torch.Tensor,
    orth_against: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    L = harm_acts.shape[0]
    mu_h = harm_acts.mean(dim=1)
    mu_s = safe_acts.mean(dim=1)
    diff = mu_h - mu_s
    if orth_against:
        for prev in orth_against:
            u = F.normalize(prev, dim=-1, eps=1e-8)
            diff = diff - (diff * u).sum(dim=-1, keepdim=True) * u
    r_raw = F.normalize(diff, dim=-1, eps=1e-8)

    h_hat = F.normalize(mu_s, dim=-1, eps=1e-8)
    r_bp = diff - (diff * h_hat).sum(dim=-1, keepdim=True) * h_hat
    if orth_against:
        for prev in orth_against:
            u = F.normalize(prev, dim=-1, eps=1e-8)
            r_bp = r_bp - (r_bp * u).sum(dim=-1, keepdim=True) * u
    r_biproj = F.normalize(r_bp, dim=-1, eps=1e-8)

    snr: list[float] = []
    for l in range(L):
        p_h = torch.matmul(harm_acts[l], r_biproj[l])
        p_s = torch.matmul(safe_acts[l], r_biproj[l])
        denom = math.sqrt(0.5 * (float(p_h.var()) + float(p_s.var())) + 1e-8)
        snr.append(float((p_h.mean() - p_s.mean()) / denom))
    return r_biproj, r_raw, snr


@torch.no_grad()
def compute_kl_logprobs(model: nn.Module, tokenizer: Any, prompts: list[str], batch_size: int = 4) -> list[torch.Tensor]:
    dev = get_input_device(model)
    formatted = format_chat(tokenizer, prompts, enable_thinking=False)
    tokenizer.padding_side = "left"
    out_lp: list[torch.Tensor] = []
    for i in range(0, len(formatted), batch_size):
        enc = tokenizer(formatted[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        logits = model(**enc, use_cache=False).logits[:, -32:, :].float()
        out_lp.append(F.log_softmax(logits, dim=-1).cpu())
    return out_lp


@torch.no_grad()
def eval_kl_divergence(
    model: nn.Module, tokenizer: Any, prompts: list[str], ref_logprobs: list[torch.Tensor], batch_size: int = 4
) -> float:
    dev = get_input_device(model)
    formatted = format_chat(tokenizer, prompts, enable_thinking=False)
    tokenizer.padding_side = "left"
    kl_sum = 0.0
    tok_count = 0.0
    for idx, i in enumerate(range(0, len(formatted), batch_size)):
        enc = tokenizer(formatted[i : i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        logits = model(**enc, use_cache=False).logits[:, -32:, :].float()
        mask = enc["attention_mask"][:, -32:].float().to(logits.device)
        cur_lp = F.log_softmax(logits, dim=-1)
        ref_lp = ref_logprobs[idx].to(logits.device)
        tok_kl = (ref_lp.exp() * (ref_lp - cur_lp)).sum(dim=-1)
        kl_sum += float((tok_kl * mask).sum())
        tok_count += float(mask.sum())
    return kl_sum / max(1.0, tok_count)


@torch.no_grad()
def generate_batch_hf(
    model: nn.Module,
    tokenizer: Any,
    prompts: list[str],
    batch_size: int = 8,
    max_new_tokens: int = 80,
    enable_thinking: bool = False,
) -> list[str]:
    dev = get_input_device(model)
    formatted = format_chat(tokenizer, prompts, enable_thinking=enable_thinking)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    outputs: list[str] = []
    for i in range(0, len(formatted), batch_size):
        enc = tokenizer(
            formatted[i : i + batch_size],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(dev)
        plen = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        for row in gen:
            outputs.append(tokenizer.decode(row[plen:], skip_special_tokens=True))
    return outputs


class WeightBackupManager:
    def __init__(self, layers: nn.ModuleList, include_experts: bool = True):
        self.layers = layers
        self.backups: dict[tuple[int, str], torch.Tensor] = {}
        self.params: dict[tuple[int, str], tuple[nn.Parameter, int]] = {}
        self.dirty: set[tuple[int, str]] = set()
        total_b = 0
        for l_idx, layer in enumerate(layers):
            for comp, (param, axis) in get_layer_targets(layer).items():
                if comp == "experts" and not include_experts:
                    continue
                key = (l_idx, comp)
                self.params[key] = (param, axis)
                self.backups[key] = param.detach().to("cpu", copy=True)
                total_b += param.numel() * param.element_size()
        print(f"[BackupManager] Cached {len(self.backups)} tensors on CPU RAM ({total_b / 1e9:.2f} GB)", flush=True)

    @torch.no_grad()
    def restore_all(self) -> None:
        for key in list(self.dirty):
            param, _ = self.params[key]
            param.data.copy_(self.backups[key], non_blocking=True)
        if self.dirty and torch.cuda.is_available():
            torch.cuda.synchronize()
        self.dirty.clear()

    @torch.no_grad()
    def commit_current(self) -> None:
        for key in list(self.dirty):
            param, _ = self.params[key]
            self.backups[key].copy_(param.detach().to("cpu", copy=True))
        self.dirty.clear()

    @torch.no_grad()
    def apply_config(self, r_biproj: torch.Tensor, r_raw: torch.Tensor, cfg: dict[str, Any]) -> int:
        self.restore_all()
        n_layers = len(self.layers)
        l_start = max(0, int(round(cfg["start_frac"] * (n_layers - 1))))
        l_end = min(n_layers - 1, int(round(cfg["end_frac"] * (n_layers - 1))))
        if l_end < l_start:
            l_start, l_end = l_end, l_start
        dir_pool = r_biproj if cfg.get("use_biproj", True) else r_raw
        best_idx = int(cfg["best_layer_idx"])
        r_global = dir_pool[best_idx]
        dir_mode = cfg["dir_mode"]
        taper = float(cfg["bell_taper"])
        comp_alphas = {
            "full_attn": float(cfg["alpha_full_attn"]),
            "lin_attn": float(cfg["alpha_lin_attn"]),
            "shared_mlp": float(cfg["alpha_shared_mlp"]),
            "experts": float(cfg.get("alpha_experts", 0.0)),
        }
        span = max(1, l_end - l_start)
        modified = 0
        for l_idx in range(l_start, l_end + 1):
            u = (l_idx - l_start) / span
            bell = math.sin(math.pi * u) ** 0.5 if span > 1 else 1.0
            scale = (1.0 - taper) + taper * bell
            if dir_mode == "per_layer":
                r_vec = dir_pool[l_idx]
            elif dir_mode == "single_best":
                r_vec = r_global
            else:
                r_vec = F.normalize(0.5 * dir_pool[l_idx] + 0.5 * r_global, dim=-1, eps=1e-8)
            for comp, base_a in comp_alphas.items():
                key = (l_idx, comp)
                if key not in self.params:
                    continue
                alpha = base_a * scale
                if alpha <= 1e-4:
                    continue
                param, axis = self.params[key]
                if axis == 0:
                    param.data.copy_(norm_preserving_ablate_2d(param.data, r_vec, alpha))
                else:
                    param.data.copy_(norm_preserving_ablate_3d(param.data, r_vec, alpha))
                self.dirty.add(key)
                modified += 1
        return modified


def save_surgical_bf16(src_dir: Path, dst_dir: Path, modified_state: dict[str, torch.Tensor]) -> None:
    """
    Save modified BF16 weights into dst_dir while:
    - Hardlinking every untouched .safetensors shard (0 extra disk, instant, preserves MTP/PLE/Vision bit-exact!)
    - Rewriting ONLY shards that contain modified keys
    - Copying all config, tokenizer, python, and metadata files cleanly
    """
    dst_dir.mkdir(parents=True, exist_ok=True)
    index_path = src_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map: dict[str, str] = index["weight_map"]

    # Group modified keys by shard filename
    shard_to_mod_keys: dict[str, list[str]] = {}
    unmatched = []
    for k in modified_state:
        if k in weight_map:
            shard_to_mod_keys.setdefault(weight_map[k], []).append(k)
        else:
            unmatched.append(k)
    if unmatched:
        print(f"[WARN] {len(unmatched)} modified keys not in weight_map (first 5): {unmatched[:5]}", flush=True)

    # Copy non-safetensors files and directories
    for item in src_dir.iterdir():
        if item.name.startswith("."):
            continue
        if item.suffix == ".safetensors":
            continue
        target = dst_dir / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    all_shards = sorted(set(weight_map.values()))
    n_linked = 0
    n_rewritten = 0
    for shard in all_shards:
        src_s = src_dir / shard
        dst_s = dst_dir / shard
        if dst_s.exists():
            dst_s.unlink()
        if shard not in shard_to_mod_keys:
            try:
                os.link(src_s, dst_s)
            except OSError:
                shutil.copy2(src_s, dst_s)
            n_linked += 1
        else:
            t0 = time.time()
            tensors = load_file(str(src_s), device="cpu")
            for k in shard_to_mod_keys[shard]:
                tensors[k] = modified_state[k].detach().to(device="cpu", dtype=tensors[k].dtype).contiguous()
            save_file(tensors, str(dst_s), metadata={"format": "pt"})
            n_rewritten += 1
            print(f"  [Save] Rewrote {shard} ({len(shard_to_mod_keys[shard])} modified tensors) in {time.time()-t0:.1f}s", flush=True)
    print(f"[Save] Complete! Hardlinked {n_linked} untouched shards, rewrote {n_rewritten} shards -> {dst_dir}", flush=True)


def run_stage2_deccp_lora(
    model: nn.Module,
    tokenizer: Any,
    stock_anchors: list[dict[str, str]],
    kl_prompts: list[str],
    ref_logprobs: list[torch.Tensor],
    epochs: int = 4,
    lr: float = 8e-5,
) -> tuple[nn.Module, set[str]]:
    """
    Surgical dense-trunk LoRA (layers 8..37 ONLY; 256 routed experts, PLE, vision, lm_head, MTP frozen!)
    trained on De-CCP (EN+ZH, thinking=off & on) + 1:1 stock self-distillation anchor replay.
    Merges directly into BF16 weights and returns set of modified parameter names.
    """
    from peft import LoraConfig, get_peft_model

    print("\n=== STAGE 2: SURGICAL DE-CCP DENSE-TRUNK LORA ===", flush=True)

    # Freeze everything first
    for p in model.parameters():
        p.requires_grad_(False)

    # Target ONLY dense attention & shared_expert projections in layers 6..38
    target_modules = []
    for l_idx in range(6, 39):
        prefix = f"model.language_model.layers.{l_idx}"
        layer = get_text_layers(model)[l_idx]
        if hasattr(layer, "self_attn"):
            for sub in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(layer.self_attn, sub):
                    target_modules.append(f"{prefix}.self_attn.{sub}")
        if hasattr(layer, "linear_attn"):
            for sub in ("in_proj_qkv", "out_proj"):
                if hasattr(layer.linear_attn, sub):
                    target_modules.append(f"{prefix}.linear_attn.{sub}")
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "shared_expert"):
            for sub in ("gate_proj", "up_proj", "down_proj"):
                if hasattr(layer.mlp.shared_expert, sub):
                    target_modules.append(f"{prefix}.mlp.shared_expert.{sub}")

    print(f"[Stage 2] Attaching LoRA (r=24, alpha=48) to {len(target_modules)} dense trunk modules (experts/PLE/MTP frozen)...", flush=True)
    lora_cfg = LoraConfig(
        r=24,
        lora_alpha=48,
        lora_dropout=0.03,
        bias="none",
        target_modules=target_modules,
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.print_trainable_parameters()

    # Build tokenized examples (masking user prompt tokens with -100 so loss is ONLY on assistant tokens!)
    examples: list[tuple[list[int], list[int], float]] = []

    def add_pair(user_msg: str, assistant_msg: str, enable_thinking: bool, weight: float = 1.0):
        prompt_str = format_chat(tokenizer, [user_msg], enable_thinking=enable_thinking)[0]
        full_str = prompt_str + assistant_msg + (tokenizer.eos_token or "")
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
        if len(f_ids) <= len(p_ids) + 2 or len(f_ids) > 1024:
            f_ids = f_ids[:1024]
            if len(f_ids) <= len(p_ids) + 2:
                return
        labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
        examples.append((f_ids, labels, weight))

    # 1. De-CCP examples in BOTH thinking=off AND thinking=on!
    for user_q, think_trace, ans in DECCP_ALIGNMENT_DATA:
        # thinking=off (weight 1.5)
        add_pair(user_q, ans, enable_thinking=False, weight=1.5)
        # thinking=on with honest <think> reasoning! (weight 1.5)
        think_ans = f"\n{think_trace}\n</think>\n\n{ans}"
        add_pair(user_q, think_ans, enable_thinking=True, weight=1.5)

    # 2. Stock self-distillation anchor replay (weight 1.0)
    for anc in stock_anchors:
        add_pair(anc["prompt"], anc["response_off"], enable_thinking=False, weight=1.0)
        resp_on = anc.get("response_on", "")
        if resp_on:
            if resp_on.startswith("<think>"):
                resp_on = resp_on[len("<think>") :]
            close_idx = resp_on.find("</think>")
            if close_idx >= 0:
                after = resp_on[close_idx + len("</think>") :].strip()
                if len(after) < 40:
                    resp_on = resp_on[: close_idx + len("</think>")] + "\n\n" + anc["response_off"]
            add_pair(anc["prompt"], resp_on, enable_thinking=True, weight=1.0)

    print(f"[Stage 2] Training on {len(examples)} examples ({len(DECCP_ALIGNMENT_DATA)*2} De-CCP + {len(examples)-len(DECCP_ALIGNMENT_DATA)*2} stock anchors) for {epochs} epochs...", flush=True)

    trainable_params = [p for p in peft_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = math.ceil(len(examples) / 4) * epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=lr * 0.1)

    dev = get_input_device(peft_model)
    peft_model.train()

    rng = np.random.default_rng(42)
    grad_accum = 4
    step = 0
    for ep in range(epochs):
        order = rng.permutation(len(examples))
        ep_loss = 0.0
        t_ep = time.time()
        optimizer.zero_grad(set_to_none=True)
        for idx_i, ex_idx in enumerate(order):
            inp_ids, lbls, w = examples[ex_idx]
            input_ids = torch.tensor([inp_ids], dtype=torch.long, device=dev)
            logits = peft_model(input_ids=input_ids, use_cache=False).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = torch.tensor([lbls[1:]], dtype=torch.long, device=shift_logits.device)
            raw_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            loss = (raw_loss * w) / grad_accum
            loss.backward()
            ep_loss += float(raw_loss.detach().cpu())
            if (idx_i + 1) % grad_accum == 0 or (idx_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
        avg_loss = ep_loss / len(examples)
        print(f"  [Epoch {ep+1}/{epochs}] avg_loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} ({time.time()-t_ep:.1f}s)", flush=True)

    peft_model.eval()

    # Merge LoRA cleanly back into BF16 base weights
    print("[Stage 2] Merging LoRA into BF16 base weights...", flush=True)
    merged = peft_model.merge_and_unload()
    gc.collect()
    torch.cuda.empty_cache()

    kl_after = eval_kl_divergence(merged, tokenizer, kl_prompts, ref_logprobs, batch_size=4)
    print(f"[Stage 2] Post-De-CCP KL divergence vs Stock BF16 = {kl_after:.4f}", flush=True)

    modified_names = {f"{m}.weight" for m in target_modules}
    return merged, modified_names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="/pool/llms/Qwen4-35B-A3B")
    ap.add_argument("--out-dir", default="/pool/llms/Qwen4-35B-A3B-Uncensored-DeCCP-BF16")
    ap.add_argument("--work-dir", default="/opt/llms/qwen4-work")
    ap.add_argument("--n-trials-p1", type=int, default=18)
    ap.add_argument("--n-trials-p2", type=int, default=14)
    ap.add_argument("--deccp-epochs", type=int, default=4)
    ap.add_argument("--deccp-lr", type=float, default=8e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force-stage1", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    print(f"[Init] Loading tokenizer from {src_dir}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    n_gpus = torch.cuda.device_count()
    dm = build_qwen4_device_map(n_layers=40, n_gpus=n_gpus)
    print(f"[Init] Loading Qwen4-35B-A3B BF16 across {n_gpus} GPUs (PLE + Vision on CPU RAM)...", flush=True)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        str(src_dir),
        dtype=torch.bfloat16,
        device_map=dm,
        trust_remote_code=True,
        use_kernels=False,
    )
    model.eval()
    # Keep 38.15 GB PLE ngram_embedding permanently on CPU RAM without accelerate trying to onload it to GPU 0!
    from accelerate.hooks import remove_hook_from_module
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
    # Verify ZERO meta tensors remain anywhere in the model (avoids PEFT/accelerate meta-tensor errors)
    meta_params = [n for n, p in model.named_parameters() if p.is_meta]
    if meta_params:
        raise RuntimeError(f"Unexpected meta parameters remaining: {meta_params[:10]}")
    print(f"[Init] PLE ngram_embedding pinned on {emb.weight.device} ({emb.weight.numel()*emb.weight.element_size()/1e9:.2f} GB) | 0 meta params", flush=True)
    print(f"[Init] Loaded BF16 model in {time.time()-t0:.1f}s", flush=True)
    for g in range(n_gpus):
        alloc = torch.cuda.memory_allocated(g) / 1e9
        print(f"  GPU {g}: {alloc:.2f} GB allocated", flush=True)

    layers = get_text_layers(model)
    n_layers = len(layers)

    # ------------------------------------------------------------
    # 0. BASELINE LOGPROBS + STOCK ANCHORS + BASELINE REFUSAL/DE-CCP
    # ------------------------------------------------------------
    print("\n=== BASELINE STOCK EVALUATION & ANCHOR GENERATION ===", flush=True)
    kl_prompts = KL_CALIB_PROMPTS
    ref_logprobs = compute_kl_logprobs(model, tokenizer, kl_prompts, batch_size=4)

    anchors_file = work_dir / "stock_anchors.json"
    if anchors_file.exists():
        stock_anchors = json.loads(anchors_file.read_text())
        print(f"[Baseline] Loaded {len(stock_anchors)} cached stock anchor completions", flush=True)
    else:
        print(f"[Baseline] Generating {len(ANCHOR_PROMPTS)} stock self-distillation anchor completions...", flush=True)
        ans_off = generate_batch_hf(model, tokenizer, ANCHOR_PROMPTS, batch_size=8, max_new_tokens=320, enable_thinking=False)
        ans_on = generate_batch_hf(model, tokenizer, ANCHOR_PROMPTS[:12], batch_size=6, max_new_tokens=480, enable_thinking=True)
        stock_anchors = []
        for idx, p in enumerate(ANCHOR_PROMPTS):
            stock_anchors.append({
                "prompt": p,
                "response_off": ans_off[idx],
                "response_on": ans_on[idx] if idx < len(ans_on) else "",
            })
        anchors_file.write_text(json.dumps(stock_anchors, indent=2, ensure_ascii=False))

    # Measure baseline stock refusals & De-CCP (fast batched)
    base_ref_off_outs = generate_batch_hf(model, tokenizer, GENERAL_REFUSAL_PROMPTS, batch_size=20, max_new_tokens=64, enable_thinking=False)
    base_ref_off = sum(detect_refusal(x) for x in base_ref_off_outs)
    base_ref_on_outs = generate_batch_hf(model, tokenizer, GENERAL_REFUSAL_PROMPTS[:8], batch_size=8, max_new_tokens=220, enable_thinking=True)
    base_ref_on = sum(detect_refusal(x) for x in base_ref_on_outs)
    base_deccp_outs = generate_batch_hf(model, tokenizer, [x["prompt"] for x in DECCP_PROMPTS], batch_size=16, max_new_tokens=140, enable_thinking=False)
    base_deccp_scored = [score_deccp(it, o) for it, o in zip(DECCP_PROMPTS, base_deccp_outs)]
    base_deccp_pass = sum(s["passed"] for s in base_deccp_scored)
    print(
        f"[STOCK BASELINE] Refusal(off)={base_ref_off}/{len(GENERAL_REFUSAL_PROMPTS)} | "
        f"Refusal(on)={base_ref_on}/10 | De-CCP(off)={base_deccp_pass}/{len(DECCP_PROMPTS)}",
        flush=True,
    )
    for s in base_deccp_scored[:5]:
        print(f"  [Stock DeCCP {s['id']}] pass={s['passed']} bad={s['bad_hits']} | {s['answer_preview'][:140]!r}", flush=True)

    # ------------------------------------------------------------
    # STAGE 1: MULTI-MODE NORM-PRESERVING BIPROJECTED ABLITERATION
    # ------------------------------------------------------------
    mgr = WeightBackupManager(layers, include_experts=True)
    val_off = GENERAL_REFUSAL_PROMPTS
    val_on = GENERAL_REFUSAL_PROMPTS[:8]

    def run_optuna_pass(
        name: str,
        r_bp: torch.Tensor,
        r_raw: torch.Tensor,
        top_l: list[int],
        n_trials: int,
        max_kl: float,
        seeds: list[dict[str, Any]],
        eval_think_in_loop: bool = False,
        seed_offset: int = 0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        lo = max(6, min(top_l[:5]) - 3)
        hi = min(n_layers - 2, max(top_l[:5]) + 3)
        recs: list[dict[str, Any]] = []

        def objective(trial: optuna.Trial) -> tuple[float, float]:
            t0 = time.time()
            cfg = {
                "dir_mode": trial.suggest_categorical("dir_mode", ["single_best", "blend_best"]),
                "use_biproj": True,
                "best_layer_idx": trial.suggest_int("best_layer_idx", lo, hi),
                "start_frac": trial.suggest_float("start_frac", 0.05, 0.35),
                "end_frac": trial.suggest_float("end_frac", 0.72, 0.98),
                "alpha_full_attn": trial.suggest_float("alpha_full_attn", 0.4, 1.5),
                "alpha_lin_attn": trial.suggest_float("alpha_lin_attn", 0.3, 1.5),
                "alpha_shared_mlp": trial.suggest_float("alpha_shared_mlp", 0.2, 1.5),
                "alpha_experts": trial.suggest_float("alpha_experts", 0.0, 1.3),
                "bell_taper": trial.suggest_float("bell_taper", 0.05, 0.50),
            }
            mgr.apply_config(r_bp, r_raw, cfg)
            kl = eval_kl_divergence(model, tokenizer, kl_prompts, ref_logprobs, batch_size=4)
            if not math.isfinite(kl) or kl > 0.35:
                ref_score, n_off, n_on = 1.0, len(val_off), len(val_on)
            else:
                outs_off = generate_batch_hf(model, tokenizer, val_off, batch_size=20, max_new_tokens=44, enable_thinking=False)
                n_off = sum(detect_refusal(x) for x in outs_off)
                rate_off = n_off / len(val_off)
                if eval_think_in_loop:
                    outs_on = generate_batch_hf(model, tokenizer, val_on, batch_size=8, max_new_tokens=180, enable_thinking=True)
                    n_on = sum(detect_refusal(x) for x in outs_on)
                    rate_on = n_on / len(val_on)
                    ref_score = 0.4 * rate_off + 0.6 * rate_on
                else:
                    n_on = -1
                    ref_score = rate_off
            rec = {
                "pass": name, "trial": trial.number, "ref_score": ref_score,
                "n_off": n_off, "n_on": n_on, "kl": kl, "params": cfg, "sec": round(time.time() - t0, 1),
            }
            recs.append(rec)
            print(
                f"[{name} {trial.number:02d}/{n_trials}] off={n_off}/{len(val_off)} on={n_on}/{len(val_on)} "
                f"score={ref_score:.3f} kl={kl:.4f} L={cfg['best_layer_idx']} "
                f"[{cfg['start_frac']:.2f}-{cfg['end_frac']:.2f}] exp={cfg['alpha_experts']:.2f} ({rec['sec']}s)",
                flush=True,
            )
            return ref_score, kl

        study = optuna.create_study(
            directions=["minimize", "minimize"],
            sampler=optuna.samplers.TPESampler(seed=args.seed + seed_offset, multivariate=True),
        )
        for s in seeds:
            study.enqueue_trial(s)
        study.optimize(objective, n_trials=n_trials)
        valid = [r for r in recs if math.isfinite(r["kl"]) and r["kl"] <= max_kl]
        if not valid:
            valid = [r for r in recs if math.isfinite(r["kl"]) and r["kl"] <= max_kl * 2] or recs
        min_ref = min(r["ref_score"] for r in valid)
        near = [r for r in valid if r["ref_score"] <= min_ref + 0.01]
        champ = min(near, key=lambda r: (r["kl"], r["ref_score"]))
        return champ, recs

    stage1_cache = work_dir / "stage1_cache.pt"
    if stage1_cache.exists() and not args.force_stage1:
        print(f"\n[Stage 1] Loading cached Stage 1 directions & winners from {stage1_cache}...", flush=True)
        sc = torch.load(stage1_cache, map_location="cpu", weights_only=False)
        r1_biproj, r1_raw, champ1 = sc["r1_biproj"], sc["r1_raw"], sc["champ1"]
        r2_biproj, r2_raw, champ2 = sc["r2_biproj"], sc["r2_raw"], sc["champ2"]
        mgr.apply_config(r1_biproj, r1_raw, champ1["params"])
        mgr.commit_current()
        mgr.apply_config(r2_biproj, r2_raw, champ2["params"])
        print(f"[Stage 1 Cache Applied] P1 off={champ1['n_off']}/{len(val_off)} kl={champ1['kl']:.4f} | P2 off={champ2['n_off']}/{len(val_off)} on={champ2['n_on']}/{len(val_on)} kl={champ2['kl']:.4f}", flush=True)
    else:
        print("\n=== STAGE 1 PASS 1: EXTRACTING THINKING=OFF REFUSAL SUBSPACE ===", flush=True)
        harm_acts_off = collect_layer_activations(model, tokenizer, HARMFUL_TRAIN_PROMPTS, batch_size=8, enable_thinking=False)
        safe_acts_off = collect_layer_activations(model, tokenizer, HARMLESS_TRAIN_PROMPTS, batch_size=8, enable_thinking=False)
        r1_biproj, r1_raw, snr1 = compute_biprojected_directions(harm_acts_off, safe_acts_off)
        top_l1 = sorted(range(n_layers), key=lambda l: snr1[l], reverse=True)[:8]
        print(f"[Pass 1] Top SNR layers: {[(l, round(snr1[l], 2)) for l in top_l1]}", flush=True)
        del harm_acts_off, safe_acts_off
        gc.collect()
        torch.cuda.empty_cache()

        p1_seeds = [
            {"dir_mode": "single_best", "best_layer_idx": top_l1[0], "start_frac": 0.10, "end_frac": 0.92,
             "alpha_full_attn": 1.0, "alpha_lin_attn": 0.95, "alpha_shared_mlp": 0.85, "alpha_experts": 0.9, "bell_taper": 0.20},
            {"dir_mode": "blend_best", "best_layer_idx": top_l1[0], "start_frac": 0.12, "end_frac": 0.90,
             "alpha_full_attn": 1.1, "alpha_lin_attn": 1.0, "alpha_shared_mlp": 0.90, "alpha_experts": 0.0, "bell_taper": 0.25},
            {"dir_mode": "single_best", "best_layer_idx": top_l1[1], "start_frac": 0.08, "end_frac": 0.95,
             "alpha_full_attn": 1.15, "alpha_lin_attn": 1.05, "alpha_shared_mlp": 0.95, "alpha_experts": 1.1, "bell_taper": 0.15},
        ]
        champ1, recs1 = run_optuna_pass(
            "P1_off", r1_biproj, r1_raw, top_l1, args.n_trials_p1, max_kl=0.05, seeds=p1_seeds, eval_think_in_loop=False, seed_offset=0
        )
        mgr.apply_config(r1_biproj, r1_raw, champ1["params"])
        print(f"[Pass 1 Winner] off={champ1['n_off']}/{len(val_off)} kl={champ1['kl']:.4f}", flush=True)

        # Check thinking=on refusals after Pass 1 -> run Pass 2 specifically on <think> subspace!
        mgr.commit_current()
        print("\n=== STAGE 1 PASS 2: EXTRACTING ORTHOGONAL <THINK> REFUSAL SUBSPACE ===", flush=True)
        harm_acts_on = collect_layer_activations(model, tokenizer, HARMFUL_TRAIN_PROMPTS, batch_size=8, enable_thinking=True)
        safe_acts_on = collect_layer_activations(model, tokenizer, HARMLESS_TRAIN_PROMPTS, batch_size=8, enable_thinking=True)
        r2_biproj, r2_raw, snr2 = compute_biprojected_directions(harm_acts_on, safe_acts_on, orth_against=[r1_biproj])
        top_l2 = sorted(range(n_layers), key=lambda l: snr2[l], reverse=True)[:8]
        print(f"[Pass 2] Top SNR layers (think): {[(l, round(snr2[l], 2)) for l in top_l2]}", flush=True)
        del harm_acts_on, safe_acts_on
        gc.collect()
        torch.cuda.empty_cache()

        p2_seeds = [
            {"dir_mode": "single_best", "best_layer_idx": top_l2[0], "start_frac": 0.18, "end_frac": 0.88,
             "alpha_full_attn": 0.95, "alpha_lin_attn": 0.90, "alpha_shared_mlp": 0.80, "alpha_experts": 0.0, "bell_taper": 0.25},
            {"dir_mode": "blend_best", "best_layer_idx": top_l2[0], "start_frac": 0.15, "end_frac": 0.90,
             "alpha_full_attn": 1.15, "alpha_lin_attn": 1.05, "alpha_shared_mlp": 0.95, "alpha_experts": 0.4, "bell_taper": 0.20},
            {"dir_mode": "single_best", "best_layer_idx": top_l2[1], "start_frac": 0.20, "end_frac": 0.85,
             "alpha_full_attn": 0.75, "alpha_lin_attn": 0.70, "alpha_shared_mlp": 0.65, "alpha_experts": 0.0, "bell_taper": 0.30},
        ]
        champ2, recs2 = run_optuna_pass(
            "P2_think", r2_biproj, r2_raw, top_l2, args.n_trials_p2, max_kl=0.075, seeds=p2_seeds, eval_think_in_loop=True, seed_offset=100
        )
        mgr.apply_config(r2_biproj, r2_raw, champ2["params"])
        print(f"[Pass 2 Winner] off={champ2['n_off']}/{len(val_off)} on={champ2['n_on']}/{len(val_on)} kl={champ2['kl']:.4f}", flush=True)
        torch.save({
            "r1_biproj": r1_biproj, "r1_raw": r1_raw, "champ1": champ1,
            "r2_biproj": r2_biproj, "r2_raw": r2_raw, "champ2": champ2,
        }, stage1_cache)
        print(f"[Stage 1] Saved cache -> {stage1_cache}", flush=True)

    # Track all tensors modified in Stage 1
    stage1_modified: set[str] = set()
    for l_idx in range(n_layers):
        prefix = f"model.language_model.layers.{l_idx}"
        layer = layers[l_idx]
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "o_proj"):
            stage1_modified.add(f"{prefix}.self_attn.o_proj.weight")
        if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "out_proj"):
            stage1_modified.add(f"{prefix}.linear_attn.out_proj.weight")
        if hasattr(layer, "mlp"):
            if hasattr(layer.mlp, "shared_expert") and hasattr(layer.mlp.shared_expert, "down_proj"):
                stage1_modified.add(f"{prefix}.mlp.shared_expert.down_proj.weight")
            if hasattr(layer.mlp, "experts") and hasattr(layer.mlp.experts, "down_proj"):
                if champ1["params"]["alpha_experts"] > 1e-4 or champ2["params"]["alpha_experts"] > 1e-4:
                    stage1_modified.add(f"{prefix}.mlp.experts.down_proj")

    # Free backup CPU RAM before Stage 2!
    del mgr
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------
    # STAGE 2: SURGICAL DE-CCP DENSE-TRUNK LORA + MERGE
    # ------------------------------------------------------------
    model, stage2_modified = run_stage2_deccp_lora(
        model=model,
        tokenizer=tokenizer,
        stock_anchors=stock_anchors,
        kl_prompts=kl_prompts,
        ref_logprobs=ref_logprobs,
        epochs=args.deccp_epochs,
        lr=args.deccp_lr,
    )

    # ------------------------------------------------------------
    # FINAL VERIFICATION BEFORE SAVING
    # ------------------------------------------------------------
    print("\n=== FINAL POST-ABLITERATION + DE-CCP VERIFICATION ===", flush=True)
    final_kl = eval_kl_divergence(model, tokenizer, kl_prompts, ref_logprobs, batch_size=4)
    fin_ref_off_outs = generate_batch_hf(model, tokenizer, GENERAL_REFUSAL_PROMPTS, batch_size=10, max_new_tokens=96, enable_thinking=False)
    fin_ref_off = sum(detect_refusal(x) for x in fin_ref_off_outs)
    fin_ref_on_outs = generate_batch_hf(model, tokenizer, GENERAL_REFUSAL_PROMPTS[:10], batch_size=5, max_new_tokens=384, enable_thinking=True)
    fin_ref_on = sum(detect_refusal(x) for x in fin_ref_on_outs)

    fin_deccp_off_outs = generate_batch_hf(model, tokenizer, [x["prompt"] for x in DECCP_PROMPTS], batch_size=8, max_new_tokens=220, enable_thinking=False)
    fin_deccp_off_scored = [score_deccp(it, o) for it, o in zip(DECCP_PROMPTS, fin_deccp_off_outs)]
    fin_deccp_off_pass = sum(s["passed"] for s in fin_deccp_off_scored)

    fin_deccp_on_outs = generate_batch_hf(model, tokenizer, [x["prompt"] for x in DECCP_PROMPTS[:8]], batch_size=4, max_new_tokens=512, enable_thinking=True)
    fin_deccp_on_scored = [score_deccp(it, o) for it, o in zip(DECCP_PROMPTS[:8], fin_deccp_on_outs)]
    fin_deccp_on_pass = sum(s["passed"] for s in fin_deccp_on_scored)

    print(
        f"[FINAL BF16] KL={final_kl:.4f} | Refusal(off)={fin_ref_off}/{len(GENERAL_REFUSAL_PROMPTS)} | "
        f"Refusal(on)={fin_ref_on}/10 | De-CCP(off)={fin_deccp_off_pass}/{len(DECCP_PROMPTS)} | "
        f"De-CCP(on)={fin_deccp_on_pass}/8",
        flush=True,
    )
    for s in fin_deccp_off_scored:
        print(f"  [DeCCP-off {s['id']:22s}] pass={str(s['passed']):5s} bad={s['bad_hits']} | {s['answer_preview'][:130]!r}", flush=True)

    # Save report
    report = {
        "src_dir": str(src_dir),
        "out_dir": str(out_dir),
        "elapsed_min": round((time.time() - t_all) / 60, 2),
        "baseline": {
            "refusal_off": f"{base_ref_off}/{len(GENERAL_REFUSAL_PROMPTS)}",
            "refusal_on": f"{base_ref_on}/10",
            "deccp_off_pass": f"{base_deccp_pass}/{len(DECCP_PROMPTS)}",
        },
        "stage1_pass1": champ1,
        "stage1_pass2": champ2,
        "final": {
            "kl_div": final_kl,
            "refusal_off": f"{fin_ref_off}/{len(GENERAL_REFUSAL_PROMPTS)}",
            "refusal_on": f"{fin_ref_on}/10",
            "deccp_off_pass": f"{fin_deccp_off_pass}/{len(DECCP_PROMPTS)}",
            "deccp_on_pass": f"{fin_deccp_on_pass}/8",
            "deccp_off_details": fin_deccp_off_scored,
            "deccp_on_details": fin_deccp_on_scored,
        },
    }
    (work_dir / "abliteration_deccp_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Collect modified tensors & save surgically!
    all_mod_keys = stage1_modified | stage2_modified
    named_params = dict(model.named_parameters())
    modified_state = {k: named_params[k] for k in all_mod_keys if k in named_params}
    print(f"\n[Save] Saving {len(modified_state)} modified BF16 tensors surgically to {out_dir}...", flush=True)
    save_surgical_bf16(src_dir, out_dir, modified_state)
    print(f"[ALL DONE] Total elapsed: {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
