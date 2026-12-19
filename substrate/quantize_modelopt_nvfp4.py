#!/usr/bin/env python3
"""
Fast GPU-Accelerated ModelOpt NVFP4 + FP8-PLE Quantizer for Qwen4-35B-A3B
Produces a 100% SGLang / ModelOpt-0.48.0 compatible checkpoint matching RadixArk/Qwen4-35B-A3B-NVFP4:
  - All 40 layers x 256 routed MoE experts (gate_proj, up_proj, down_proj) -> NVFP4 (FP4 E2M1 + FP8 E4M3 group-16 scales + FP32 scale_2)
  - 20B PLE n-gram embedding table (layers.1.ple.ple_embedding.ngram_embedding.shard_0..127) -> FP8 E4M3 + shared weight_scale
  - Dense trunk (self_attn, linear_attn, shared_expert, hyper_connection, embed_tokens, lm_head, visual, mtp) -> UNCHANGED BF16!
    (Preserves 100% of our dense-trunk De-CCP + abliteration precision while cutting MoE expert traffic 4x vs BF16 / 2x vs FP8!)
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from modelopt.torch.quantization.qtensor import NVFP4QTensor


def quantize_nvfp4_2d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a 2D [out, in] BF16 weight matrix to ModelOpt NVFP4 (block_size=16)."""
    q, sf, sf2 = NVFP4QTensor.quantize(w, block_size=16)
    q_u8 = q._quantized_data.detach().cpu().contiguous()
    sf_fp8 = sf.detach().cpu().contiguous()
    sf2_fp32 = sf2.detach().float().cpu().reshape(())
    # Marlin W4A16 uses BF16 activations; input_scale is a benign unit scalar matching ModelOpt schema
    in_scale = torch.tensor(1.0, dtype=torch.float32)
    return q_u8, sf_fp8, sf2_fp32, in_scale


def build_quant_config(num_layers: int = 40) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build exact ModelOpt MIXED_PRECISION config for config.json and hf_quant_config.json."""
    expert_targets = [f"model.language_model.layers.{i}.mlp.experts" for i in range(num_layers)]
    ple_target = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    quantized_layers = {t: {"quant_algo": "NVFP4", "group_size": 16} for t in expert_targets}
    quantized_layers[ple_target] = {"quant_algo": "FP8"}

    ignore = [
        "lm_head",
        "model.language_model.embed_tokens",
        "model.language_model.hyper_connection_mixer*",
        "model.visual*",
        "mtp*",
    ]
    for i in range(num_layers):
        p = f"model.language_model.layers.{i}"
        ignore.extend([
            f"{p}.attn_hyper_connection*",
            f"{p}.mlp_hyper_connection*",
            f"{p}.mlp.gate",
            f"{p}.mlp.shared_expert*",
            f"{p}.mlp.shared_expert_gate",
        ])
        if (i + 1) % 4 == 0:
            ignore.append(f"{p}.self_attn*")
        else:
            ignore.append(f"{p}.linear_attn*")
        if i == 1:
            ignore.extend([
                f"{p}.ple.conv1d",
                f"{p}.ple.key_proj",
                f"{p}.ple.value_proj",
                f"{p}.ple.norm_*",
            ])

    qc_config_json = {
        "config_groups": {
            "group_0": {
                "input_activations": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "weights": {"dynamic": False, "num_bits": 4, "type": "float", "group_size": 16},
                "targets": expert_targets,
            },
            "group_1": {
                "input_activations": {"dynamic": False, "num_bits": 8, "type": "float"},
                "weights": {"dynamic": False, "num_bits": 8, "type": "float"},
                "targets": [ple_target],
            },
        },
        "quantized_layers": quantized_layers,
        "ignore": ignore,
        "quant_algo": "MIXED_PRECISION",
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "quant_method": "modelopt",
    }

    hf_quant_cfg = {
        "producer": {"name": "modelopt", "version": "0.48.0"},
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": quantized_layers,
        },
    }
    return qc_config_json, hf_quant_cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="/pool/llms/Qwen4-35B-A3B-Uncensored-DeCCP-BF16")
    ap.add_argument("--dst-dir", default="/pool/llms/Qwen4-35B-A3B-Uncensored-DeCCP-NVFP4")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t_all = time.time()
    src = Path(args.src_dir)
    dst = Path(args.dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    # Copy non-safetensors files
    for item in src.iterdir():
        if item.name.startswith(".") or item.suffix == ".safetensors" or item.name == "model.safetensors.index.json":
            continue
        tgt = dst / item.name
        if item.is_dir():
            if tgt.exists():
                shutil.rmtree(tgt)
            shutil.copytree(item, tgt)
        else:
            shutil.copy2(item, tgt)

    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]

    # Pass 1: find global amax across all 128 PLE shards so they share one exact FP8 scale!
    ple_prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
    ple_shards = sorted({weight_map[k] for k in weight_map if k.startswith(ple_prefix)})
    print(f"[PLE] Scanning global amax across {len(ple_shards)} shards containing PLE embeddings...", flush=True)
    ple_amax = 0.0
    for s in ple_shards:
        st = load_file(str(src / s), device="cpu")
        for k, v in st.items():
            if k.startswith(ple_prefix):
                m = float(v.float().abs().max())
                if m > ple_amax:
                    ple_amax = m
        del st
    ple_scale = max(ple_amax / 448.0, 1e-8)
    print(f"[PLE] Global amax={ple_amax:.6f}, FP8 scale={ple_scale:.6e}", flush=True)

    # Pass 2: stream every shard, quantize routed experts -> NVFP4 and PLE -> FP8, pack into ~4.5 GB output shards!
    all_src_shards = sorted(set(weight_map.values()))
    out_buf: dict[str, torch.Tensor] = {}
    out_bytes = 0
    max_shard_bytes = int(4.6 * 1024**3)
    out_shards: list[tuple[str, dict[str, torch.Tensor]]] = []
    final_weight_map: dict[str, str] = {}
    total_out_bytes = 0
    shard_idx = 0

    # Add shared PLE weight_scale buffer
    ple_scale_key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale"
    out_buf[ple_scale_key] = torch.tensor([ple_scale], dtype=torch.bfloat16)
    out_bytes += 2

    def flush_shard():
        nonlocal out_buf, out_bytes, shard_idx, total_out_bytes
        if not out_buf:
            return
        shard_idx += 1
        fname = f"model-{shard_idx:05d}-of-NNNNN.safetensors"
        tmp_path = dst / fname
        save_file(out_buf, str(tmp_path), metadata={"format": "pt"})
        for k, t in out_buf.items():
            final_weight_map[k] = fname
            total_out_bytes += t.numel() * t.element_size()
        print(f"  [Flush] Wrote shard #{shard_idx} ({out_bytes/1e9:.2f} GB, {len(out_buf)} tensors)", flush=True)
        out_buf = {}
        out_bytes = 0

    dev = torch.device(args.device)
    for si, s in enumerate(all_src_shards, 1):
        t0 = time.time()
        st = load_file(str(src / s), device="cpu")
        n_exp_layers = 0
        n_ple = 0
        for k, v in st.items():
            # 1. Routed MoE experts (only language model layers, keep MTP BF16!)
            if k.startswith("model.language_model.layers.") and k.endswith(".mlp.experts.gate_up_proj"):
                # v: [256, 2*inter, hidden] -> quantize gate+up JOINTLY so w1_weight_scale_2 == w3_weight_scale_2!
                base = k[: -len("gate_up_proj")]
                n_exp, two_inter, hid = v.shape
                inter = two_inter // 2
                v_gpu = v.to(dev)
                for e in range(n_exp):
                    q_u8, sf_fp8, sf2_fp32, in_s = quantize_nvfp4_2d(v_gpu[e])
                    for sub_name, r0, r1 in (("gate_proj", 0, inter), ("up_proj", inter, two_inter)):
                        p = f"{base}{e}.{sub_name}"
                        out_buf[f"{p}.weight"] = q_u8[r0:r1].contiguous()
                        out_buf[f"{p}.weight_scale"] = sf_fp8[r0:r1].contiguous()
                        out_buf[f"{p}.weight_scale_2"] = sf2_fp32.clone()
                        out_buf[f"{p}.input_scale"] = in_s.clone()
                        out_bytes += (r1 - r0) * (q_u8.shape[1] + sf_fp8.shape[1]) + 8
                del v_gpu
                n_exp_layers += 1
            elif k.startswith("model.language_model.layers.") and k.endswith(".mlp.experts.down_proj"):
                # v: [256, hidden, inter]
                base = k[: -len("down_proj")]
                n_exp = v.shape[0]
                v_gpu = v.to(dev)
                for e in range(n_exp):
                    q_u8, sf_fp8, sf2_fp32, in_s = quantize_nvfp4_2d(v_gpu[e])
                    p = f"{base}{e}.down_proj"
                    out_buf[f"{p}.weight"] = q_u8
                    out_buf[f"{p}.weight_scale"] = sf_fp8
                    out_buf[f"{p}.weight_scale_2"] = sf2_fp32
                    out_buf[f"{p}.input_scale"] = in_s
                    out_bytes += q_u8.numel() + sf_fp8.numel() + 8
                del v_gpu
                n_exp_layers += 1
            # 2. PLE n-gram table -> FP8 E4M3
            elif k.startswith(ple_prefix):
                v_fp8 = (v.to(dev).float() / ple_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).cpu().contiguous()
                out_buf[k] = v_fp8
                out_bytes += v_fp8.numel()
                n_ple += 1
            # 3. Everything else (dense trunk, attention, shared_expert, HC, embed, lm_head, visual, mtp) -> BF16
            else:
                out_buf[k] = v.contiguous()
                out_bytes += v.numel() * v.element_size()

            if out_bytes >= max_shard_bytes:
                flush_shard()
        del st
        torch.cuda.empty_cache()
        print(f"[{si:2d}/{len(all_src_shards)}] Processed {s} (exp_tensors={n_exp_layers}, ple={n_ple}) in {time.time()-t0:.1f}s", flush=True)

    flush_shard()

    # Rename shards with final shard count
    n_total = shard_idx
    renamed_map = {}
    for idx in range(1, n_total + 1):
        old_name = f"model-{idx:05d}-of-NNNNN.safetensors"
        new_name = f"model-{idx:05d}-of-{n_total:05d}.safetensors"
        (dst / old_name).rename(dst / new_name)
    for k, v in final_weight_map.items():
        renamed_map[k] = v.replace("NNNNN", f"{n_total:05d}")

    (dst / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total_out_bytes}, "weight_map": renamed_map}, indent=2)
    )

    # Update config.json and write hf_quant_config.json
    cfg = json.loads((dst / "config.json").read_text())
    qc_cfg, hf_qc = build_quant_config(num_layers=40)
    cfg["quantization_config"] = qc_cfg
    if "text_config" in cfg:
        cfg["text_config"]["ple_embedding_dtype"] = "float8_e4m3fn"
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    (dst / "hf_quant_config.json").write_text(json.dumps(hf_qc, indent=2))

    print(f"[QUANT DONE] {n_total} shards, {total_out_bytes/1e9:.2f} GB -> {dst} in {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
