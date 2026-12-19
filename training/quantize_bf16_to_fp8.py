#!/usr/bin/env python3
"""
Convert a BF16 Qwen4 MoE checkpoint to FP8 e4m3 per-channel quantized safetensors.

Usage:
  python quantize_bf16_to_fp8.py --input /pool/llms/Qwen4-35B-A3B-SelfTrained-oracle_r1235_sft-BF16 \
                                  --output /opt/llms/Qwen4-35B-A3B-FP8 \
                                  [--group-size 0]   # 0 = per-channel, >0 = per-group

Produces:
  - model-*.safetensors with FP8 e4m3 weight tensors + FP32 scales
  - model.safetensors.index.json
  - config.json (copied, quantization metadata added)
  - hf_quant_config.json
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


def quantize_tensor(w: torch.Tensor, group_size: int = 0):
    """Quantize a 2D tensor to FP8 e4m3 with per-channel or per-group scales."""
    w = w.to(torch.float32)
    if group_size <= 0:
        # Per-output-row (per-channel) scale
        scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 448.0
        w_q = (w / scale).to(torch.float8_e4m3fn)
        return w_q, scale.to(torch.float32)
    else:
        # Per-group scale along input dimension
        out_dim, in_dim = w.shape
        w_r = w.reshape(out_dim, in_dim // group_size, group_size)
        scale = w_r.abs().amax(dim=2, keepdim=True).clamp(min=1e-8) / 448.0
        w_q = (w_r / scale).to(torch.float8_e4m3fn).reshape(out_dim, in_dim)
        return w_q, scale.squeeze(2).to(torch.float32)


def convert_checkpoint(input_dir: str, output_dir: str, group_size: int = 0):
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = input_dir / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index["weight_map"]

    # Group tensors by output shard file
    shards: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        shards.setdefault(shard, []).append(key)

    new_weight_map = {}
    shard_counter = 0
    # Sort shards deterministically
    for shard_name in sorted(shards.keys()):
        keys = sorted(shards[shard_name])
        tensor_dict = {}
        for key in keys:
            src_path = input_dir / weight_map[key]
            from safetensors import safe_open
            with safe_open(str(src_path), "pt") as f:
                t = f.get_tensor(key)
            if t.dim() >= 2 and t.shape[-1] > 1:
                # 2D weight matrix — quantize
                w_q, scale = quantize_tensor(t, group_size)
                tensor_dict[key] = w_q
                tensor_dict[key.replace(".weight", ".weight_scale")] = scale
            else:
                # 1D or scalar — keep as-is (BF16/FP32)
                tensor_dict[key] = t.to(torch.bfloat16)

        out_shard = f"model-{shard_counter:05d}-of-{len(shards):05d}.safetensors"
        save_file(tensor_dict, str(output_dir / out_shard))
        for key in keys:
            new_weight_map[key] = out_shard
        shard_counter += 1
        print(f"[{shard_counter}/{len(shards)}] Wrote {out_shard} ({len(keys)} tensors)", flush=True)

    # Write index
    new_index = {
        "metadata": {"total_size": sum(
            (output_dir / v).stat().st_size for v in set(new_weight_map.values())
        )},
        "weight_map": new_weight_map,
    }
    (output_dir / "model.safetensors.index.json").write_text(json.dumps(new_index))

    # Copy config and add quantization metadata
    config = json.loads((input_dir / "config.json").read_text())
    config["quantization_config"] = {
        "quant_method": "fp8",
        "fmt": "e4m3",
        "activation_scheme": "dynamic",
        "weight_group_size": group_size if group_size > 0 else "per-channel",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2))

    # Write hf_quant_config.json for SGLang
    hf_quant = {
        "producer": {"name": "autonoma-fp8-quantizer", "version": "1.0"},
        "quantization": {
            "quant_algo": "FP8",
            "kv_cache_quant_algo": None,
            "quantized_layers": {},
        },
    }
    (output_dir / "hf_quant_config.json").write_text(json.dumps(hf_quant, indent=2))

    # Copy tokenizer/config files
    for fname in ["generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "special_tokens_map.json", "chat_template.jinja", "configuration.json"]:
        src = input_dir / fname
        if src.exists():
            shutil.copy2(src, output_dir / fname)

    print(f"\nDone! FP8 checkpoint written to {output_dir}")
    print(f"Total shards: {shard_counter}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--group-size", type=int, default=0,
                    help="0=per-channel, >0=per-group along input dim")
    args = ap.parse_args()
    convert_checkpoint(args.input, args.output, args.group_size)
