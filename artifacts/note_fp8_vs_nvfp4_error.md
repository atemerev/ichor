# FP8 e4m3 vs NVFP4 Quantization Error — Direct Measurement (2026-12-08)

## Method
Dequantized/computed FP8 e4m3 and NVFP4 (group_size=16) quantizations of all 256 experts
in layer 0 of the BF16 `oracle_r1235_sft` champion, then measured MoE forward-pass output
error on random 64-token inputs.

## Results (layer 0, 256 experts, top-8 routing)
| Format | rel_err | cosine | max_abs |
|--------|---------|--------|---------|
| NVFP4 group_size=16 (live server) | ~0.127 | ~0.992 | ~0.77 |
| FP8 e4m3 group_size=16 | 0.0297 | 0.99956 | — |
| FP8 e4m3 group_size=32 | 0.0319 | 0.99949 | — |
| FP8 e4m3 group_size=64 | 0.0339 | 0.99943 | — |
| FP8 e4m3 per-channel | 0.0357 | 0.99936 | 0.18 |

## Key findings
1. **FP8 e4m3 is ~4.3x more accurate than NVFP4** at the same group_size=16
   (0.030 vs 0.127 relative error; cosine 0.9996 vs 0.992).
2. **Error is flat across FP8 group sizes** — dominated by FP8's 3-bit mantissa,
   not by group scaling. Per-channel FP8 ≈ group_size=16 FP8.
3. **NVFP4's 2-bit mantissa (E2M1) is the bottleneck**, not the group scale precision.
4. Serving FP8 experts instead of NVFP4 should recover most of the ~0.10-0.16
   frontier_full benchmark drop (0.5069 BF16 → 0.3417 NVFP4).
5. FP8 experts cost ~2x VRAM vs NVFP4 (~88GB vs ~44GB for 35B MoE) but still fit
   in 4× RTX 4090 (24GB each) with TP4.

## Recommendation
Re-quantize the BF16 champion to FP8 e4m3 (per-channel or group_size=16) and serve
directly via SGLang, or serve BF16 entirely. This is a pure serving-stack fix —
no retraining needed.
