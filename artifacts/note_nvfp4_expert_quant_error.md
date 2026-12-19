# NVFP4 Expert Quantization Error — Direct Measurement (2026-12-08)

## Method
Dequantized all 256 NVFP4 experts (group_size=16, FP8 e4m3 per-group scales + FP32 global scale_2)
for 10 representative layers (0,1,5,10,15,20,25,30,35,39) and compared MoE forward outputs
against the BF16 `oracle_r1235_sft` champion on random 64-token inputs.

## Results
| Layer | rel_err | cosine | max_abs |
|-------|---------|--------|---------|
| L00   | 0.127   | 0.9919 | 0.77    |
| L01   | 0.106   | 0.9944 | 0.46    |
| L05   | 0.106   | 0.9944 | 0.39    |
| L10   | 0.104   | 0.9946 | 0.20    |
| L15   | 0.117   | 0.9932 | 0.21    |
| L20   | 0.133   | 0.9911 | 0.22    |
| L25   | 0.137   | 0.9907 | 0.24    |
| L30   | 0.144   | 0.9897 | 1.03    |
| L35   | 0.090   | 0.9960 | 0.37    |
| L39   | 0.134   | 0.9910 | 2.68    |

**Average per-layer MoE output relative error: ~0.12 (cosine ~0.992)**

## Key findings
1. **Routing is perfectly preserved** (route_match = 1.000 for all layers) — the router
   (`mlp.gate.weight`) is BF16 and unaffected; damage is purely in expert weight values.
2. **Error compounds across 40 layers**: ~0.12 per-layer error → estimated ~0.3-0.5
   cumulative logit perturbation by layer 40, consistent with the observed ~0.10-0.16
   benchmark score drop (0.5069 BF16 → 0.3417 NVFP4 on frontier_full).
3. **Late layers (L30, L39) are worst** — max_abs errors of 1.0-2.7 indicate catastrophic
   individual expert outputs, likely from outlier weights exceeding FP4 dynamic range.
4. **DFlash2 drafting is NOT the primary culprit** — block verification rejects bad drafts,
   and accept rates (0.66-0.90) show the draft model tracks the target well.

## Recommended fix
Re-quantize experts with **group_size=32** or **FP8 (e4m3/e5m2)** instead of NVFP4 group_size=16.
FP8 experts would reduce per-layer error from ~0.12 to ~0.01-0.02 with only ~2x VRAM overhead
(~44GB → ~88GB across 4×4090, still fits with TP4). Alternatively, serve the BF16 champion
directly (~106GB, fits in 4×24GB with TP4 + offload).
