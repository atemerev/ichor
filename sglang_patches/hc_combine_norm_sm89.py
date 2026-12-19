"""
Fused SM89 Triton kernel for GatedResidual.combine_and_normalize (hc_count=4, hidden_size=2048).
Replaces 2 separate kernels (hc_combine + GroupedGemmaRMSNorm) and eliminates 80 redundant
[B, 8192] HBM round-trips per forward pass on Qwen4-35B-A3B across all decode/verify batch sizes.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _hc_combine_and_norm_kernel(
    block_out_ptr,
    residual_ptr,
    normed_res_ptr,
    inject_w_ptr,
    next_norm_w_ptr,
    out_res_ptr,
    out_norm_ptr,
    eps,
    sb_row,
    sr_row,
    sn_row,
    sw_row,
    sor_row,
    son_row,
    HC_COUNT: tl.constexpr,
    HIDDEN_SIZE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, HIDDEN_SIZE)

    # 1. Compute scalar injection gate for stream h over all HC_COUNT streams
    dot = tl.zeros([HIDDEN_SIZE], dtype=tl.float32)
    nr_base = normed_res_ptr + b * sn_row
    iw_base = inject_w_ptr + h * sw_row
    for s in tl.static_range(HC_COUNT):
        idx = s * HIDDEN_SIZE + offs
        x_s = tl.load(nr_base + idx).to(tl.float32)
        w_s = tl.load(iw_base + idx).to(tl.float32)
        dot += x_s * w_s
    gate_logit = tl.sum(dot, axis=0) / HC_COUNT
    gate = 2.0 * tl.sigmoid(gate_logit)

    # 2. Update residual stream h and store BF16 updated_residual
    stream_offs = h * HIDDEN_SIZE + offs
    r_val = tl.load(residual_ptr + b * sr_row + stream_offs).to(tl.float32)
    bo_val = tl.load(block_out_ptr + b * sb_row + offs).to(tl.float32)
    r_new_bf16 = (r_val + gate * bo_val).to(tl.bfloat16)
    tl.store(out_res_ptr + b * sor_row + stream_offs, r_new_bf16)

    # 3. Immediately compute next GroupedGemmaRMSNorm in registers (zero HBM re-read!)
    r_f32 = r_new_bf16.to(tl.float32)
    var = tl.sum(r_f32 * r_f32, axis=0) / HIDDEN_SIZE
    inv_rms = tl.rsqrt(var + eps)
    nw = tl.load(next_norm_w_ptr + stream_offs).to(tl.float32)
    normed_bf16 = (r_f32 * inv_rms * (1.0 + nw)).to(tl.bfloat16)
    tl.store(out_norm_ptr + b * son_row + stream_offs, normed_bf16)


def hc_combine_and_norm_sm89(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed_residual: torch.Tensor,
    block_inject_weight: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = block_output.shape[0]
    out_res = torch.empty_like(residual)
    out_norm = torch.empty_like(residual)
    if batch == 0:
        return out_res, out_norm
    grid = (batch, hc_count)
    _hc_combine_and_norm_kernel[grid](
        block_output,
        residual,
        normed_residual,
        block_inject_weight,
        next_norm_weight,
        out_res,
        out_norm,
        float(eps),
        block_output.stride(0),
        residual.stride(0),
        normed_residual.stride(0),
        block_inject_weight.stride(0),
        out_res.stride(0),
        out_norm.stride(0),
        HC_COUNT=hc_count,
        HIDDEN_SIZE=hidden_size,
        num_warps=8,
        num_stages=2,
    )
    return out_res, out_norm
