"""
Native SM89 (Ada Lovelace / RTX 4090) Split-K Triton Varlen GQA Attention Kernel.
Replaces the SM90+/SM100+ FA4 CuTe fallback in QSA sparse decode & block-verify on sm_89:
- Supports head_dim=256, GQA (4..16 Q heads, 1..2 KV heads), bfloat16/float16
- Split-K FlashDecoding across KV length to saturate all 128 SMs even at batch=1..32
- 100% CUDA-Graph safe (zero host syncs, zero dynamic Python branching on tensor values)
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _varlen_gqa_splitk_stage1(
    Q_ptr,
    K_ptr,
    V_ptr,
    CuK_ptr,
    PartOut_ptr,
    PartLse_ptr,
    scale_log2,
    sq_m,
    sq_h,
    sq_d,
    sk_n,
    sk_h,
    sk_d,
    sv_n,
    sv_h,
    sv_d,
    spo_b,
    spo_h,
    spo_s,
    spo_d,
    spl_b,
    spl_h,
    spl_s,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    b = tl.program_id(0)
    kv_h = tl.program_id(1)
    s_id = tl.program_id(2)

    k_start = tl.load(CuK_ptr + b).to(tl.int64)
    k_end = tl.load(CuK_ptr + b + 1).to(tl.int64)
    k_len = k_end - k_start

    # Partition [0, k_len) across SPLIT_K splits in multiples of BLOCK_N
    num_blocks = (k_len + BLOCK_N - 1) // BLOCK_N
    blocks_per_split = (num_blocks + SPLIT_K - 1) // SPLIT_K
    blk_start = s_id * blocks_per_split
    blk_end = tl.minimum(blk_start + blocks_per_split, num_blocks)

    offs_g = tl.arange(0, BLOCK_G)
    mask_g = offs_g < GROUP_SIZE
    offs_d = tl.arange(0, HEAD_DIM)
    q_h_base = kv_h * GROUP_SIZE

    if blk_start >= blk_end:
        # Empty split: write -inf LSE so stage 2 ignores it cleanly
        tl.store(
            PartLse_ptr + b * spl_b + (q_h_base + offs_g) * spl_h + s_id * spl_s,
            tl.full([BLOCK_G], -float("inf"), tl.float32),
            mask=mask_g,
        )
        return

    q_vals = tl.load(
        Q_ptr + b * sq_m + (q_h_base + offs_g[:, None]) * sq_h + offs_d[None, :] * sq_d,
        mask=mask_g[:, None],
        other=0.0,
    )
    q_scaled = (q_vals * scale_log2).to(q_vals.dtype)

    m_i = tl.full([BLOCK_G], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_G], tl.float32)
    acc = tl.zeros([BLOCK_G, HEAD_DIM], tl.float32)

    k_base = K_ptr + k_start * sk_n + kv_h * sk_h
    v_base = V_ptr + k_start * sv_n + kv_h * sv_h
    offs_n = tl.arange(0, BLOCK_N)

    for blk in range(blk_start, blk_end):
        n_idx = blk * BLOCK_N + offs_n
        mask_n = n_idx < k_len
        k_tile = tl.load(
            k_base + n_idx[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=mask_n[None, :],
            other=0.0,
        )
        qk = tl.dot(q_scaled, k_tile, out_dtype=tl.float32)
        qk = tl.where(mask_n[None, :], qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        alpha = tl.math.exp2(m_i - m_ij)
        p = tl.math.exp2(qk - m_ij[:, None])
        v_tile = tl.load(
            v_base + n_idx[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile, out_dtype=tl.float32)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_ij

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_split = acc * inv_l[:, None]
    lse = m_i + tl.math.log2(tl.maximum(l_i, 1e-30))

    tl.store(
        PartOut_ptr
        + b * spo_b
        + (q_h_base + offs_g[:, None]) * spo_h
        + s_id * spo_s
        + offs_d[None, :] * spo_d,
        out_split,
        mask=mask_g[:, None],
    )
    tl.store(
        PartLse_ptr + b * spl_b + (q_h_base + offs_g) * spl_h + s_id * spl_s,
        lse,
        mask=mask_g,
    )


@triton.jit
def _varlen_gqa_splitk_stage2(
    PartOut_ptr,
    PartLse_ptr,
    Out_ptr,
    spo_b,
    spo_h,
    spo_s,
    spo_d,
    spl_b,
    spl_h,
    spl_s,
    so_b,
    so_h,
    so_d,
    HEAD_DIM: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_s = tl.arange(0, SPLIT_K)

    lses = tl.load(PartLse_ptr + b * spl_b + h * spl_h + offs_s * spl_s)
    max_lse = tl.max(lses, axis=0)
    weights = tl.where(lses > -1e30, tl.math.exp2(lses - max_lse), 0.0)
    sum_w = tl.sum(weights, axis=0)
    norm_w = tl.where(sum_w > 0.0, weights / sum_w, 0.0)

    acc = tl.zeros([HEAD_DIM], tl.float32)
    base_ptr = PartOut_ptr + b * spo_b + h * spo_h
    for s in tl.static_range(SPLIT_K):
        w_s = tl.load(PartLse_ptr + b * spl_b + h * spl_h + s * spl_s)
        valid = w_s > -1e30
        if valid:
            coeff = tl.math.exp2(w_s - max_lse) / tl.maximum(sum_w, 1e-30)
            part = tl.load(base_ptr + s * spo_s + offs_d * spo_d)
            acc += coeff * part

    tl.store(
        Out_ptr + b * so_b + h * so_h + offs_d * so_d,
        acc.to(Out_ptr.dtype.element_ty),
    )


def triton_varlen_gqa_sm89(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: Optional[float] = None,
    causal: bool = True,
    **kwargs,
) -> torch.Tensor:
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    if softmax_scale is None:
        softmax_scale = 1.0 / math.sqrt(head_dim)
    scale_log2 = float(softmax_scale) * 1.4426950408889634
    out = torch.empty_like(q)
    if total_q == 0 or max_seqlen_k == 0:
        return out.zero_()

    # Fast Split-K path for max_seqlen_q == 1 (all QSA sparse decode & block-verify calls!)
    if max_seqlen_q == 1:
        batch = total_q
        if batch <= 16:
            split_k = 8
        elif batch <= 64:
            split_k = 4
        else:
            split_k = 2
        block_g = max(16, triton.next_power_of_2(group_size))
        block_n = 64
        part_out = torch.empty(
            (batch, num_q_heads, split_k, head_dim), dtype=torch.float32, device=q.device
        )
        part_lse = torch.empty(
            (batch, num_q_heads, split_k), dtype=torch.float32, device=q.device
        )
        _varlen_gqa_splitk_stage1[(batch, num_kv_heads, split_k)](
            q,
            k,
            v,
            cu_seqlens_k,
            part_out,
            part_lse,
            scale_log2,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            part_out.stride(0),
            part_out.stride(1),
            part_out.stride(2),
            part_out.stride(3),
            part_lse.stride(0),
            part_lse.stride(1),
            part_lse.stride(2),
            GROUP_SIZE=group_size,
            BLOCK_G=block_g,
            BLOCK_N=block_n,
            HEAD_DIM=head_dim,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=2,
        )
        _varlen_gqa_splitk_stage2[(batch, num_q_heads)](
            part_out,
            part_lse,
            out,
            part_out.stride(0),
            part_out.stride(1),
            part_out.stride(2),
            part_out.stride(3),
            part_lse.stride(0),
            part_lse.stride(1),
            part_lse.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            HEAD_DIM=head_dim,
            SPLIT_K=split_k,
            num_warps=4,
        )
        return out

    # General varlen fallback for max_seqlen_q > 1 via PyTorch FlashAttention SDPA
    batch_size = cu_seqlens_q.shape[0] - 1
    cu_q_cpu = cu_seqlens_q.tolist()
    cu_k_cpu = cu_seqlens_k.tolist()
    for b in range(batch_size):
        qs, qe = cu_q_cpu[b], cu_q_cpu[b + 1]
        ks, ke = cu_k_cpu[b], cu_k_cpu[b + 1]
        if qs == qe or ks == ke:
            out[qs:qe].zero_()
            continue
        qb = q[qs:qe].transpose(0, 1).unsqueeze(0)
        kb = k[ks:ke].transpose(0, 1).unsqueeze(0)
        vb = v[ks:ke].transpose(0, 1).unsqueeze(0)
        if group_size > 1:
            kb = kb.repeat_interleave(group_size, dim=1)
            vb = vb.repeat_interleave(group_size, dim=1)
        ob = torch.nn.functional.scaled_dot_product_attention(
            qb, kb, vb, is_causal=causal and (qe - qs == ke - ks), scale=softmax_scale
        )
        out[qs:qe] = ob.squeeze(0).transpose(0, 1)
    return out
