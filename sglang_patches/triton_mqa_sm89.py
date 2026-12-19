"""
Native Triton SM89 (Ada Lovelace / RTX 4090) QSA MQA Indexer Scoring Kernels.
Supports both bfloat16 and float8_e4m3fn (Ada native FP8 Tensor Cores) with zero TileLang
dependency, 100% CUDA-graph safety, causal tile pruning, and full SM occupancy.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_mqa_prefill_kernel(
    Q_ptr,
    K_ptr,
    Starts_ptr,
    Ends_ptr,
    Out_ptr,
    inv_scale,
    rows,
    keys,
    out_width,
    sq_m,
    sq_h,
    sq_d,
    sk_n,
    sk_d,
    so_m,
    so_n,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    RELATIVE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows

    starts = tl.load(Starts_ptr + offs_m, mask=mask_m, other=0)
    ends = tl.load(Ends_ptr + offs_m, mask=mask_m, other=0)

    if RELATIVE:
        # Output column c corresponds to absolute key k = starts[m] + c
        # Check if all rows in this block share the same start (fast tiled path)
        min_start = tl.min(tl.where(mask_m, starts, 2147483647), axis=0)
        max_start = tl.max(tl.where(mask_m, starts, -2147483648), axis=0)
        offs_c = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_c = offs_c < out_width
        max_len = tl.max(tl.where(mask_m, ends - starts, 0), axis=0)
        if pid_n * BLOCK_N >= max_len:
            neg_inf = tl.full([BLOCK_M, BLOCK_N], -float("inf"), tl.float32)
            tl.store(
                Out_ptr + offs_m[:, None] * so_m + offs_c[None, :] * so_n,
                neg_inf,
                mask=mask_m[:, None] & mask_c[None, :],
            )
            return

        if min_start == max_start:
            # Fast dense Tensor Core path: all rows in tile share exact K block!
            offs_k = min_start + offs_c
            mask_k = mask_c & (offs_k >= 0) & (offs_k < keys)
            offs_d = tl.arange(0, HEAD_DIM)
            k_tile = tl.load(
                K_ptr + offs_k[None, :] * sk_n + offs_d[:, None] * sk_d,
                mask=mask_k[None, :],
                other=0.0,
            )
            acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
            for h in tl.static_range(HEADS):
                q_tile = tl.load(
                    Q_ptr + offs_m[:, None] * sq_m + h * sq_h + offs_d[None, :] * sq_d,
                    mask=mask_m[:, None],
                    other=0.0,
                )
                dot = tl.dot(q_tile, k_tile, out_dtype=tl.float32)
                acc += tl.maximum(dot, 0.0)
            valid = mask_m[:, None] & mask_c[None, :] & (offs_k[None, :] >= starts[:, None]) & (offs_k[None, :] < ends[:, None])
            res = tl.where(valid, acc * inv_scale, -float("inf"))
            tl.store(
                Out_ptr + offs_m[:, None] * so_m + offs_c[None, :] * so_n,
                res,
                mask=mask_m[:, None] & mask_c[None, :],
            )
            return
        else:
            # Mixed-request boundary tile: loop per row inside this rare tile
            offs_d = tl.arange(0, HEAD_DIM)
            for mi in range(BLOCK_M):
                row_id = pid_m * BLOCK_M + mi
                if row_id < rows:
                    r_start = tl.load(Starts_ptr + row_id)
                    r_end = tl.load(Ends_ptr + row_id)
                    offs_k = r_start + offs_c
                    valid_k = mask_c & (offs_k >= r_start) & (offs_k < r_end) & (offs_k >= 0) & (offs_k < keys)
                    k_tile = tl.load(
                        K_ptr + offs_k[:, None] * sk_n + offs_d[None, :] * sk_d,
                        mask=valid_k[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    row_acc = tl.zeros([BLOCK_N], dtype=tl.float32)
                    for h in tl.static_range(HEADS):
                        q_vec = tl.load(Q_ptr + row_id * sq_m + h * sq_h + offs_d * sq_d).to(tl.float32)
                        dot = tl.sum(k_tile * q_vec[None, :], axis=1)
                        row_acc += tl.maximum(dot, 0.0)
                    res_row = tl.where(valid_k, row_acc * inv_scale, -float("inf"))
                    tl.store(Out_ptr + row_id * so_m + offs_c * so_n, res_row, mask=mask_c)
            return
    else:
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < keys
        min_start = tl.min(tl.where(mask_m, starts, 2147483647), axis=0)
        max_end = tl.max(tl.where(mask_m, ends, -2147483648), axis=0)
        if pid_n * BLOCK_N >= max_end or (pid_n + 1) * BLOCK_N <= min_start:
            neg_inf = tl.full([BLOCK_M, BLOCK_N], -float("inf"), tl.float32)
            tl.store(
                Out_ptr + offs_m[:, None] * so_m + offs_n[None, :] * so_n,
                neg_inf,
                mask=mask_m[:, None] & mask_n[None, :],
            )
            return

        offs_d = tl.arange(0, HEAD_DIM)
        k_tile = tl.load(
            K_ptr + offs_n[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=mask_n[None, :],
            other=0.0,
        )
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for h in tl.static_range(HEADS):
            q_tile = tl.load(
                Q_ptr + offs_m[:, None] * sq_m + h * sq_h + offs_d[None, :] * sq_d,
                mask=mask_m[:, None],
                other=0.0,
            )
            dot = tl.dot(q_tile, k_tile, out_dtype=tl.float32)
            acc += tl.maximum(dot, 0.0)
        valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= starts[:, None]) & (offs_n[None, :] < ends[:, None])
        res = tl.where(valid, acc * inv_scale, -float("inf"))
        tl.store(
            Out_ptr + offs_m[:, None] * so_m + offs_n[None, :] * so_n,
            res,
            mask=mask_m[:, None] & mask_n[None, :],
        )


@triton.jit
def _qsa_mqa_decode_kernel(
    Q_ptr,
    K_cache_ptr,
    Page_table_ptr,
    Context_lens_ptr,
    Out_ptr,
    inv_scale,
    max_pages,
    max_model_len,
    sq_b,
    sq_h,
    sq_d,
    sk_p,
    sk_t,
    sk_d,
    spt_b,
    spt_p,
    so_b,
    so_n,
    HEADS: tl.constexpr,
    HEAD_PAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES_PER_CTA: tl.constexpr,
    MIN_SCORED_LEN: tl.constexpr,
):
    b = tl.program_id(0)
    page_blk = tl.program_id(1)

    ctx_len = tl.load(Context_lens_ptr + b)
    if MIN_SCORED_LEN > 0 and ctx_len <= MIN_SCORED_LEN:
        return

    first_page = page_blk * PAGES_PER_CTA
    first_pos = first_page * PAGE_SIZE
    if first_pos >= ctx_len or first_pos >= max_model_len:
        if MIN_SCORED_LEN == 0:
            # Already pre-filled with -inf or write -inf for valid positions
            return
        return

    # Load Q [HEAD_PAD, HEAD_DIM] once per CTA (padded to 16 for Tensor Core MMA!)
    offs_h = tl.arange(0, HEAD_PAD)
    offs_d = tl.arange(0, HEAD_DIM)
    q_tile = tl.load(
        Q_ptr + b * sq_b + offs_h[:, None] * sq_h + offs_d[None, :] * sq_d,
        mask=(offs_h < HEADS)[:, None],
        other=0.0,
    )
    q_t = tl.trans(q_tile)  # [HEAD_DIM, HEAD_PAD]

    offs_t = tl.arange(0, PAGE_SIZE)
    for pi in tl.static_range(PAGES_PER_CTA):
        p_idx = first_page + pi
        if p_idx < max_pages:
            pos = p_idx * PAGE_SIZE + offs_t
            if p_idx * PAGE_SIZE < ctx_len and p_idx * PAGE_SIZE < max_model_len:
                phys_page = tl.load(Page_table_ptr + b * spt_b + p_idx * spt_p)
                valid = (phys_page >= 0) & (pos < ctx_len) & (pos < max_model_len)
                safe_page = tl.maximum(phys_page, 0).to(tl.int64)
                k_tile = tl.load(
                    K_cache_ptr + safe_page * sk_p + offs_t[:, None] * sk_t + offs_d[None, :] * sk_d,
                    mask=valid[:, None],
                    other=0.0,
                )
                # Tensor Core MMA: [PAGE_SIZE, HEAD_DIM] @ [HEAD_DIM, HEAD_PAD] -> [PAGE_SIZE, HEAD_PAD]
                scores = tl.dot(k_tile, q_t, out_dtype=tl.float32)
                scores = tl.where((offs_h < HEADS)[None, :], tl.maximum(scores, 0.0), 0.0)
                reduced = tl.sum(scores, axis=1) * inv_scale
                out_vals = tl.where(valid, reduced, -float("inf"))
                tl.store(
                    Out_ptr + b * so_b + pos * so_n,
                    out_vals,
                    mask=pos < max_model_len,
                )


def triton_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    rows, heads, head_dim = q.shape
    keys = k.shape[0]
    out = torch.empty((rows, keys), dtype=torch.float32, device=q.device)
    if rows == 0 or keys == 0:
        return out
    k_2d = k[:, 0, :]
    inv_scale = 1.0 / float(score_scale or math.sqrt(head_dim))
    BLOCK_M = 32
    BLOCK_N = 64
    grid = (triton.cdiv(rows, BLOCK_M), triton.cdiv(keys, BLOCK_N))
    _qsa_mqa_prefill_kernel[grid](
        q,
        k_2d,
        row_starts.to(device=q.device, dtype=torch.int32).contiguous(),
        row_ends.to(device=q.device, dtype=torch.int32).contiguous(),
        out,
        inv_scale,
        rows,
        keys,
        keys,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_2d.stride(0),
        k_2d.stride(1),
        out.stride(0),
        out.stride(1),
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        RELATIVE=False,
        num_warps=4,
        num_stages=2,
    )
    return out


def triton_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    rows, heads, head_dim = q.shape
    keys = k.shape[0]
    out = torch.empty((rows, width), dtype=torch.float32, device=q.device)
    if rows == 0 or width == 0:
        return out
    k_2d = k[:, 0, :]
    inv_scale = 1.0 / float(score_scale or math.sqrt(head_dim))
    BLOCK_M = 32
    BLOCK_N = 64
    grid = (triton.cdiv(rows, BLOCK_M), triton.cdiv(width, BLOCK_N))
    _qsa_mqa_prefill_kernel[grid](
        q,
        k_2d,
        row_starts.to(device=q.device, dtype=torch.int32).contiguous(),
        row_ends.to(device=q.device, dtype=torch.int32).contiguous(),
        out,
        inv_scale,
        rows,
        keys,
        width,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_2d.stride(0),
        k_2d.stride(1),
        out.stride(0),
        out.stride(1),
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        RELATIVE=True,
        num_warps=4,
        num_stages=2,
    )
    return out


def triton_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
) -> torch.Tensor:
    batch, heads, head_dim = q.shape
    page_size = int(k_cache.shape[1])
    if min_scored_len > 0:
        logits = torch.empty((batch, max_model_len), dtype=torch.float32, device=q.device)
    else:
        logits = torch.full((batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device)
    if batch == 0 or max_model_len == 0 or page_table.shape[1] == 0:
        return logits

    # Match dtypes if needed
    if q.dtype != k_cache.dtype:
        q = q.to(k_cache.dtype)
    k_3d = k_cache[:, :, 0, :]
    max_pages = min(page_table.shape[1], (max_model_len + page_size - 1) // page_size)
    # Tune PAGES_PER_CTA so grid saturates 128 SMs of RTX 4090!
    pages_per_cta = 4 if batch <= 32 else 8
    grid = (batch, triton.cdiv(max_pages, pages_per_cta))
    inv_scale = 1.0 / float(score_scale or math.sqrt(head_dim))
    head_pad = max(16, triton.next_power_of_2(heads))
    _qsa_mqa_decode_kernel[grid](
        q,
        k_3d,
        page_table.to(device=q.device, dtype=torch.int32).contiguous(),
        context_lens.to(device=q.device, dtype=torch.int32).contiguous(),
        logits,
        inv_scale,
        max_pages,
        max_model_len,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_3d.stride(0),
        k_3d.stride(1),
        k_3d.stride(2),
        page_table.stride(0),
        page_table.stride(1),
        logits.stride(0),
        logits.stride(1),
        HEADS=heads,
        HEAD_PAD=head_pad,
        HEAD_DIM=head_dim,
        PAGE_SIZE=page_size,
        PAGES_PER_CTA=pages_per_cta,
        MIN_SCORED_LEN=min_scored_len,
        num_warps=4,
        num_stages=2,
    )
    return logits
