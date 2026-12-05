# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Sai Jathin Bhupalam and Naveen N C
"""Fused Triton kernel for DIGM-Q's window-attention scoring.

What it computes (same as the PyTorch reference `reference_scores` below, and as DIGM-Q's scoring step):
    for every query head h and window query i (the last w prompt positions):
        a[h, i, :] = softmax_p( q[h, i] . k[kv(h), p] / sqrt(D) )   with causal masking inside the window
    score[p] = mean over (h, i) of a[h, i, p]      for p < P - w   (window positions get 0)

Why fuse it: the reference builds the full [Hq, w, P] attention matrix in fp32, softmaxes it, then averages it.
At P = 16K that is 16 x 64 x 16K floats (64 MiB) written and read several times. The kernels below never
materialise it:
  pass 1 (_row_stats): per query row, the softmax max and normaliser over all P keys (online softmax, split
                       over P for parallelism, splits combined in PyTorch: tiny [Hkv, splits, rows] tensors)
  pass 2 (_accumulate): per block of keys, recompute q.k, turn it into probabilities with the row stats, sum
                        over all rows of the KV group, and atomically add into score[p]
Grouped-query attention is handled by processing all query heads that share a KV head together.

Inputs : q [Hq, w, D] (post-RoPE window queries), k [Hkv, P, D] (post-RoPE cached keys), bf16/fp16/fp32,
         D a power of two (64/128), Hq a multiple of Hkv.
Output : [P] fp32 scores.
"""
import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _row_stats(Q, K, M_OUT, L_OUT, P, W, R, SPLIT_LEN, qk_scale,
               stride_qg, stride_qr, stride_kh, stride_kp,
               BR: tl.constexpr, BP: tl.constexpr, D: tl.constexpr):
    g = tl.program_id(0)          # KV head (query group)
    rb = tl.program_id(1)         # block of query rows in the group
    sp = tl.program_id(2)         # split of the key range
    nsplit = tl.num_programs(2)

    rows = rb * BR + tl.arange(0, BR)
    rmask = rows < R
    d = tl.arange(0, D)
    q = tl.load(Q + g * stride_qg + rows[:, None] * stride_qr + d[None, :], mask=rmask[:, None], other=0.0)
    qpos = P - W + rows % W                      # absolute position of each window query

    m = tl.full([BR], float("-inf"), tl.float32)
    l = tl.zeros([BR], tl.float32)
    start = sp * SPLIT_LEN
    end = tl.minimum(start + SPLIT_LEN, P)
    for p0 in range(start, end, BP):
        ps = p0 + tl.arange(0, BP)
        pmask = ps < end
        k = tl.load(K + g * stride_kh + ps[:, None] * stride_kp + d[None, :], mask=pmask[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale                          # log2 domain
        valid = pmask[None, :] & (ps[None, :] <= qpos[:, None])
        s = tl.where(valid, s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        l = l * tl.exp2(m - m_safe) + tl.sum(tl.exp2(s - m_safe[:, None]), 1)
        m = m_new
    out = (g * nsplit + sp) * R + rows
    tl.store(M_OUT + out, m, mask=rmask)
    tl.store(L_OUT + out, l, mask=rmask)


@triton.jit
def _accumulate(Q, K, M, L, OUT, P, W, R, qk_scale,
                stride_qg, stride_qr, stride_kh, stride_kp,
                BR: tl.constexpr, BP: tl.constexpr, D: tl.constexpr):
    g = tl.program_id(0)
    pb = tl.program_id(1)
    ps = pb * BP + tl.arange(0, BP)
    pmask = ps < P - W                           # window keys are not scored (they are always kept)
    d = tl.arange(0, D)
    k = tl.load(K + g * stride_kh + ps[:, None] * stride_kp + d[None, :], mask=pmask[:, None], other=0.0)
    acc = tl.zeros([BP], tl.float32)
    for r0 in range(0, R, BR):
        rows = r0 + tl.arange(0, BR)
        rmask = rows < R
        q = tl.load(Q + g * stride_qg + rows[:, None] * stride_qr + d[None, :], mask=rmask[:, None], other=0.0)
        m = tl.load(M + g * R + rows, mask=rmask, other=0.0)
        l = tl.load(L + g * R + rows, mask=rmask, other=1.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        pr = tl.exp2(s - m[:, None]) / l[:, None]         # keys before the window: no causal mask needed
        pr = tl.where(rmask[:, None] & pmask[None, :], pr, 0.0)
        acc += tl.sum(pr, 0)
    tl.atomic_add(OUT + ps, acc, mask=pmask)


def digmq_scores(q: torch.Tensor, k: torch.Tensor, block_rows: int = 64, block_keys: int = 64) -> torch.Tensor:
    """Fused DIGM-Q window-attention scores. q [Hq, w, D], k [Hkv, P, D] -> [P] fp32."""
    Hq, w, D = q.shape
    Hkv, P, Dk = k.shape
    assert D == Dk and Hq % Hkv == 0 and D & (D - 1) == 0, "D must match and be a power of two; Hq % Hkv == 0"
    w = min(w, P - 1)
    q = q[:, -w:].contiguous()
    k = k.contiguous()
    gsz = Hq // Hkv
    R = gsz * w                                  # query rows per KV group
    qg = q.view(Hkv, R, D)                        # heads sharing a KV head are adjacent
    qk_scale = LOG2E / math.sqrt(D)
    BR, BP = block_rows, block_keys
    n_rb = triton.cdiv(R, BR)
    # enough splits of the key range to fill the GPU even with few KV heads
    nsplit = max(1, min(64, triton.cdiv(P, 1024)))
    split_len = triton.cdiv(triton.cdiv(P, nsplit), BP) * BP
    nsplit = triton.cdiv(P, split_len)
    m_part = torch.empty((Hkv, nsplit, R), dtype=torch.float32, device=q.device)
    l_part = torch.empty_like(m_part)
    _row_stats[(Hkv, n_rb, nsplit)](qg, k, m_part, l_part, P, w, R, split_len, qk_scale,
                                    qg.stride(0), qg.stride(1), k.stride(0), k.stride(1),
                                    BR=BR, BP=BP, D=D)
    m = m_part.max(dim=1).values                                    # [Hkv, R], log2 domain
    l = (l_part * torch.exp2(m_part - m[:, None, :])).sum(dim=1)
    out = torch.zeros(P, dtype=torch.float32, device=q.device)
    if P - w > 0:
        _accumulate[(Hkv, triton.cdiv(P - w, BP))](qg, k, m.contiguous(), l.contiguous(), out, P, w, R, qk_scale,
                                                    qg.stride(0), qg.stride(1), k.stride(0), k.stride(1),
                                                    BR=BR, BP=BP, D=D)
    return out / (Hq * w)


def reference_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """PyTorch reference (the scoring part of digmq_keep_indices in digm_trtllm_proto.py)."""
    Hq, w, D = q.shape
    Hkv, P, _ = k.shape
    w = min(w, P - 1)
    qf = q[:, -w:].float()
    kf = k.float().repeat_interleave(Hq // Hkv, dim=0)
    a = torch.matmul(qf, kf.transpose(1, 2)) / math.sqrt(D)
    a = a + torch.triu(torch.full((w, P), float("-inf"), device=a.device), diagonal=P - w + 1)
    a = a.softmax(dim=-1)[..., : P - w]
    return torch.nn.functional.pad(a.mean(dim=1).mean(dim=0), (0, w), value=0.0)
