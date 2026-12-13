"""Paged attention kernels (Triton).

KV cache layout per layer: ``k_cache[slot, kv_head, head_dim]`` where
``slot = page * PAGE + offset``. A request owns a row of ``page_table`` that
lists its pages in order, so token ``n`` of the request lives in slot
``page_table[b, n // PAGE] * PAGE + n % PAGE``.

Two kernels:

* ``extend_attention``: any number of new query tokens per request (prefill,
  chunked prefill, and mixed prefill+decode batches). Flash-attention style
  online softmax over KV tiles gathered through the page table, causal with
  respect to each request's absolute positions.
* ``decode_attention``: exactly one query token per request. One program per
  (request, kv head) handles all query heads of that GQA group at once, so
  the K/V tile loaded from memory is reused GROUP times. Optional split-K
  over the KV length for small batches with long contexts. Launch shape only
  depends on the batch size, so it can be captured in a CUDA graph.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _dot(a, b, IEEE: tl.constexpr):
    # fp32 runs (used for exact comparison with HF) must not use TF32.
    if IEEE:
        return tl.dot(a, b, input_precision="ieee")
    else:
        return tl.dot(a, b)


@triton.jit
def _extend_attn_kernel(
    Q, K, V, O,
    PageTable, CuQ, KvLens,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    stride_ot, stride_oh,
    stride_pt,
    qk_scale,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IEEE: tl.constexpr,
):
    pid_m = tl.program_id(0)
    b = tl.program_id(1)
    h = tl.program_id(2)

    q_start = tl.load(CuQ + b)
    q_len = tl.load(CuQ + b + 1) - q_start
    if pid_m * BLOCK_M >= q_len:
        return
    kv_len = tl.load(KvLens + b)
    prefix = kv_len - q_len
    kvh = h // GROUP

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    m_mask = offs_m < q_len
    q = tl.load(
        Q + (q_start + offs_m)[:, None] * stride_qt + h * stride_qh + offs_d[None, :],
        mask=m_mask[:, None],
        other=0.0,
    )
    q_pos = prefix + offs_m

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)

    # Causal: the last query row of this block sees up to its own position.
    end = tl.minimum(kv_len, prefix + (pid_m + 1) * BLOCK_M)
    for start in range(0, end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        n_mask = offs_n < end
        page = tl.load(PageTable + b * stride_pt + offs_n // PAGE, mask=n_mask, other=0)
        slot = page.to(tl.int64) * PAGE + offs_n % PAGE
        k = tl.load(
            K + slot[:, None] * stride_kt + kvh * stride_kh + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        qk = _dot(q, tl.trans(k), IEEE) * qk_scale
        allowed = (offs_n[None, :] <= q_pos[:, None]) & n_mask[None, :]
        qk = tl.where(allowed, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp2(qk - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + slot[:, None] * stride_kt + kvh * stride_kh + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + _dot(p.to(v.dtype), v, IEEE)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(
        O + (q_start + offs_m)[:, None] * stride_ot + h * stride_oh + offs_d[None, :],
        out.to(O.dtype.element_ty),
        mask=m_mask[:, None],
    )


def extend_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cu_q: torch.Tensor,
    kv_lens: torch.Tensor,
    max_q_len: int,
    page_size: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """q: [T, Hq, D]; k/v_cache: [slots, Hkv, D]; page_table: [B, max_pages]
    int32; cu_q: [B+1] int32 (query offsets); kv_lens: [B] int32 (prefix +
    new tokens, new tokens already written to the cache)."""
    T, Hq, D = q.shape
    Hkv = k_cache.shape[1]
    B = kv_lens.shape[0]
    if out is None:
        out = torch.empty_like(q)
    BLOCK_M = 64 if max_q_len > 16 else 16
    BLOCK_N = 64
    stages = 2
    if q.dtype == torch.float32:  # 4-byte tiles: shrink to fit shared memory
        BLOCK_M, BLOCK_N, stages = min(BLOCK_M, 32), 32, 1
    grid = (triton.cdiv(max_q_len, BLOCK_M), B, Hq)
    _extend_attn_kernel[grid](
        q, k_cache, v_cache, out,
        page_table, cu_q, kv_lens,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1),
        out.stride(0), out.stride(1),
        page_table.stride(0),
        LOG2E / math.sqrt(D),
        PAGE=page_size,
        GROUP=Hq // Hkv,
        D=D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        IEEE=q.dtype == torch.float32,
        num_warps=4,
        num_stages=stages,
    )
    return out


@triton.jit
def _decode_attn_kernel(
    Q, K, V, PartO, PartLse,
    PageTable, KvLens,
    stride_qt, stride_qh,
    stride_kt, stride_kh,
    stride_pt,
    stride_po_b, stride_po_h, stride_po_s,
    qk_scale,
    PAGE: tl.constexpr,
    GROUP: tl.constexpr,
    GROUP_PAD: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr,
    IEEE: tl.constexpr,
):
    b = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)

    kv_len = tl.load(KvLens + b)
    # Each split owns a page-aligned chunk of the context.
    chunk = tl.cdiv(tl.cdiv(kv_len, SPLITS), BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(kv_len, lo + chunk)

    offs_g = tl.arange(0, GROUP_PAD)
    offs_d = tl.arange(0, D)
    g_mask = offs_g < GROUP
    heads = kvh * GROUP + offs_g
    q = tl.load(
        Q + b * stride_qt + heads[:, None] * stride_qh + offs_d[None, :],
        mask=g_mask[:, None],
        other=0.0,
    )
    m_i = tl.full([GROUP_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([GROUP_PAD], dtype=tl.float32)
    acc = tl.zeros([GROUP_PAD, D], dtype=tl.float32)
    for start in range(lo, hi, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        n_mask = offs_n < hi
        page = tl.load(PageTable + b * stride_pt + offs_n // PAGE, mask=n_mask, other=0)
        slot = page.to(tl.int64) * PAGE + offs_n % PAGE
        k = tl.load(
            K + slot[:, None] * stride_kt + kvh * stride_kh + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        qk = _dot(q, tl.trans(k), IEEE) * qk_scale
        qk = tl.where(n_mask[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp2(qk - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            V + slot[:, None] * stride_kt + kvh * stride_kh + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + _dot(p.to(v.dtype), v, IEEE)
        m_i = m_new

    # Empty split: l_i == 0, write a neutral partial (lse = -inf).
    safe_l = tl.where(l_i > 0, l_i, 1.0)
    out = acc / safe_l[:, None]
    lse = tl.where(l_i > 0, m_i + tl.log2(safe_l), float("-inf"))
    po = PartO + b * stride_po_b + heads[:, None] * stride_po_h + split * stride_po_s + offs_d[None, :]
    tl.store(po, out, mask=g_mask[:, None])
    tl.store(PartLse + (b * (GROUP * tl.num_programs(1)) + heads) * SPLITS + split, lse, mask=g_mask)


@triton.jit
def _decode_reduce_kernel(
    PartO, PartLse, O,
    stride_po_b, stride_po_h, stride_po_s,
    stride_ot, stride_oh,
    H,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_PAD: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    offs_s = tl.arange(0, SPLITS_PAD)
    offs_d = tl.arange(0, D)
    s_mask = offs_s < SPLITS
    lse = tl.load(PartLse + (b * H + h) * SPLITS + offs_s, mask=s_mask, other=float("-inf"))
    m = tl.max(lse, 0)
    w = tl.exp2(lse - m)
    w = tl.where(s_mask, w, 0.0)
    po = tl.load(
        PartO + b * stride_po_b + h * stride_po_h + offs_s[:, None] * stride_po_s + offs_d[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    out = tl.sum(po * w[:, None], 0) / tl.sum(w, 0)
    tl.store(O + b * stride_ot + h * stride_oh + offs_d, out.to(O.dtype.element_ty))


class DecodeWorkspace:
    """Preallocated split-K buffers so decode launches allocate nothing
    (required inside CUDA graphs)."""

    def __init__(self, max_bs: int, num_heads: int, head_dim: int, splits: int, device):
        self.splits = splits
        self.part_o = torch.empty(max_bs, num_heads, splits, head_dim, dtype=torch.float32, device=device)
        self.part_lse = torch.empty(max_bs, num_heads, splits, dtype=torch.float32, device=device)


def decode_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    page_size: int,
    workspace: DecodeWorkspace,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """q: [B, Hq, D] (one token per request); returns [B, Hq, D]."""
    B, Hq, D = q.shape
    Hkv = k_cache.shape[1]
    group = Hq // Hkv
    splits = workspace.splits
    if out is None:
        out = torch.empty_like(q)
    part_o = workspace.part_o[:B]
    part_lse = workspace.part_lse[:B]
    _decode_attn_kernel[(B, Hkv, splits)](
        q, k_cache, v_cache, part_o, part_lse,
        page_table, kv_lens,
        q.stride(0), q.stride(1),
        k_cache.stride(0), k_cache.stride(1),
        page_table.stride(0),
        part_o.stride(0), part_o.stride(1), part_o.stride(2),
        LOG2E / math.sqrt(D),
        PAGE=page_size,
        GROUP=group,
        GROUP_PAD=max(16, triton.next_power_of_2(group)),
        D=D,
        BLOCK_N=64,
        SPLITS=splits,
        IEEE=q.dtype == torch.float32,
        num_warps=4,
        num_stages=2,
    )
    _decode_reduce_kernel[(B, Hq)](
        part_o, part_lse, out,
        part_o.stride(0), part_o.stride(1), part_o.stride(2),
        out.stride(0), out.stride(1),
        Hq,
        D=D,
        SPLITS=splits,
        SPLITS_PAD=max(2, triton.next_power_of_2(splits)),
        num_warps=4,
    )
    return out


def reference_attention(q, k_cache, v_cache, page_table, cu_q, kv_lens, page_size):
    """Plain PyTorch reference (gathers each request's KV, causal SDPA)."""
    outs = []
    Hq = q.shape[1]
    Hkv = k_cache.shape[1]
    for b in range(kv_lens.shape[0]):
        qs, qe = int(cu_q[b]), int(cu_q[b + 1])
        L = int(kv_lens[b])
        n = torch.arange(L, device=q.device)
        slots = page_table[b, n // page_size].long() * page_size + n % page_size
        k = k_cache[slots].float().repeat_interleave(Hq // Hkv, dim=1)
        v = v_cache[slots].float().repeat_interleave(Hq // Hkv, dim=1)
        qq = q[qs:qe].float()
        s = torch.einsum("thd,nhd->htn", qq, k) / math.sqrt(q.shape[2])
        qpos = (L - (qe - qs)) + torch.arange(qe - qs, device=q.device)
        s = s.masked_fill(n[None, None, :] > qpos[None, :, None], float("-inf"))
        outs.append(torch.einsum("htn,nhd->thd", s.softmax(-1), v))
    return torch.cat(outs).to(q.dtype)
