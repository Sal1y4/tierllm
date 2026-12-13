"""Paged attention layer: writes the step's K/V into the cache, then attends
over the whole context through the page table."""

from __future__ import annotations

import torch
import torch.nn as nn

from tierllm.engine.forward_batch import ForwardBatch
from tierllm.kernels.attention import DecodeWorkspace, decode_attention, extend_attention


class KVCache:
    """GPU KV pool: one big tensor per K and V, ``[layers, slots, kv_heads,
    head_dim]`` with ``slots = num_pages * page_size``. Page 0 is reserved as
    a scratch page (padding rows in CUDA graphs write there)."""

    def __init__(self, num_layers, num_pages, page_size, num_kv_heads, head_dim, dtype, device):
        self.num_pages = num_pages
        self.page_size = page_size
        shape = (num_layers, num_pages * page_size, num_kv_heads, head_dim)
        self.k = torch.empty(shape, dtype=dtype, device=device)
        self.v = torch.empty(shape, dtype=dtype, device=device)

    def page_view(self):
        """[layers, pages, page_size, heads, dim] views for page copies."""
        L, S, H, D = self.k.shape
        P = self.page_size
        return self.k.view(L, S // P, P, H, D), self.v.view(L, S // P, P, H, D)


class AttentionBackend:
    """Holds the pieces every attention layer shares for a forward pass."""

    def __init__(self, kv: KVCache, workspace: DecodeWorkspace):
        self.kv = kv
        self.workspace = workspace


class PagedAttention(nn.Module):
    def __init__(self, layer_id: int, num_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.layer_id = layer_id
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.backend: AttentionBackend | None = None

    def forward(self, q, k, v, batch: ForwardBatch):
        kv = self.backend.kv
        k_cache = kv.k[self.layer_id]
        v_cache = kv.v[self.layer_id]
        k_cache[batch.out_slots] = k
        v_cache[batch.out_slots] = v
        if batch.is_decode:
            return decode_attention(
                q, k_cache, v_cache, batch.page_table, batch.kv_lens, kv.page_size, self.backend.workspace
            )
        return extend_attention(
            q, k_cache, v_cache, batch.page_table, batch.cu_q, batch.kv_lens, batch.max_q_len, kv.page_size
        )
