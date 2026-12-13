"""Copy KV pages between the GPU pool and the pinned host pool with one
Triton kernel ("zero-copy": the GPU reads/writes pinned host memory directly
through unified virtual addressing).

GPU layout (needed by attention):  k/v[layer, page*P + off, head, dim]
Host layout (page first):          host[page, kv(2), layer, P*head*dim]

One program copies one (page, kv, layer) row of ``P*H*D`` elements. A
scattered list of GPU pages maps to a scattered list of host pages in a
single launch, so a node's pages never need to be contiguous anywhere.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


class _HostPtr:
    """Lets Triton take a pinned CPU tensor as a kernel pointer."""

    def __init__(self, t: torch.Tensor):
        assert t.is_pinned()
        self.t = t
        self.dtype = t.dtype

    def data_ptr(self):
        return self.t.data_ptr()


@triton.jit
def _copy_pages_kernel(
    Gk, Gv, H,
    GPages, HPages,
    stride_gl,  # elements between layers in the GPU pool
    stride_hp,  # elements between host pages
    L: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
    TO_HOST: tl.constexpr,
):
    i = tl.program_id(0)
    j = tl.program_id(1)  # kv * L + layer
    kv = j // L
    layer = j % L
    gp = tl.load(GPages + i).to(tl.int64)
    hp = tl.load(HPages + i).to(tl.int64)
    g_off = layer * stride_gl + gp * ROW
    h_off = hp * stride_hp + j * ROW
    for s in range(0, ROW, BLOCK):
        o = s + tl.arange(0, BLOCK)
        if TO_HOST:
            if kv == 0:
                x = tl.load(Gk + g_off + o)
            else:
                x = tl.load(Gv + g_off + o)
            tl.store(H + h_off + o, x)
        else:
            x = tl.load(H + h_off + o)
            if kv == 0:
                tl.store(Gk + g_off + o, x)
            else:
                tl.store(Gv + g_off + o, x)


def copy_pages(k: torch.Tensor, v: torch.Tensor, host: torch.Tensor,
               gpu_pages: torch.Tensor, host_pages: torch.Tensor, to_host: bool):
    """k, v: [L, slots, H, D] on GPU; host: [host_pages, 2, L, P*H*D] pinned;
    gpu_pages / host_pages: int32 CUDA tensors of equal length."""
    n = gpu_pages.numel()
    if n == 0:
        return
    L = k.shape[0]
    row = host.shape[-1]
    _copy_pages_kernel[(n, 2 * L)](
        k, v, _HostPtr(host),
        gpu_pages, host_pages,
        k.stride(0), host.stride(0),
        L=L, ROW=row, BLOCK=4096, TO_HOST=to_host,
        num_warps=8,
    )
