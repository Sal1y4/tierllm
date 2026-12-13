"""Fused elementwise kernels for the decoder layer.

Decode is memory bound and a 28-layer step launches hundreds of tiny
elementwise kernels (RMSNorm alone is ~6 PyTorch ops). These Triton kernels
do each block in one launch. They reproduce PyTorch's rounding points
(e.g. residual add rounded to bf16 before the norm, normalized value rounded
before the weight multiply) so results stay bit-identical to the unfused
path and to HF transformers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(X, R, W, Y, RO, stride_x, stride_r, stride_y, N, eps,
                    HAS_RES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(X + row * stride_x + cols, mask=m, other=0.0)
    if HAS_RES:
        r = tl.load(R + row * stride_r + cols, mask=m, other=0.0)
        x = (x.to(tl.float32) + r.to(tl.float32)).to(X.dtype.element_ty)  # torch: bf16 add
        tl.store(RO + row * stride_r + cols, x, mask=m)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, 0) / N
    h = (xf * tl.rsqrt(var + eps)).to(X.dtype.element_ty)
    w = tl.load(W + cols, mask=m, other=0.0)
    y = (w.to(tl.float32) * h.to(tl.float32)).to(Y.dtype.element_ty)
    tl.store(Y + row * stride_y + cols, y, mask=m)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float, residual: torch.Tensor | None = None):
    """y = RMSNorm(x [+ residual]); with residual also returns the new residual."""
    shape = x.shape
    N = shape[-1]
    x2 = x.reshape(-1, N)
    y = torch.empty_like(x2)
    if residual is not None:
        r2 = residual.reshape(-1, N)
        ro = torch.empty_like(r2)
    else:
        r2 = ro = x2
    rows = x2.shape[0]
    if rows:
        _rmsnorm_kernel[(rows,)](x2, r2, w, y, ro, x2.stride(0), r2.stride(0), y.stride(0), N, eps,
                                 HAS_RES=residual is not None, BLOCK=triton.next_power_of_2(N),
                                 num_warps=4 if N <= 1024 else 8)
    if residual is not None:
        return y.view(shape), ro.view(shape)
    return y.view(shape)


@triton.jit
def _qk_norm_rope_kernel(QKV, Out, WQ, WK, Cos, Sin, Pos, stride_t, stride_o, eps,
                         HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr):
    """One program = one (token, head) of q or k: per-head RMSNorm then
    neox RoPE, rounding like the PyTorch reference after every op."""
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    half = D // 2
    offs = tl.arange(0, D)
    x = tl.load(QKV + t * stride_t + h * D + offs)
    is_q = h < HQ
    w = tl.where(is_q, tl.load(WQ + offs), tl.load(WK + offs))
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, 0) / D
    n = (xf * tl.rsqrt(var + eps)).to(x.dtype)
    n = (w.to(tl.float32) * n.to(tl.float32)).to(x.dtype)
    pos = tl.load(Pos + t)
    cos = tl.load(Cos + pos * D + offs)
    sin = tl.load(Sin + pos * D + offs)
    # rotate_half: [-x2, x1]
    partner = tl.load(QKV + t * stride_t + h * D + (offs + half) % D)
    pf = partner.to(tl.float32)
    pvar = var  # same head, same variance
    pn = (pf * tl.rsqrt(pvar + eps)).to(x.dtype)
    pw = tl.where(is_q, tl.load(WQ + (offs + half) % D), tl.load(WK + (offs + half) % D))
    pn = (pw.to(tl.float32) * pn.to(tl.float32)).to(x.dtype)
    rot = tl.where(offs < half, -pn.to(tl.float32), pn.to(tl.float32)).to(x.dtype)
    a = (n.to(tl.float32) * cos.to(tl.float32)).to(x.dtype)
    b = (rot.to(tl.float32) * sin.to(tl.float32)).to(x.dtype)
    y = (a.to(tl.float32) + b.to(tl.float32)).to(x.dtype)
    tl.store(Out + t * stride_o + h * D + offs, y)


def qk_norm_rope(qkv: torch.Tensor, wq, wk, cos, sin, positions, hq: int, hkv: int, d: int, eps: float):
    """qkv: [T, (hq+2*hkv)*d]. Returns q [T,hq,d], k [T,hkv,d] (normed +
    rotated) and v [T,hkv,d] (a view)."""
    T = qkv.shape[0]
    out = torch.empty(T, (hq + hkv) * d, dtype=qkv.dtype, device=qkv.device)
    if T:
        _qk_norm_rope_kernel[(T, hq + hkv)](qkv, out, wq, wk, cos, sin, positions,
                                            qkv.stride(0), out.stride(0), eps, HQ=hq, HKV=hkv, D=d,
                                            num_warps=1)
    q = out[:, : hq * d].view(T, hq, d)
    k = out[:, hq * d:].view(T, hkv, d)
    v = qkv[:, (hq + hkv) * d:].view(T, hkv, d)
    return q, k, v


@triton.jit
def _silu_mul_kernel(X, Y, stride_x, stride_y, N, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = cols < N
    g = tl.load(X + row * stride_x + cols, mask=m, other=0.0).to(tl.float32)
    u = tl.load(X + row * stride_x + N + cols, mask=m, other=0.0)
    s = (g / (1.0 + tl.exp(-g))).to(u.dtype)  # torch: silu output rounded
    y = (s.to(tl.float32) * u.to(tl.float32)).to(u.dtype)
    tl.store(Y + row * stride_y + cols, y, mask=m)


def silu_mul(x: torch.Tensor) -> torch.Tensor:
    """x: [T, 2N] = [gate | up] -> silu(gate) * up, [T, N]."""
    T, N2 = x.shape
    N = N2 // 2
    y = torch.empty(T, N, dtype=x.dtype, device=x.device)
    if T:
        BLOCK = 1024
        _silu_mul_kernel[(T, triton.cdiv(N, BLOCK))](x, y, x.stride(0), y.stride(0), N, BLOCK=BLOCK, num_warps=4)
    return y
