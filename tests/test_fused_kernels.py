"""Fused kernels vs the plain PyTorch path they replace."""

import pytest
import torch
import torch.nn.functional as F

from tierllm.kernels import fused
from tierllm.layers.basic import RotaryEmbedding

DT = [torch.bfloat16, torch.float32]


def ref_rmsnorm(x, w, eps):
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return w * h.to(x.dtype)


def ulp_close(a, b, dtype, max_mismatch=0.05):
    if dtype == torch.bfloat16:  # allow 1-ulp disagreement on a tiny fraction (exp/rsqrt impls)
        # 1-ulp differences (rsqrt/exp implementations) are allowed; after RoPE's
        # add they can show up as a few ulps of the operands' scale.
        torch.testing.assert_close(a.float(), b.float(), atol=3e-2, rtol=2e-2)
        assert (a != b).float().mean() < max_mismatch, (a != b).float().mean()
    else:
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", DT)
def test_rmsnorm_and_residual(dtype):
    x = torch.randn(37, 1024, device="cuda", dtype=dtype) * 3
    r = torch.randn_like(x)
    w = torch.randn(1024, device="cuda", dtype=dtype)
    ulp_close(fused.rmsnorm(x, w, 1e-6), ref_rmsnorm(x, w, 1e-6), dtype)
    y, ro = fused.rmsnorm(x, w, 1e-6, r)
    assert torch.equal(ro, r + x)
    ulp_close(y, ref_rmsnorm(r + x, w, 1e-6), dtype)


@pytest.mark.parametrize("dtype", DT)
def test_qk_norm_rope(dtype):
    T, hq, hkv, d = 19, 16, 8, 128
    qkv = torch.randn(T, (hq + 2 * hkv) * d, device="cuda", dtype=dtype)
    wq = torch.randn(d, device="cuda", dtype=dtype)
    wk = torch.randn(d, device="cuda", dtype=dtype)
    rope = RotaryEmbedding(d, 4096, 1e6, dtype).cuda()
    pos = torch.randint(0, 4000, (T,), device="cuda")
    q, k, v = fused.qk_norm_rope(qkv, wq, wk, rope.cos, rope.sin, pos, hq, hkv, d, 1e-6)
    rq, rk, rv = qkv.split([hq * d, hkv * d, hkv * d], -1)
    rq = ref_rmsnorm(rq.reshape(T, hq, d), wq, 1e-6)
    rk = ref_rmsnorm(rk.reshape(T, hkv, d), wk, 1e-6)
    rq, rk = rope(pos, rq, rk)
    # RoPE adds two separately rounded products, so a 1-ulp norm difference
    # shows up more often (measured ~16% of elements, all within 1-2 ulp).
    ulp_close(q, rq, dtype, max_mismatch=0.25)
    ulp_close(k, rk, dtype, max_mismatch=0.25)
    assert torch.equal(v, rv.reshape(T, hkv, d))


@pytest.mark.parametrize("dtype", DT)
def test_silu_mul(dtype):
    x = torch.randn(23, 2 * 3072, device="cuda", dtype=dtype) * 4
    g, u = x.chunk(2, -1)
    ulp_close(fused.silu_mul(x), F.silu(g) * u, dtype)
