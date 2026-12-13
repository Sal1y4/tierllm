"""Per-op GPU time: the three fused Triton kernels vs the PyTorch code they
replace (the engine's own unfused path, tierllm/layers/basic.py and
models/qwen3.py).

Each op is captured N times in one CUDA graph and replayed, so the numbers
are GPU time per call with no Python/launch overhead on the CPU side (decode
runs inside CUDA graphs, so this is the cost that matters there). Shapes are
Qwen3-0.6B / 1.7B, bf16; T = tokens in the batch (decode batch size, or a
prefill chunk).
"""

import argparse
import json

import torch
import torch.nn.functional as F

from tierllm.kernels import fused
from tierllm.layers.basic import RotaryEmbedding

MODELS = {"0.6B": dict(hidden=1024, inter=3072, hq=16, hkv=8, d=128),
          "1.7B": dict(hidden=2048, inter=6144, hq=16, hkv=8, d=128)}
EPS = 1e-6


def ref_add_rmsnorm(x, r, w):
    r = r + x
    h = r.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    return w * h.to(x.dtype), r


def ref_rmsnorm(x, w):
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
    return w * h.to(x.dtype)


def ref_qk_norm_rope(qkv, wq, wk, rope, pos, hq, hkv, d):
    T = qkv.shape[0]
    q, k, v = qkv.split([hq * d, hkv * d, hkv * d], dim=-1)
    q = ref_rmsnorm(q.view(T, hq, d), wq)
    k = ref_rmsnorm(k.view(T, hkv, d), wk)
    q, k = rope(pos, q, k)
    return q, k, v.view(T, hkv, d)


def ref_silu_mul(x):
    g, u = x.chunk(2, dim=-1)
    return F.silu(g) * u


def gpu_us(fn, n=200, reps=5):
    """Mean GPU time per call (us), measured over CUDA-graph replays."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    g.replay()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1e3 / n)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="1,16,48,128,2048")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dt, dev = torch.bfloat16, "cuda"
    rows = []
    for mname, m in MODELS.items():
        rope = RotaryEmbedding(m["d"], 8192, 1e6, dt).to(dev)
        for T in [int(t) for t in a.tokens.split(",")]:
            x = torch.randn(T, m["hidden"], device=dev, dtype=dt)
            r = torch.randn_like(x)
            w = torch.randn(m["hidden"], device=dev, dtype=dt)
            qkv = torch.randn(T, (m["hq"] + 2 * m["hkv"]) * m["d"], device=dev, dtype=dt)
            wq = torch.randn(m["d"], device=dev, dtype=dt)
            wk = torch.randn(m["d"], device=dev, dtype=dt)
            pos = torch.randint(0, 4096, (T,), device=dev)
            gu = torch.randn(T, 2 * m["inter"], device=dev, dtype=dt)
            ops = {
                "add+rmsnorm": (lambda: ref_add_rmsnorm(x, r, w), lambda: fused.rmsnorm(x, w, EPS, r)),
                "qk_norm+rope": (lambda: ref_qk_norm_rope(qkv, wq, wk, rope, pos, m["hq"], m["hkv"], m["d"]),
                                 lambda: fused.qk_norm_rope(qkv, wq, wk, rope.cos, rope.sin, pos,
                                                            m["hq"], m["hkv"], m["d"], EPS)),
                "silu*mul": (lambda: ref_silu_mul(gu), lambda: fused.silu_mul(gu)),
            }
            for name, (ref, fz) in ops.items():
                t_ref, t_fz = gpu_us(ref), gpu_us(fz)
                rows.append({"model": mname, "tokens": T, "op": name, "torch_us": round(t_ref, 2),
                             "fused_us": round(t_fz, 2), "speedup": round(t_ref / t_fz, 2)})
                print(f"{mname:5s} T={T:5d} {name:13s} torch {t_ref:8.2f} us  fused {t_fz:8.2f} us  x{t_ref / t_fz:.2f}",
                      flush=True)
    # Per decode step of the 0.6B model: 28 layers x (2 add+rmsnorm, 1 qk_norm+rope, 1 silu*mul).
    for T in (48,):
        sel = {x["op"]: x for x in rows if x["model"] == "0.6B" and x["tokens"] == T}
        if len(sel) == 3:
            per = lambda k: 28 * (2 * sel["add+rmsnorm"][k] + sel["qk_norm+rope"][k] + sel["silu*mul"][k]) / 1e3
            print(f"0.6B decode step, bs {T}: these ops take {per('torch_us'):.2f} ms with torch, "
                  f"{per('fused_us'):.2f} ms fused (saves {per('torch_us') - per('fused_us'):.2f} ms)")
    if a.out:
        json.dump({"note": __doc__, "gpu": torch.cuda.get_device_name(), "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
