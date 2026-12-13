"""Decode step cost vs batch size and context: full CUDA-graph step, and the
attention kernel alone (effective KV bandwidth)."""

import time

import torch

from tierllm.config import EngineConfig
from tierllm.engine.model_runner import ModelRunner
from tierllm.engine.request import Request, SamplingParams
from tierllm.kernels.attention import decode_attention

cfg = EngineConfig(model="Qwen/Qwen3-0.6B", cuda_graph_max_bs=128, max_running=128, num_gpu_pages=3000)
runner = ModelRunner(cfg)
P = cfg.page_size
kv = runner.kv
m = runner.mcfg


def fake_reqs(bs, ctx):
    reqs, nxt = [], 1
    for _ in range(bs):
        r = Request(list(range(ctx + 1)), SamplingParams())
        n = (ctx + 1 + P - 1) // P
        r.pages = list(range(nxt, nxt + n))
        nxt += n
        r.num_computed = ctx
        reqs.append(r)
    return reqs


def bench(fn, it=30):
    fn(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


print("bs ctx | step_ms (graph) | attn_ms all layers | attn GB/s")
for bs, ctx in [(1, 1024), (16, 1024), (32, 1024), (64, 512), (64, 1024), (128, 256), (45, 1100)]:
    if bs * (ctx // P + 2) >= 3000:
        continue
    reqs = fake_reqs(bs, ctx)
    step = bench(lambda: runner.forward_decode(reqs))
    q = torch.randn(bs, m.num_heads, m.head_dim, device="cuda", dtype=torch.bfloat16)
    width = max(len(r.pages) for r in reqs)
    tbl = torch.zeros(bs, width, dtype=torch.int32, device="cuda")
    for i, r in enumerate(reqs):
        tbl[i, :len(r.pages)] = torch.tensor(r.pages)
    lens = torch.full((bs,), ctx + 1, dtype=torch.int32, device="cuda")
    a = bench(lambda: decode_attention(q, kv.k[0], kv.v[0], tbl, lens, P, runner.workspace)) * m.num_layers
    gb = bs * (ctx + 1) * m.kv_bytes_per_token() / 1e9
    print(f"{bs:3d} {ctx:5d} | {step:7.2f} | {a:7.2f} | {gb / (a / 1e3):6.0f}")
