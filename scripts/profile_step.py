"""Break one decode step into CPU batch prep, graph replay, and sampling."""

import time

import torch

from tierllm.config import EngineConfig
from tierllm.engine.model_runner import ModelRunner
from tierllm.engine.request import Request, SamplingParams
from tierllm.engine.sampler import Sampler

cfg = EngineConfig(model="Qwen/Qwen3-0.6B", cuda_graph_max_bs=64, max_running=64, num_gpu_pages=3715)
runner = ModelRunner(cfg)
P = cfg.page_size
bs, ctx = 48, 900
reqs, nxt = [], 1
for _ in range(bs):
    r = Request(list(range(ctx + 1)), SamplingParams(temperature=0.6))
    n = (ctx + 1 + P - 1) // P
    r.pages = list(range(nxt, nxt + n)); nxt += n
    r.num_computed = ctx
    reqs.append(r)
sampler = Sampler()
sps = [r.sampling for r in reqs]


def timeit(fn, it=50):
    fn(); torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(it):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / it * 1e3


logits = runner.forward_decode(reqs)
full = timeit(lambda: sampler(runner.forward_decode(reqs), sps))
fwd = timeit(lambda: runner.forward_decode(reqs))
replay = timeit(lambda: runner.graphs[48].replay())
samp = timeit(lambda: sampler(logits, sps))
greedy = timeit(lambda: logits.argmax(-1).tolist())
t = time.perf_counter()
for _ in range(200):
    runner._decode_host_arrays(reqs)
prep = (time.perf_counter() - t) / 200 * 1e3
print(f"bs={bs} ctx={ctx}: full step {full:.2f} ms | forward_decode {fwd:.2f} | graph replay only {replay:.2f} "
      f"| sampling(temp 0.6) {samp:.2f} | greedy argmax {greedy:.2f} | host array prep (CPU) {prep:.3f}")
