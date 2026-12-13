import logging
import time

import torch

from tierllm.config import EngineConfig
from tierllm.engine.engine import LLMEngine
from tierllm.engine.request import SamplingParams

logging.basicConfig(level=logging.INFO)
eng = LLMEngine(EngineConfig(model="Qwen/Qwen3-0.6B", num_host_pages=256, chunk_size=512))
tok = eng.tokenizer
prompts = ["The capital of France is", "Write a haiku about GPUs:", "1, 2, 3, 4, 5,",
           "Explain KV cache in one sentence:"]
t = time.perf_counter()
reqs = eng.generate(prompts, SamplingParams(max_new_tokens=40))
dt = time.perf_counter() - t
for r in reqs:
    print(repr(tok.decode(r.output_ids)))
print(f"{dt:.2f}s", eng.scheduler.stats, eng.cache.stats)
# throughput-ish: 64 random prompts
import random
rng = random.Random(0)
ps = [[rng.randrange(1000, 20000) for _ in range(rng.randrange(100, 800))] for _ in range(128)]
t = time.perf_counter()
reqs = eng.generate(ps, SamplingParams(max_new_tokens=128, ignore_eos=True))
dt = time.perf_counter() - t
out = sum(len(r.output_ids) for r in reqs)
inp = sum(len(r.prompt_ids) for r in reqs)
print(f"128 reqs: {dt:.2f}s, {out/dt:.0f} out tok/s, {(inp+out)/dt:.0f} total tok/s", eng.scheduler.stats)
eng.cache.check_invariants()
eng.shutdown()
