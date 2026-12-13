"""Offline throughput, same workload as nano-vllm's bench.py: 256 requests,
random token prompts of 100-1024 tokens, 100-1024 output tokens each,
ignore_eos. Reports output tokens/s over the whole run."""

import argparse
import json
import logging
import time
from random import randint, seed

import torch

from tierllm.config import EngineConfig
from tierllm.engine.engine import LLMEngine
from tierllm.engine.request import SamplingParams

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
ap.add_argument("--num-seqs", type=int, default=256)
ap.add_argument("--max-input", type=int, default=1024)
ap.add_argument("--max-output", type=int, default=1024)
ap.add_argument("--chunk", type=int, default=8192)
ap.add_argument("--max-running", type=int, default=256)
ap.add_argument("--graph-bs", type=int, default=256)
ap.add_argument("--no-graph", action="store_true")
ap.add_argument("--no-radix", action="store_true")
ap.add_argument("--no-overlap", action="store_true")
ap.add_argument("--no-fused", action="store_true")
ap.add_argument("--mem", type=float, default=0.85)
ap.add_argument("--gpu-pages", type=int, default=None)
ap.add_argument("--out", default=None)
args = ap.parse_args()
logging.basicConfig(level=logging.INFO)

seed(0)
prompts = [[randint(0, 10000) for _ in range(randint(100, args.max_input))] for _ in range(args.num_seqs)]
sps = [SamplingParams(temperature=0.6, ignore_eos=True, max_new_tokens=randint(100, args.max_output))
       for _ in range(args.num_seqs)]
eng = LLMEngine(EngineConfig(model=args.model, chunk_size=args.chunk, max_running=args.max_running,
                             cuda_graph_max_bs=args.graph_bs, enable_cuda_graph=not args.no_graph,
                             enable_radix_cache=not args.no_radix, gpu_memory_utilization=args.mem, num_gpu_pages=args.gpu_pages,
                             max_model_len=4096, enable_overlap=not args.no_overlap,
                             fused_kernels=not args.no_fused))
eng.generate([[1, 2, 3]], SamplingParams(max_new_tokens=8))  # warmup
t = time.perf_counter()
reqs = eng.generate(prompts, sps)
dt = time.perf_counter() - t
out_tok = sum(len(r.output_ids) for r in reqs)
res = {"engine": "tierllm", "model": args.model, "num_seqs": args.num_seqs, "time_s": round(dt, 2),
       "output_tokens": out_tok, "output_tok_per_s": round(out_tok / dt, 1),
       "kv_pages": eng.runner.num_pages, "scheduler": eng.scheduler.stats, "args": vars(args)}
print(json.dumps(res, indent=1))
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
eng.shutdown()
