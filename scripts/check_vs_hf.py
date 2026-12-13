"""Greedy outputs of the engine vs HF transformers, token by token.

fp32: every token must match (the engine runs fp32 kernels without TF32).
bf16: bf16 rounding differs between implementations (HF eager vs HF sdpa
already disagree), so we report where the first divergence happens and the
HF top-1/top-2 logit margin there: a divergence at a near-tie is rounding,
one at a large margin would be a bug.

The engine runs with every feature on and stressed: a small GPU pool so the
radix cache evicts to the host tier and loads back, chunked prefill with a
small chunk, CUDA graphs, and a second round that reuses cached prefixes
(multi-turn style: round-1 prompt + output + new text).
"""

from __future__ import annotations

import argparse
import gc
import json
import random

import torch

from tierllm.config import EngineConfig, resolve_model_path
from tierllm.engine.engine import LLMEngine
from tierllm.engine.request import SamplingParams

PROMPTS = [
    "The capital of France is",
    "Write a short story about a robot who learns to paint.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Explain the difference between TCP and UDP in networking.",
    "List five prime numbers greater than 100:",
    "Translate to French: The weather is nice today and I want to go for a walk in the park.",
    "In 1905, Albert Einstein published four papers that",
    "Q: What is the KV cache in transformer inference?\nA:",
]


def hf_generate(path, prompts, max_new, dtype):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).cuda().eval()
    outs, margins = [], []
    for p in prompts:
        ids = torch.tensor([p], device="cuda")
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=max_new, do_sample=False, output_scores=True,
                           return_dict_in_generate=True, eos_token_id=None, pad_token_id=0,
                           temperature=None, top_p=None, top_k=None)
        outs.append(g.sequences[0, len(p):].tolist())
        sc = torch.stack(g.scores)[:, 0].float()
        top2 = sc.topk(2, -1).values
        margins.append((top2[:, 0] - top2[:, 1]).tolist())
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return outs, margins


def engine_generate(path, rounds, max_new, dtype, **cfg):
    eng = LLMEngine(EngineConfig(model=path, dtype=dtype, **cfg))
    sp = SamplingParams(max_new_tokens=max_new, ignore_eos=True)
    results = []
    for prompts in rounds:
        reqs = eng.generate(prompts, sp)
        results.append([r.output_ids for r in reqs])
        eng.cache.check_invariants()
    stats = (dict(eng.scheduler.stats), eng.cache.stats.__dict__.copy(),
             dict(eng.cache.transfer.stats) if eng.cache.transfer else {})
    eng.shutdown()
    del eng
    gc.collect()
    torch.cuda.empty_cache()
    return results, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--gpu-pages", type=int, default=96)
    ap.add_argument("--host-pages", type=int, default=512)
    ap.add_argument("--policy", default="write_back")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--no-overlap", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    path = resolve_model_path(args.model)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    r1 = [tok.encode(p) for p in PROMPTS]

    # Round 1 on HF gives the outputs that build round-2 prompts.
    hf1, m1 = hf_generate(path, r1, args.max_new, dtype)
    rng = random.Random(0)
    follow = [" Can you say more?", " Summarize that in one line.", " Why?", " Give an example."]
    r2 = [p + o + tok.encode(rng.choice(follow)) for p, o in zip(r1, hf1)]
    hf2, m2 = hf_generate(path, r2, args.max_new, dtype)

    # Filler round between them: unrelated prompts push round-1 KV out of the
    # small GPU pool into the host tier, so round 2 must load it back.
    filler = [[rng.randrange(1000, 30000) for _ in range(rng.randrange(150, 300))] for _ in range(8)]
    eng, stats = engine_generate(
        path, [r1, filler, r2], args.max_new, dtype,
        num_gpu_pages=args.gpu_pages, num_host_pages=args.host_pages, tier_policy=args.policy,
        chunk_size=args.chunk, enable_cuda_graph=not args.no_graph, enable_overlap=not args.no_overlap, max_model_len=1024,
        cuda_graph_max_bs=16, max_running=16,
    )
    report = {"model": args.model, "dtype": args.dtype, "max_new": args.max_new,
              "config": vars(args), "requests": []}
    n_tok = n_match_prefix = n_exact = 0
    for rnd, (hf, mg, ours, prompts) in enumerate([(hf1, m1, eng[0], r1), (hf2, m2, eng[2], r2)]):
        for i, (a, b, margin) in enumerate(zip(hf, ours, mg)):
            div = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
            n_tok += len(a)
            n_match_prefix += len(a) if div is None else div
            n_exact += div is None
            report["requests"].append({
                "round": rnd + 1, "idx": i, "prompt_len": len(prompts[i]), "first_divergence": div,
                "hf_margin_at_divergence": None if div is None else round(margin[div], 4),
            })
    report["exact_requests"] = f"{n_exact}/{len(report['requests'])}"
    report["matching_prefix_tokens"] = f"{n_match_prefix}/{n_tok}"
    report["engine_stats"] = stats
    print(json.dumps(report, indent=1))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
