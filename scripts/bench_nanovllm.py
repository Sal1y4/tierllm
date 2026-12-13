"""nano-vllm on the same two workloads as tierllm and sglang.

offline:    nano-vllm's own bench.py workload (256 requests, seed 0), which
            bench_offline.py copies; same KV pool size in tokens.
multiturn:  the bench_multiturn.py workload, driven step by step through
            nano-vllm's scheduler (it has no async API); TTFT is the time from
            add to the end of the step that produced the first token.

nano-vllm sizes its KV pool from gpu_memory_utilization only, so the pool is
capped by patching ModelRunner.allocate_kv_cache (--kv-tokens). Its prefix
cache works on 256-token blocks; it has no host tier.
"""

import argparse
import json
import os
import time
from collections import deque
from random import randint, seed

import numpy as np
import torch
from huggingface_hub import snapshot_download

import nanovllm.engine.model_runner as mr
from nanovllm import LLM, SamplingParams
from nanovllm.engine.sequence import Sequence

KV_TOKENS = None


def _capped_allocate_kv_cache(self):
    """Upstream allocate_kv_cache, with the block count capped."""
    config = self.config
    hf_config = config.hf_config
    free, total = torch.cuda.mem_get_info()
    used = total - free
    peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
    current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
    num_kv_heads = hf_config.num_key_value_heads // self.world_size
    head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
    block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
    config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
    if KV_TOKENS:
        assert config.num_kvcache_blocks >= KV_TOKENS // self.block_size, "not enough memory for --kv-tokens"
        config.num_kvcache_blocks = KV_TOKENS // self.block_size
    print(f"nano-vllm KV pool: {config.num_kvcache_blocks} blocks x {self.block_size} = "
          f"{config.num_kvcache_blocks * self.block_size} tokens", flush=True)
    self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size,
                                num_kv_heads, head_dim)
    layer_id = 0
    for module in self.model.modules():
        if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
            module.k_cache = self.kv_cache[0, layer_id]
            module.v_cache = self.kv_cache[1, layer_id]
            layer_id += 1


def offline(a, llm):
    seed(0)
    prompts = [[randint(0, 10000) for _ in range(randint(100, 1024))] for _ in range(256)]
    sps = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, 1024)) for _ in range(256)]
    t = time.time()
    llm.generate(prompts, sps, use_tqdm=False)
    dt = time.time() - t
    total = sum(sp.max_tokens for sp in sps)
    return {"time_s": round(dt, 2), "output_tokens": total, "output_tok_per_s": round(total / dt, 1)}


def multiturn(a, llm):
    from bench_multiturn import make_workload
    firsts, turns, outs = make_workload(a)
    history = [list(f) for f in firsts]
    order = deque((r, s) for r in range(a.rounds) for s in range(a.sessions))
    busy, inflight, records = set(), {}, []
    sched = llm.scheduler
    t0 = time.perf_counter()
    while order or inflight:
        while order and len(inflight) < a.clients and order[0][1] not in busy:
            r, s = order.popleft()
            prompt = history[s] if r == 0 else history[s] + turns[s][r - 1]
            seq = Sequence(prompt, SamplingParams(temperature=0.6, max_tokens=outs[s][r], ignore_eos=True))
            sched.add(seq)
            inflight[seq.seq_id] = {"seq": seq, "round": r, "session": s, "prompt_len": len(prompt),
                                    "t_add": time.perf_counter(), "first": None, "cached": 0}
            busy.add(s)
        seqs, is_prefill = sched.schedule()
        if is_prefill:
            # The prefix hit is num_cached_tokens right after the sequence first
            # gets its blocks. nano-vllm then advances the same field as chunked
            # prefill progresses, so read it only on the first schedule.
            for q in seqs:
                rec = inflight.get(q.seq_id)
                if rec and not rec.get("seen"):
                    rec["seen"] = True
                    rec["cached"] = q.num_cached_tokens
        token_ids = llm.model_runner.call("run", seqs, is_prefill)
        sched.postprocess(seqs, token_ids, is_prefill)
        now = time.perf_counter()
        for q in seqs:
            rec = inflight.get(q.seq_id)
            if rec is None:
                continue
            if rec["first"] is None and q.num_completion_tokens >= 1:
                rec["first"] = now
            if q.is_finished:
                inflight.pop(q.seq_id)
                busy.discard(rec["session"])
                history[rec["session"]] = rec["seq"].token_ids[:]
                records.append({"round": rec["round"], "session": rec["session"], "prompt_len": rec["prompt_len"],
                                "cached": rec["cached"], "ttft_ms": (rec["first"] - rec["t_add"]) * 1e3,
                                "latency_ms": (now - rec["t_add"]) * 1e3, "out": q.num_completion_tokens})
    dt = time.perf_counter() - t0
    ttft = np.array([x["ttft_ms"] for x in records])
    prompt = sum(x["prompt_len"] for x in records)
    cached = sum(x["cached"] for x in records)
    return {"time_s": round(dt, 2), "requests": len(records), "ttft_mean_ms": round(ttft.mean(), 1),
            "ttft_p50_ms": round(np.percentile(ttft, 50), 1), "ttft_p90_ms": round(np.percentile(ttft, 90), 1),
            "ttft_p99_ms": round(np.percentile(ttft, 99), 1), "prompt_tokens": prompt,
            "cache_hit_tokens": cached, "hit_rate": round(cached / prompt, 3),
            "output_tokens": sum(x["out"] for x in records)}, records


def main():
    global KV_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["offline", "multiturn"])
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--kv-tokens", type=int, default=None)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--max-batched-tokens", type=int, default=8192)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--sessions", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--first-len", type=int, default=1200)
    ap.add_argument("--turn-len", type=int, default=300)
    ap.add_argument("--out-len", type=int, default=100)
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    KV_TOKENS = a.kv_tokens
    mr.ModelRunner.allocate_kv_cache = _capped_allocate_kv_cache
    path = snapshot_download(a.model, local_files_only=True)
    kw = dict(enforce_eager=False, max_model_len=4096, max_num_seqs=a.max_num_seqs,
              max_num_batched_tokens=a.max_batched_tokens, gpu_memory_utilization=a.mem)
    llm = LLM(path, **kw)
    llm.generate(["Benchmark: "], SamplingParams(), use_tqdm=False)
    records = None
    if a.mode == "offline":
        res = offline(a, llm)
    else:
        res, records = multiturn(a, llm)
    commit = os.popen(f"git -C {os.path.dirname(os.path.dirname(mr.__file__))}/.. log -1 --format=%h").read().strip()
    res.update({"label": f"nano-vllm {a.mode}", "engine": f"nano-vllm @{commit}", "kv_tokens": KV_TOKENS,
                "engine_kwargs": kw, "config": vars(a)})
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump({"summary": res, "records": records}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
