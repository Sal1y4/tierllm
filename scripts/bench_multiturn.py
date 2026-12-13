"""Multi-turn conversations, the workload tiered KV exists for.

``--sessions`` conversations, each ``--rounds`` turns. Turn 1 sends a
``--first-len`` token context; every later turn sends the whole history
(previous prompt + answer) plus ``--turn-len`` new tokens. Requests are
issued round by round across sessions (turn r of every session before turn
r+1 of any), with at most ``--clients`` requests in flight, so a session's
history must survive while all other sessions take a turn: more history than
the GPU pool holds forces eviction, and then the host tier decides whether a
returning session reloads its KV or recomputes it.

Every config does identical work (fixed output lengths, ignore_eos), so
time and TTFT differences come from caching only.
"""

import argparse
import json
import logging
import random
import time
from collections import deque

import numpy as np

from tierllm.config import EngineConfig
from tierllm.engine.engine import LLMEngine
from tierllm.engine.request import SamplingParams


def make_workload(a):
    rng = random.Random(a.seed)
    firsts = [[rng.randrange(1000, 30000) for _ in range(a.first_len)] for _ in range(a.sessions)]
    turns = [[[rng.randrange(1000, 30000) for _ in range(a.turn_len)] for _ in range(a.rounds - 1)]
             for _ in range(a.sessions)]
    outs = [[rng.randrange(a.out_len // 2, a.out_len + 1) for _ in range(a.rounds)] for _ in range(a.sessions)]
    return firsts, turns, outs


def run(a, eng: LLMEngine):
    firsts, turns, outs = make_workload(a)
    history = [list(f) for f in firsts]
    order = deque((r, s) for r in range(a.rounds) for s in range(a.sessions))
    busy = set()  # sessions with a request in flight
    inflight = {}
    records = []
    t0 = time.perf_counter()
    while order or inflight:
        # Issue in round order while there are free client slots; a session's
        # next turn waits for its previous answer.
        while order and len(inflight) < a.clients and order[0][1] not in busy:
            r, s = order.popleft()
            prompt = history[s] if r == 0 else history[s] + turns[s][r - 1]
            req = eng.add_request(prompt, SamplingParams(max_new_tokens=outs[s][r], ignore_eos=True))
            inflight[req.rid] = (req, r, s, len(prompt))
            busy.add(s)
        for req in eng.step():
            _, r, s, plen = inflight.pop(req.rid)
            busy.discard(s)
            history[s] = req.prompt_ids + req.output_ids
            records.append({"round": r, "session": s, "prompt_len": plen,
                            "cached": req.cached_tokens_total, "host_loaded": req.host_loaded_tokens,
                            "ttft_ms": (req.first_token_time - req.arrival) * 1e3,
                            "latency_ms": (req.finish_time - req.arrival) * 1e3,
                            "out": len(req.output_ids)})
    dt = time.perf_counter() - t0
    return records, dt


def summarize(records, dt, eng, label):
    ttft = np.array([x["ttft_ms"] for x in records])
    later = np.array([x["ttft_ms"] for x in records if x["round"] > 0])
    prompt = sum(x["prompt_len"] for x in records)
    cached = sum(x["cached"] for x in records)
    sch = eng.scheduler.stats
    tr = eng.cache.transfer.stats if eng.cache.transfer else {}
    return {
        "label": label, "time_s": round(dt, 2), "requests": len(records),
        "input_tok_per_s": round(prompt / dt), "output_tok_per_s": round(sum(x["out"] for x in records) / dt),
        "ttft_mean_ms": round(ttft.mean(), 1), "ttft_p50_ms": round(np.percentile(ttft, 50), 1),
        "ttft_p90_ms": round(np.percentile(ttft, 90), 1), "ttft_p99_ms": round(np.percentile(ttft, 99), 1),
        "ttft_later_rounds_mean_ms": round(later.mean(), 1) if len(later) else None,
        "prompt_tokens": prompt, "cache_hit_tokens": cached, "hit_rate": round(cached / prompt, 3),
        "host_loaded_tokens": sum(x["host_loaded"] for x in records),
        "prefill_tokens_computed": sch["prefill_tokens"], "retractions": sch["retractions"],
        "evicted_pages": eng.cache.stats.evicted_pages, "dropped_pages": eng.cache.stats.dropped_pages,
        "host_skipped_tokens": eng.cache.stats.host_skipped_tokens,
        "host_load_waits": eng.scheduler.stats["host_load_waits"],
        "d2h_pages": tr.get("d2h_pages", 0), "h2d_pages": tr.get("h2d_pages", 0),
        "blocking_waits": tr.get("blocking_waits", 0),
        "blocking_wait_ms": round(tr.get("blocking_wait_s", 0) * 1e3, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--sessions", type=int, default=48)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--first-len", type=int, default=1500)
    ap.add_argument("--turn-len", type=int, default=200)
    ap.add_argument("--out-len", type=int, default=100)
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--gpu-pages", type=int, default=2048)
    ap.add_argument("--host-pages", type=int, default=0)
    ap.add_argument("--policy", default="write_back")
    ap.add_argument("--no-radix", action="store_true")
    ap.add_argument("--no-prefetch", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    cfg = EngineConfig(model=a.model, num_gpu_pages=a.gpu_pages, num_host_pages=a.host_pages,
                       tier_policy=a.policy, enable_radix_cache=not a.no_radix,
                       enable_prefetch=not a.no_prefetch, enable_cuda_graph=not a.no_graph,
                       chunk_size=a.chunk, max_model_len=4096, max_running=64, cuda_graph_max_bs=64)
    eng = LLMEngine(cfg)
    eng.generate([[1, 2, 3] * 100], SamplingParams(max_new_tokens=4))  # warm up kernels
    eng.cache.wait_transfers()
    eng.scheduler.stats = {k: 0 if isinstance(v, int) else 0.0 for k, v in eng.scheduler.stats.items()}
    records, dt = run(a, eng)
    label = a.label or ("no-radix" if a.no_radix else f"radix+host{a.host_pages}-{a.policy}" if a.host_pages
                        else "radix-gpu-only")
    res = summarize(records, dt, eng, label)
    res["config"] = vars(a)
    eng.cache.wait_transfers()
    eng.cache.check_invariants()
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump({"summary": res, "records": records}, open(a.out, "w"), indent=1)
    eng.shutdown()


if __name__ == "__main__":
    main()
