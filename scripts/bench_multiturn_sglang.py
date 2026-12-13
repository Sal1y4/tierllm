"""The bench_multiturn.py workload driven through sglang's offline Engine
(async, streaming, so TTFT is measured from submission to the first chunk).
Same sessions, same token ids, same issue order and in-flight limit."""

import argparse
import asyncio
import json
import time
from collections import deque

import numpy as np
import sglang as sgl

from bench_multiturn import make_workload


async def run(a, llm):
    firsts, turns, outs = make_workload(a)
    history = [list(f) for f in firsts]
    order = deque((r, s) for r in range(a.rounds) for s in range(a.sessions))
    busy, tasks, records = set(), set(), []

    async def one(r, s, prompt):
        t0 = time.perf_counter()
        first, out_ids, meta = None, [], None
        gen = await llm.async_generate(input_ids=prompt, stream=True,
                                       sampling_params=dict(max_new_tokens=outs[s][r], ignore_eos=True,
                                                            temperature=0))
        async for chunk in gen:
            if first is None:
                first = time.perf_counter()
            out_ids = chunk.get("output_ids", out_ids)
            meta = chunk["meta_info"]
        end = time.perf_counter()
        return r, s, prompt, out_ids, meta, (first - t0) * 1e3, (end - t0) * 1e3

    t0 = time.perf_counter()
    while order or tasks:
        while order and len(tasks) < a.clients and order[0][1] not in busy:
            r, s = order.popleft()
            prompt = history[s] if r == 0 else history[s] + turns[s][r - 1]
            busy.add(s)
            tasks.add(asyncio.create_task(one(r, s, prompt)))
        done, tasks = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            r, s, prompt, out_ids, meta, ttft, lat = t.result()
            busy.discard(s)
            history[s] = prompt + list(out_ids)
            records.append({"round": r, "session": s, "prompt_len": len(prompt),
                            "cached": meta.get("cached_tokens", 0), "ttft_ms": ttft, "latency_ms": lat,
                            "out": meta["completion_tokens"],
                            # Where the hit came from (device / host), when sglang reports it.
                            "cached_details": meta.get("cached_tokens_details"),
                            "meta_keys": sorted(meta.keys()) if not records else None})
    return records, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--sessions", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--first-len", type=int, default=1200)
    ap.add_argument("--turn-len", type=int, default=300)
    ap.add_argument("--out-len", type=int, default=100)
    ap.add_argument("--clients", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="sglang")
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    kw = dict(model_path=a.model, log_level="warning", mem_fraction_static=0.85)
    kw.update(json.loads(a.extra))
    llm = sgl.Engine(**kw)
    llm.generate(input_ids=[[1, 2, 3] * 100], sampling_params=dict(max_new_tokens=4))
    llm.flush_cache()
    # The Engine's tokenizer manager lives on the loop created in Engine();
    # asyncio.run() would start a second loop and the streams never resolve.
    records, dt = llm.loop.run_until_complete(run(a, llm))
    ttft = np.array([x["ttft_ms"] for x in records])
    prompt = sum(x["prompt_len"] for x in records)
    cached = sum(x["cached"] for x in records)
    res = {"label": a.label, "engine": f"sglang {sgl.__version__}", "time_s": round(dt, 2),
           "requests": len(records), "ttft_mean_ms": round(ttft.mean(), 1),
           "ttft_p50_ms": round(np.percentile(ttft, 50), 1), "ttft_p90_ms": round(np.percentile(ttft, 90), 1),
           "ttft_p99_ms": round(np.percentile(ttft, 99), 1), "prompt_tokens": prompt,
           "cache_hit_tokens": cached, "hit_rate": round(cached / prompt, 3),
           "output_tokens": sum(x["out"] for x in records), "config": vars(a), "engine_kwargs": kw}
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump({"summary": res, "records": records}, open(a.out, "w"), indent=1)
    llm.shutdown()


if __name__ == "__main__":
    main()
