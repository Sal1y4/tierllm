"""Same offline workload as bench_offline.py, run through sglang's offline
Engine (run with the sglang venv)."""

import argparse
import json
import time
from random import randint, seed

import sglang as sgl

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
ap.add_argument("--num-seqs", type=int, default=256)
ap.add_argument("--max-input", type=int, default=1024)
ap.add_argument("--max-output", type=int, default=1024)
ap.add_argument("--mem", type=float, default=0.8)
ap.add_argument("--extra", default="{}", help="JSON dict of extra Engine kwargs")
ap.add_argument("--out", default=None)
args = ap.parse_args()

seed(0)
prompts = [[randint(0, 10000) for _ in range(randint(100, args.max_input))] for _ in range(args.num_seqs)]
sps = [dict(temperature=0.6, ignore_eos=True, max_new_tokens=randint(100, args.max_output))
       for _ in range(args.num_seqs)]

if __name__ == "__main__":
    llm = sgl.Engine(model_path=args.model, mem_fraction_static=args.mem, log_level="warning",
                     **json.loads(args.extra))
    llm.generate(input_ids=[[1, 2, 3]], sampling_params=dict(max_new_tokens=8))
    t = time.perf_counter()
    outs = llm.generate(input_ids=prompts, sampling_params=sps)
    dt = time.perf_counter() - t
    out_tok = sum(o["meta_info"]["completion_tokens"] for o in outs)
    res = {"engine": f"sglang {sgl.__version__}", "model": args.model, "num_seqs": args.num_seqs,
           "time_s": round(dt, 2), "output_tokens": out_tok, "output_tok_per_s": round(out_tok / dt, 1),
           "args": vars(args)}
    print(json.dumps(res, indent=1))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)
    llm.shutdown()
