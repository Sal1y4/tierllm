"""Summarize results/multiturn/repeat/<model>/<config>_<i>.json.

Per run: total time; TTFT mean / P50 / P99 over its 192 requests; TPOT
(time per output token after the first) = (latency - ttft) / (out - 1),
averaged over requests. Across runs: mean +- sample std of each.
"""

import glob
import json
import os
import re
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results/multiturn/repeat"
out = {}
for mdir in sorted(glob.glob(f"{root}/*")):
    model = os.path.basename(mdir)
    groups = {}
    for f in sorted(glob.glob(f"{mdir}/*.json")):
        cfg = re.sub(r"_\d+\.json$", "", os.path.basename(f))
        groups.setdefault(cfg, []).append(json.load(open(f)))
    for cfg, runs in groups.items():
        per = []
        for j in runs:
            rec = j["records"]
            ttft = np.array([r["ttft_ms"] for r in rec])
            tpot = np.array([(r["latency_ms"] - r["ttft_ms"]) / (r["out"] - 1) for r in rec if r["out"] > 1])
            per.append({"time_s": j["summary"]["time_s"], "ttft_mean": ttft.mean(),
                        "ttft_p50": np.percentile(ttft, 50), "ttft_p99": np.percentile(ttft, 99),
                        "tpot_mean": tpot.mean(), "hit_rate": j["summary"]["hit_rate"], "n": len(rec)})
        agg = {"runs": len(per)}
        for k in per[0]:
            v = np.array([p[k] for p in per], dtype=float)
            agg[k] = {"mean": round(v.mean(), 3), "std": round(v.std(ddof=1), 3) if len(v) > 1 else 0.0,
                      "all": [round(x, 3) for x in v]}
        out.setdefault(model, {})[cfg] = agg

for model, cfgs in out.items():
    print(f"\n## {model}")
    print("| config | runs | time s (mean ± std) | TTFT mean ms | TTFT P50 ms | TTFT P99 ms | TPOT ms | hit |")
    print("|---|---|---|---|---|---|---|---|")
    for cfg, a in cfgs.items():
        print(f"| {cfg} | {a['runs']} | {a['time_s']['mean']:.2f} ± {a['time_s']['std']:.2f} "
              f"| {a['ttft_mean']['mean']:.0f} ± {a['ttft_mean']['std']:.0f} "
              f"| {a['ttft_p50']['mean']:.0f} | {a['ttft_p99']['mean']:.0f} "
              f"| {a['tpot_mean']['mean']:.2f} ± {a['tpot_mean']['std']:.2f} | {a['hit_rate']['mean']:.3f} |")
json.dump(out, open(f"{root}/summary.json", "w"), indent=1)
