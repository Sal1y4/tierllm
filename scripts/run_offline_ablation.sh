#!/usr/bin/env bash
# Offline throughput ablation, same KV pool as the aligned sglang runs
# (3715 pages = 59,440 tokens). Each optimisation switched off on its own; 3 runs each.
set -u
cd "$(dirname "$0")/.."
. scripts/common_env.sh
OUT=results/offline/ablation; mkdir -p $OUT
for cfg in "full:" "no_overlap:--no-overlap" "no_fused:--no-fused" "no_cuda_graph:--no-graph"; do
  name=${cfg%%:*}; flags=${cfg#*:}
  for i in 1 2 3; do
    PYTHONPATH=. $PY scripts/bench_offline.py --mem 0.9 --gpu-pages 3715 $flags --out $OUT/${name}_$i.json 2>&1 \
      | grep -E '"output_tok_per_s"' | sed "s/^/$name $i /"
  done
done
