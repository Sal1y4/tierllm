#!/usr/bin/env bash
# Offline throughput, tierllm vs sglang with the same KV pool size (tokens),
# max running requests, chunk size and CUDA-graph max batch. 3 runs each.
set -u
cd "$(dirname "$0")/.."
. scripts/common_env.sh
OUT=results/offline/aligned; mkdir -p $OUT
TOK=59440   # KV pool tokens (3715 pages x 16)
for i in ${TIER_RUNS:-1 2 3}; do
  PYTHONPATH=. $PY scripts/bench_offline.py --mem 0.9 \
    --gpu-pages 3715 --max-running 256 --graph-bs 256 --chunk 8192 --out $OUT/tierllm_$i.json 2>&1 | grep -E '"output_tok_per_s"'
done
for i in 1 2 3; do
  ( sglang_env
    timeout 1200 $SGPY scripts/bench_sglang_offline.py --mem 0.85 \
      --extra "{\"max_total_tokens\": $TOK, \"max_running_requests\": 256, \"chunked_prefill_size\": 8192, \"cuda_graph_max_bs_decode\": 256}" \
      --out $OUT/sglang_$i.json 2>&1 | grep -E '"output_tok_per_s"|Error|error' | tail -3 )
done
