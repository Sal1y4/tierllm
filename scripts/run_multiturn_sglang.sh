#!/usr/bin/env bash
# sglang on the multi-turn workload (single runs), with the same GPU KV pool
# (32,768 tokens), page size 16, max running 64, chunk 2048, and an 8 GB host
# tier for HiCache (69,760 tokens; tierllm's host tier is 4,500 pages = 72,000 tokens).
# Decode CUDA graphs up to bs 64: the default on this GPU stops at 8 and the
# workload runs up to 16 requests at once.
# sglang used: 1.0.0 + a local fix for sglang issue #50790 (HiCache write_back admission).
# HiCache here uses layer_first + direct IO. layer_first + kernel IO is faster
# on this workload; scripts/run_multiturn_repeat.sh runs both, 5 times each.
set -u
cd "$(dirname "$0")/.."
. scripts/common_env.sh
sglang_env
OUT=results/multiturn/sglang_${MODEL_TAG:-0.6b}; mkdir -p $OUT
BASE='"max_total_tokens": 32768, "page_size": 16, "max_running_requests": 64, "chunked_prefill_size": 2048, "cuda_graph_max_bs_decode": 64'
HC='"enable_hierarchical_cache": true, "hicache_size": 8, "hicache_mem_layout": "layer_first", "hicache_io_backend": "direct"'
run() { name=$1; extra=$2; echo "== $name"
  (cd scripts && PYTHONPATH=.. timeout 1500 $SGPY bench_multiturn_sglang.py --model ${MODEL:-Qwen/Qwen3-0.6B} \
     --label $name --extra "{$extra}" --out ../$OUT/$name.json 2>&1 | grep -E '"(time_s|ttft_mean_ms|ttft_p90_ms|hit_rate)"|Error|Traceback' | head -8)
  free -g | awk 'NR==2{print "  mem used GB:", $3}'; }
run sglang_radix_gpu_only "$BASE"
run sglang_hicache_write_back "$BASE, $HC, \"hicache_write_policy\": \"write_back\""
run sglang_hicache_write_through "$BASE, $HC, \"hicache_write_policy\": \"write_through\""
