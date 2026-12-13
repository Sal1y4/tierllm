#!/usr/bin/env bash
# Repeated multi-turn runs: 32 sessions x 6 rounds, <=16 in flight, GPU KV pool
# 32,768 tokens, for Qwen3-0.6B and 1.7B. Per repetition (interleaved, so slow
# drift of the machine hits every config alike):
#   tierllm_host             : radix + CPU tier 4,500 pages (72,000 tokens), write_back, prefetch on
#   tierllm_gpu_only         : radix, no CPU tier (evicted history is recomputed)
#   sglang_hicache           : sglang 1.0.0 (+ local fix for issue #50790) HiCache write_back,
#                              8 GB host (69,760 tokens), layer_first + direct IO, decode graphs to bs 64
#   sglang_hicache_kernel_io : the same with kernel IO
# Summaries: python scripts/summarize_repeat.py
set -u
cd "$(dirname "$0")/.."
. scripts/common_env.sh
REPS=${REPS:-5}
W="--sessions 32 --rounds 6 --first-len 1200 --turn-len 300 --out-len 100 --clients 16"
SGKW='"max_total_tokens": 32768, "page_size": 16, "max_running_requests": 64, "chunked_prefill_size": 2048, "cuda_graph_max_bs_decode": 64, "enable_hierarchical_cache": true, "hicache_size": 8, "hicache_mem_layout": "layer_first", "hicache_write_policy": "write_back"'
for m in 0.6B 1.7B; do
  tag=$(echo $m | tr A-Z a-z); OUT=results/multiturn/repeat/$tag; mkdir -p $OUT
  for i in $(seq 1 $REPS); do
    echo "== $m rep $i"
    PYTHONPATH=. timeout 900 $PY scripts/bench_multiturn.py --model Qwen/Qwen3-$m $W --gpu-pages 2048 --host-pages 4500 \
      --label tierllm_host --out $OUT/tierllm_host_$i.json 2>&1 | grep -E '"time_s"|Error|Traceback'
    PYTHONPATH=. timeout 900 $PY scripts/bench_multiturn.py --model Qwen/Qwen3-$m $W --gpu-pages 2048 \
      --label tierllm_gpu_only --out $OUT/tierllm_gpu_only_$i.json 2>&1 | grep -E '"time_s"|Error|Traceback'
    for io in direct kernel; do
      name=sglang_hicache; [ $io = kernel ] && name=sglang_hicache_kernel_io
      ( sglang_env
        cd scripts && PYTHONPATH=.. timeout 900 $SGPY bench_multiturn_sglang.py --model Qwen/Qwen3-$m $W \
          --label $name --extra "{$SGKW, \"hicache_io_backend\": \"$io\"}" --out ../$OUT/${name}_$i.json 2>&1 \
          | grep -E '"time_s"|Error|Traceback|illegal' )
    done
    free -g | awk 'NR==2{print "  mem used GB:", $3}'
  done
done
