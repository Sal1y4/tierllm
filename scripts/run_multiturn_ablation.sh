#!/usr/bin/env bash
# Multi-turn ablation: same workload, caching features switched on one by one.
set -u
cd "$(dirname "$0")/.."
. scripts/common_env.sh
OUT=results/multiturn/${MODEL_TAG:-0.6b}
mkdir -p $OUT
COMMON="--model ${MODEL:-Qwen/Qwen3-0.6B} --sessions 32 --rounds 6 --first-len 1200 --turn-len 300 --out-len 100 --clients 16 --gpu-pages ${GPU_PAGES:-2048} $*"
HOST=${HOST_PAGES:-4500}
run() { name=$1; shift; echo "== $name"; PYTHONPATH=. $PY scripts/bench_multiturn.py $COMMON --label $name --out $OUT/$name.json "$@" 2>&1 | grep -E '"(time_s|ttft_mean_ms|ttft_p90_ms|hit_rate|prefill_tokens_computed|retractions|blocking_waits)"'; free -g | awk 'NR==2{print "  mem used GB:", $3}'; }
run no_radix --no-radix
run radix_gpu_only
run host_write_back --host-pages $HOST --no-prefetch
run host_write_back_prefetch --host-pages $HOST
run host_write_through_prefetch --host-pages $HOST --policy write_through
