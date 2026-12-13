#!/usr/bin/env bash
# nano-vllm 0.2.0 (separate venv, $NANOPY: torch 2.11+cu128, flash-attn 2.8.3
# prebuilt wheel from mjun0812/flash-attention-prebuild-wheels v0.9.4) on:
#  - the offline workload, KV pool 59,392 tokens (232 blocks of 256; tierllm and
#    sglang use 59,440), max 256 running, 8192 batched tokens; 3 runs
#  - the multi-turn workload, KV pool 32,768 tokens (128 blocks), max 64 running,
#    2048 batched tokens (as tierllm and sglang), 0.6B and 1.7B
set -u
cd "$(dirname "$0")/.."
. scripts/common_env.sh
export HF_HUB_OFFLINE=1
mkdir -p results/offline/aligned results/multiturn/nanovllm_0.6b results/multiturn/nanovllm_1.7b
for i in ${OFF_RUNS:-1 2 3}; do
  (cd scripts && PYTHONPATH=.. timeout 900 $NANOPY bench_nanovllm.py offline --kv-tokens 59392 \
     --out ../results/offline/aligned/nanovllm_$i.json 2>&1 | grep -E 'KV pool|"output_tok_per_s"|Error|Traceback')
done
for m in 0.6B 1.7B; do
  tag=$(echo $m | tr A-Z a-z)
  (cd scripts && PYTHONPATH=.. timeout 900 $NANOPY bench_nanovllm.py multiturn --model Qwen/Qwen3-$m --kv-tokens 32768 \
     --max-batched-tokens 2048 --max-num-seqs 64 \
     --out ../results/multiturn/nanovllm_$tag/nanovllm_prefix_cache.json 2>&1 \
     | grep -E 'KV pool|"(time_s|ttft_mean_ms|ttft_p90_ms|hit_rate)"|Error|Traceback')
done
free -g | awk 'NR==2{print "mem used GB:", $3}'
