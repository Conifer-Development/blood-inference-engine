#!/usr/bin/env bash
# Runs `bie bench` and llama.cpp's llama-bench in turn on the same models and threads.
#   scripts/bench.sh BIE LLAMA_BIN_DIR MODEL.gguf...
# THREADS defaults to every CPU. Run it on an otherwise idle machine.
set -euo pipefail
bie=$1 llama=$2
shift 2
threads=${THREADS:-$(nproc)}
cpus=0-$((threads - 1))
for model in "$@"; do
  echo "== ${model##*/}, $threads threads"
  for _ in 1 2; do
    echo "bie"
    taskset -c "$cpus" "$bie" bench "$model" --prompt 512 -n 128 --repeat 3 | tail -n +2
    echo "llama.cpp"
    taskset -c "$cpus" "$llama/llama-bench" -m "$model" -p 512 -n 128 -r 3 -t "$threads" -o jsonl 2>/dev/null |
      jq -r '"\(if .n_prompt > 0 then "prompt of \(.n_prompt)" else "\(.n_gen) tokens" end): \(.avg_ts * 10 | round / 10) tokens/s (sd \(.stddev_ts * 10 | round / 10))"'
  done
done
