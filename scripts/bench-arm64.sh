#!/usr/bin/env bash
# Runs interleaved single-thread and multi-thread arm64 benchmarks on real hardware.
#   scripts/bench-arm64.sh [--bie PATH] [--baseline PATH] [--llama PATH] [--models DIR]
#                          [--rounds N] [--threads 1,all] [--prompt 512] [--gen 64]
#                          [--speedasr DIR WAV] [--phonon DIR WAV] [--parakeet DIR WAV] [--kitten DIR]
# Compares `bie` against an optional baseline `bie` and/or `llama-bench` built for the same ISA,
# taking turns every round so thermal or host variation hits every engine alike.
set -euo pipefail

bie=./bie
baseline=
llama=
models=$HOME/models
rounds=3
threads_spec=1,all
prompt=512
gen=64
speedasr_dir= speedasr_wav=
phonon_dir= phonon_wav=
parakeet_dir= parakeet_wav=
kitten_dir=

while [ $# -gt 0 ]; do
  case $1 in
    --bie) bie=$2; shift 2 ;;
    --baseline) baseline=$2; shift 2 ;;
    --llama) llama=$2; shift 2 ;;
    --models) models=$2; shift 2 ;;
    --rounds) rounds=$2; shift 2 ;;
    --threads) threads_spec=$2; shift 2 ;;
    --prompt) prompt=$2; shift 2 ;;
    --gen) gen=$2; shift 2 ;;
    --speedasr) speedasr_dir=$2; speedasr_wav=$3; shift 3 ;;
    --phonon) phonon_dir=$2; phonon_wav=$3; shift 3 ;;
    --parakeet) parakeet_dir=$2; parakeet_wav=$3; shift 3 ;;
    --kitten) kitten_dir=$2; shift 2 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "bench-arm64: unknown option $1" >&2; exit 2 ;;
  esac
done

[ -x "$bie" ] || { echo "bench-arm64: $bie is not executable" >&2; exit 1; }
[ -z "$baseline" ] || [ -x "$baseline" ] || { echo "bench-arm64: $baseline is not executable" >&2; exit 1; }
[ -z "$llama" ] || [ -x "$llama" ] || { echo "bench-arm64: $llama is not executable" >&2; exit 1; }

all_cpus=$(nproc)
IFS=',' read -r -a raw_threads <<<"$threads_spec"
threads=()
for t in "${raw_threads[@]}"; do
  if [ "$t" = all ]; then threads+=("$all_cpus"); else threads+=("$t"); fi
done

echo "=== machine ==="
uname -srm
echo "cpus: $all_cpus"
awk -F': ' '/^(CPU implementer|CPU part|Features|model name)[[:space:]]*:/ { print; if (++n >= 6) exit }' /proc/cpuinfo || true
if command -v objdump >/dev/null 2>&1; then
  sdot=$(objdump -d --no-show-raw-insn "$bie" 2>/dev/null | grep -cE '\bsdot\b' || true)
  echo "bie: $bie ($sdot sdot instructions)"
else
  echo "bie: $bie"
fi
[ -z "$baseline" ] || echo "baseline: $baseline"
[ -z "$llama" ] || echo "llama-bench: $llama"

run_llm() {
  local model=$1
  local label
  label=$(basename "$model")
  echo ""
  echo "=== $label (prompt=$prompt gen=$gen rounds=$rounds) ==="
  for t in "${threads[@]}"; do
    for r in $(seq 1 "$rounds"); do
      if [ -n "$baseline" ]; then
        printf '  t=%-2s r=%s %-10s ' "$t" "$r" baseline
        "$baseline" bench "$model" --prompt "$prompt" -n "$gen" --ctx $((prompt + gen)) --threads "$t" --repeat 1 2>&1 | tr '\n' ' '; echo ""
      fi
      printf '  t=%-2s r=%s %-10s ' "$t" "$r" bie
      "$bie" bench "$model" --prompt "$prompt" -n "$gen" --ctx $((prompt + gen)) --threads "$t" --repeat 1 2>&1 | tr '\n' ' '; echo ""
      if [ -n "$llama" ]; then
        printf '  t=%-2s r=%s %-10s ' "$t" "$r" llama.cpp
        "$llama" -m "$model" -p "$prompt" -n "$gen" -t "$t" -r 1 -o json 2>/dev/null | python3 -c 'import json,sys; r=json.load(sys.stdin); print(" ".join("p%d/g%d=%.1f" % (x["n_prompt"], x["n_gen"], x["avg_ts"]) for x in r))'
      fi
    done
  done
}

found_llm=0
for pat in '*q4_0*.gguf' '*q8_0*.gguf' '*Q4_0*.gguf' '*Q8_0*.gguf'; do
  for m in "$models"/$pat; do
    [ -f "$m" ] || continue
    found_llm=1
    run_llm "$m"
  done
done
if [ "$found_llm" = 0 ]; then
  echo "note: no Q4_0/Q8_0 .gguf models found in $models"
fi

run_asr() {
  local name=$1 dir=$2 wav=$3
  [ -n "$dir" ] && [ -n "$wav" ] || return 0
  echo ""
  echo "=== $name ($(basename "$wav"), rounds=$rounds) ==="
  for t in "${threads[@]}"; do
    for r in $(seq 1 "$rounds"); do
      if [ -n "$baseline" ]; then
        printf '  t=%-2s r=%s %-10s ' "$t" "$r" baseline
        "$baseline" transcribe "$dir" "$wav" --threads "$t" 2>&1 | tail -n 1
      fi
      printf '  t=%-2s r=%s %-10s ' "$t" "$r" bie
      "$bie" transcribe "$dir" "$wav" --threads "$t" 2>&1 | tail -n 1
    done
  done
}

run_asr speedasr "$speedasr_dir" "$speedasr_wav"
run_asr phonon "$phonon_dir" "$phonon_wav"
run_asr parakeet "$parakeet_dir" "$parakeet_wav"

if [ -n "$kitten_dir" ]; then
  echo ""
  echo "=== kitten --fast-voice (rounds=$rounds) ==="
  tmpwav=$(mktemp --suffix=.wav)
  trap 'rm -f "$tmpwav"' EXIT
  for t in "${threads[@]}"; do
    for r in $(seq 1 "$rounds"); do
      if [ -n "$baseline" ]; then
        printf '  t=%-2s r=%s %-10s ' "$t" "$r" baseline
        "$baseline" speak "$kitten_dir" "The birch canoe slid on the smooth planks." --fast-voice --threads "$t" -o "$tmpwav" 2>&1 | tail -n 1
      fi
      printf '  t=%-2s r=%s %-10s ' "$t" "$r" bie
      "$bie" speak "$kitten_dir" "The birch canoe slid on the smooth planks." --fast-voice --threads "$t" -o "$tmpwav" 2>&1 | tail -n 1
    done
  done
fi
