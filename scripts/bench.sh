#!/usr/bin/env bash
# Builds bie and a llama.cpp release for this CPU and compares them on one model.
#   scripts/bench.sh MODEL.gguf [options of bench/bench.py]
# LLAMA_TAG picks the release, BENCH_WORK the directory for builds, outside the repo.
# BLOOD_CPU= (empty) measures the portable build of bie. See bench/README.md.
set -euo pipefail
repo=$(realpath "$(dirname "$0")/..")
model=$(realpath "$1")
shift
tag=${LLAMA_TAG:-v1.2.0}
work=${BENCH_WORK:-$HOME/.cache/bie-bench}
cpu=${BLOOD_CPU-native}
llama=$work/llama.cpp-$tag
cmake_flags=(-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF)
# One shared cache and bie's batch size: faster than llama.cpp's defaults with many clients (bench/README.md).
llama_args="--kv-unified -b 512"
mkdir -p "$work"

if [ ! -x "$llama/build/bin/llama-bench" ]; then
  [ -d "$llama" ] || git clone -q --depth 1 -b "$tag" https://github.com/ggml-org/llama.cpp "$llama"
  cmake -S "$llama" -B "$llama/build" "${cmake_flags[@]}" >"$work/llama.log" 2>&1
  cmake --build "$llama/build" -j"$(nproc)" --target llama-server llama-bench >>"$work/llama.log" 2>&1
fi

bie=$work/bie-${cpu:-portable}
if [ -n "$cpu" ]; then export BLOOD_CPU=$cpu; else unset BLOOD_CPU; fi
(cd "$repo" && blood build --release --lto full -o "$bie")
commit=$(git -C "$repo" rev-parse --short HEAD)
git -C "$repo" diff --quiet HEAD -- src package.blood package.lock || commit="$commit with local changes"

exec python3 "$repo/bench/bench.py" "$model" \
  --engine "bie=bie:$bie" \
  --engine "llama.cpp=llama:$llama/build/bin $llama_args" \
  --note "bie source=commit $commit, $(blood --version)" \
  --note "bie build=\`${cpu:+BLOOD_CPU=$cpu }blood build --release --lto full\`, $(clang --version | head -1)" \
  --note "llama.cpp build=$tag, \`cmake ${cmake_flags[*]}\`, $(cc --version | head -1)" \
  "$@"
