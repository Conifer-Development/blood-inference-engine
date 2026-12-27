#!/usr/bin/env bash
# Installs Clang, Blood 0.0.23 and the test models on Ubuntu (1.2 GB). Safe to run again.
#   scripts/setup.sh [--small | --voice]    with --small, only the 139 MB model; with --voice, only the voice models (2.3 GB)
set -euo pipefail

BLOOD_VERSION=0.0.23
MODELS="${BIE_MODELS:-$HOME/models}"
mkdir -p "$MODELS"

clang_job() {
  command -v clang >/dev/null && command -v ld.lld >/dev/null && return
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq clang lld >/dev/null
}

blood_job() {
  [ -x "$HOME/.blood/toolchains/v$BLOOD_VERSION/blood" ] && return
  local script
  script="$(mktemp)"
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/anomalyco/blood/v$BLOOD_VERSION/tools/install/install.sh" -o "$script"
  sh "$script" --version "$BLOOD_VERSION" >/dev/null
  rm -f "$script"
}

fetch() { # url, renamed into place only when complete
  local out="$MODELS/${1##*/}"
  [ -s "$out" ] && return
  curl -fsSL --retry 3 -o "$out.part" "https://huggingface.co/$1"
  mv "$out.part" "$out"
}

pids=()
clang_job & pids+=($!)
blood_job & pids+=($!)
if [ "${1:-}" = --voice ]; then
  for f in Qwen3-ASR-0.6B-Q8_0.gguf mmproj-Qwen3-ASR-0.6B-Q8_0.gguf; do
    fetch "ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/main/$f" & pids+=($!)
  done
  for f in qwen-talker-0.6b-customvoice-Q8_0.gguf qwen-tokenizer-12hz-Q8_0.gguf; do
    fetch "Serveurperso/Qwen3-TTS-GGUF/resolve/main/$f" & pids+=($!)
  done
elif [ "${1:-}" != --small ]; then
  fetch Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q8_0.gguf & pids+=($!)
  fetch Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_0.gguf & pids+=($!)
fi
if [ "${1:-}" != --voice ]; then
  fetch bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf & pids+=($!)
fi
for pid in "${pids[@]}"; do wait "$pid"; done

line='export PATH="$HOME/.blood/bin:$PATH"'
grep -qxF "$line" "$HOME/.profile" 2>/dev/null || echo "$line" >> "$HOME/.profile"
export PATH="$HOME/.blood/bin:$PATH"
(cd "$(dirname "$0")/.." && blood pkg fetch)
clang --version | head -1
blood --version
ls -lh "$MODELS"
