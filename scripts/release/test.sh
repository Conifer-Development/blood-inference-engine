#!/usr/bin/env bash
# Tests the launcher and the installer with made-up CPUs and stand-in binaries, then an archive if given one.
#   scripts/release/test.sh [bie-VERSION-linux.tar.gz]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
archive=${1:+$(realpath "$1")}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail() { echo "FAIL: $*" >&2; exit 1; }

# A release directory whose binaries print their own name, and a launcher that reads a CPU from a file.
rel=$tmp/rel fake=$tmp/fake
mkdir -p "$rel/licenses" "$rel/deploy" "$fake"
sed "s|/proc/cpuinfo|$tmp/cpuinfo|g" "$here/bie" > "$rel/bie"
cp "$here/install.sh" "$rel/"
echo license | tee "$rel/LICENSE" > "$rel/licenses/x"
echo unit > "$rel/deploy/bie.service"
for v in x64-avx2 x64-avx512vnni arm64; do
  # shellcheck disable=SC2016
  printf '#!/bin/sh\necho %s "$@"\n' "$v" > "$rel/bie-$v"
done
# shellcheck disable=SC2016
printf '#!/bin/sh\n[ "$1" = -m ] && cat "%s" || echo Linux\n' "$tmp/machine" > "$fake/uname"
chmod +x "$rel"/bie* "$rel/install.sh" "$fake/uname"
sums() {
  rm -f "$rel/SHA256SUMS"
  (cd "$rel" && find . -type f -exec sha256sum {} +) > "$tmp/sums"
  mv "$tmp/sums" "$rel/SHA256SUMS"
}
sums
export PATH=$fake:$PATH

cpu() { echo "$1" > "$tmp/machine"; printf 'processor\t: 0\n%s\t: %s\nbugs\t: none\n' "$2" "$3" > "$tmp/cpuinfo"; }
cpu2() { echo "$1" > "$tmp/machine"; printf 'processor\t: 0\n%s\t: %s\n\nprocessor\t: 1\n%s\t: %s\n' "$2" "$3" "$2" "$4" > "$tmp/cpuinfo"; }
picks() { # name, expected first word of the output or of the error
  local got
  got=$("$rel/bie" a 'b  c' 2>&1) || got="refused: $got"
  case $got in "$2"*) echo "ok: $1" ;; *) fail "$1: wanted $2, got $got" ;; esac
}
v3="fpu cmov cx8 fxsr mmx sse sse2 pni ssse3 sse4_1 sse4_2 popcnt cx16 lahf_lm xsave avx avx2 bmi1 bmi2 f16c fma abm movbe"
aes="aes pclmulqdq adx rdpid sha_ni gfni vaes vpclmulqdq"
v4="$v3 $aes avx512f avx512bw avx512cd avx512dq avx512vl"
ice="$v4 avx512_vnni avx512ifma avx512vbmi avx512_vbmi2 avx512_bitalg avx512_vpopcntdq"
cpu x86_64 flags "$ice";                    picks "Ice Lake" "x64-avx512vnni a b  c"
cpu x86_64 flags "$v4 avx512_vnni";         picks "Cascade Lake has VNNI but not VBMI" "x64-avx2 a"
cpu x86_64 flags "$v3 $aes avx_vnni";       picks "Alder Lake without optional avxvnni binary" x64-avx2
cpu x86_64 flags "${ice/ avx2 / }";         picks "AVX2 hidden" "refused: bie: this CPU has no AVX2"
cpu x86_64 flags "${v3/ xsave / }";         picks "OS XSAVE disabled by hypervisor" "refused: bie: this CPU or OS lacks required x86-64-v3"
cpu x86_64 flags "${v3/ popcnt / }";        picks "Missing v2 popcnt" "refused: bie: this CPU or OS lacks required x86-64-v3"
cpu x86_64 flags "${v3/ sse4_2 / }";        picks "Missing v2 sse4_2" "refused: bie: this CPU or OS lacks required x86-64-v3"
cpu x86_64 flags "fpu sse4_2 avx";          picks "Sandy Bridge" "refused: bie: this CPU has no AVX2"
cpu2 x86_64 flags "$ice" "$v3";             picks "Hybrid CPU0 AVX512 + CPU1 AVX2 falls back to AVX2" "x64-avx2 a"
cpu2 x86_64 flags "$v3" "fpu sse2 avx";     picks "Hybrid CPU0 AVX2 + CPU1 no AVX2 refused" "refused: bie: this CPU has no AVX2"
printf '#!/bin/sh\necho x64-avxvnni "$@"\n' > "$rel/bie-x64-avxvnni"
chmod +x "$rel/bie-x64-avxvnni"
cpu x86_64 flags "$v3 $aes avx_vnni";       picks "Alder Lake with optional avxvnni binary" "x64-avxvnni a"
cpu x86_64 flags "$v3";                     picks "Haswell with optional avxvnni binary still picks avx2" "x64-avx2 a"
cpu x86_64 flags "$ice";                    picks "Ice Lake with optional avxvnni binary still picks avx512vnni" "x64-avx512vnni a"
rm -f "$rel/bie-x64-avxvnni"
cpu aarch64 Features "fp asimd crc32 atomics asimdrdm asimddp"; picks "Neoverse N1" "arm64 a"
cpu aarch64 Features "fp asimd atomics asimddp";                picks "Arm64 missing crc32/asimdrdm" "refused: bie: this CPU is older"
cpu aarch64 Features "fp asimd aes crc32";                      picks "Raspberry Pi 4" "refused: bie: this CPU is older"
cpu2 aarch64 Features "fp asimd crc32 atomics asimdrdm asimddp" "fp asimd crc32"; picks "Heterogeneous arm64 refused" "refused: bie: this CPU is older"
cpu riscv64 flags "";                       picks "RISC-V" "refused: bie: no build for riscv64"
export BIE_BUILD=x64-avx2;                  picks "BIE_BUILD" "x64-avx2 a"
export BIE_BUILD=nope;                      picks "unknown BIE_BUILD" "refused: bie: there is no"
unset BIE_BUILD

p="$tmp/pre fix"
cpu x86_64 flags "$v3"
"$rel/install.sh" "$p" > /dev/null
[ "$("$p/bin/bie" hi)" = "x64-avx2 hi" ] || fail "installed bie"
(cd / && [ "$(PATH="$p/bin:$PATH" bie hi)" = "x64-avx2 hi" ]) || fail "bie from PATH"
"$rel/install.sh" "$p" > /dev/null || fail "installing twice"
[ -f "$p/lib/bie/deploy/bie.service" ] || fail "the files for systemd are missing"
[ "$(ls "$p/lib")" = bie ] || fail "left something in lib: $(ls "$p/lib")"
echo "ok: install, and install again"

echo >> "$rel/bie-arm64"
if "$rel/install.sh" "$tmp/p2" 2> "$tmp/err"; then fail "installed a damaged file"; fi
grep -q damaged "$tmp/err" || fail "damaged file: $(cat "$tmp/err")"
sums
cpu x86_64 flags "fpu"
if "$rel/install.sh" "$tmp/p2" 2> "$tmp/err"; then fail "installed on a CPU it can't run on"; fi
grep -q "no AVX2" "$tmp/err" || fail "wrong CPU: $(cat "$tmp/err")"
[ ! -e "$tmp/p2" ] || fail "a refused install left files"
cpu x86_64 flags "$v3"
mkdir -p "$tmp/p3/lib/bie"; echo mine > "$tmp/p3/lib/bie/file"
if "$rel/install.sh" "$tmp/p3" 2> /dev/null; then fail "replaced a directory that isn't ours"; fi
[ "$(cat "$tmp/p3/lib/bie/file")" = mine ] || fail "changed a directory that isn't ours"
mkdir -p "$tmp/p4/bin"; echo mine > "$tmp/p4/bin/bie"
if "$rel/install.sh" "$tmp/p4" 2> /dev/null; then fail "replaced a program that isn't ours"; fi
[ "$(cat "$tmp/p4/bin/bie")" = mine ] || fail "changed a program that isn't ours"
echo "ok: refuses damaged files, unsuitable CPUs and other people's files"

[ -n "$archive" ] || exit 0
PATH=${PATH#"$fake:"}
mkdir "$tmp/x"
tar -xzf "$archive" -C "$tmp/x"
"$tmp/x/$(ls "$tmp/x")/install.sh" "$tmp/real" > /dev/null
said=$("$tmp/real/bin/bie" version 2>&1) || true
version=${archive##*/bie-}
[ "$said" = "bie ${version%-linux.tar.gz}" ] || fail "the real binary said: $said"
echo "ok: ${archive##*/} installs and runs here"
