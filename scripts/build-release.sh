#!/usr/bin/env bash
# Builds one static Linux binary for each variant named, as OUT_DIR/bie-VARIANT.
#   scripts/build-release.sh OUT_DIR x64-avx2 x64-avx512vnni
#   scripts/build-release.sh OUT_DIR arm64
# Needs musl-dev for the target. To cross-build, unpack the target's musl and musl-dev packages and point
# BLOOD_MUSL_SYSROOT at them. The linker also needs the target's libgcc: on Ubuntu 24.04, libgcc-13-dev-arm64-cross.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 2 ] || { sed -n '2,6p' "$0" >&2; exit 2; }
mkdir -p "$1"
out=$(cd "$1" && pwd)
shift

die() { echo "build-release: $*" >&2; exit 1; }

for variant in "$@"; do
  case $variant in
    x64-avx2) cpu=x86-64-v3 target=x86_64-unknown-linux-musl ;;
    # Not cascadelake, the oldest CPU with VNNI: Blood 0.0.23 emits no VNNI for that name. Not native: with
    # a musl target Blood ignores it and builds for AVX2.
    x64-avx512vnni) cpu=icelake-server target=x86_64-unknown-linux-musl ;;
    arm64) cpu=-march=armv8.2-a+dotprod+lse target=aarch64-unknown-linux-musl ;;
    *) die "no variant $variant" ;;
  esac
  bin=$out/bie-$variant
  echo "$variant: BLOOD_CPU=$cpu, $target"
  BLOOD_CPU=$cpu blood build --release --lto full --target "$target" -o "$bin"
  chmod 755 "$bin"

  # A wrong CPU name or libc still gives a program that works here, so look at the file itself.
  headers=$(readelf -lW "$bin")
  case $headers in *INTERP*) die "$variant is not static" ;; esac
  if [ "$variant" != arm64 ]; then
    asm=$(objdump -d --no-show-raw-insn "$bin")
    vnni=$(grep -c vpdpbusd <<<"$asm" || true)
    avx512=$(grep -cE '%zmm|%k[0-7]|%[xy]mm(1[6-9]|[23][0-9])' <<<"$asm" || true)
    echo "$variant: $vnni vpdpbusd, $avx512 AVX-512 instructions"
    case $variant in
      x64-avx2) [ "$avx512" = 0 ] || die "$variant has AVX-512 code" ;;
      *) [ "$vnni" -gt 0 ] || die "$variant has no VNNI code" ;;
    esac
  fi
done

# The binaries contain musl and Blood's runtime, whose licenses ask for their notices to come along.
toolchain=$(dirname "$(readlink -f "$(command -v blood)")")
mkdir -p "$out/licenses/blood"
cp "$toolchain"/{LICENSE,THIRD-PARTY-NOTICES.md,UNICODE-LICENSE.txt} "$out/licenses/blood/"
cp "${BLOOD_MUSL_SYSROOT:-}/usr/share/doc/musl-dev/copyright" "$out/licenses/musl"
ls -l "$out"
