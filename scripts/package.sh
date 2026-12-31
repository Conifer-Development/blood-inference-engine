#!/usr/bin/env bash
# Packs binaries from build-release.sh, the launcher and the installer into one archive for every CPU.
#   scripts/package.sh BIN_DIR OUT_DIR    writes bie-VERSION-linux.tar.gz and its .sha256
# The same inputs and commit give the same bytes.
set -euo pipefail
[ $# = 2 ] || { sed -n '2,4p' "$0" >&2; exit 2; }
bin=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
cd "$(dirname "$0")/.."

version=$(sed -n 's/^ *version: "\(.*\)"$/\1/p' package.blood)
name=bie-$version-linux
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir "$work/$name"
for variant in x64-avx2 x64-avx512vnni arm64; do
  install -m 755 "$bin/bie-$variant" "$work/$name/"
done
install -m 755 scripts/release/bie scripts/release/install.sh "$work/$name/"
install -m 644 LICENSE "$work/$name/"
cp -R deploy "$work/$name/"
cp -R "$bin/licenses" "$work/$name/"
(cd "$work/$name" && find . -type f -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum) > "$work/sums"
mv "$work/sums" "$work/$name/SHA256SUMS"

tar -C "$work" --sort=name --mtime="@$(git log -1 --format=%ct)" --owner=0 --group=0 --numeric-owner \
  --mode=u+rwX,go+rX,go-w -cf - "$name" | gzip -9n > "$out/$name.tar.gz"
(cd "$out" && sha256sum "$name.tar.gz" | tee "$name.tar.gz.sha256")
