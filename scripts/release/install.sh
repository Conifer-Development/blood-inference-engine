#!/bin/sh
# Checks the files next to this script and copies them to PREFIX/lib/bie, with a link at PREFIX/bin/bie.
# Needs no root and no network.
#   ./install.sh [PREFIX]    (~/.local)
set -eu

die() { echo "install: $*" >&2; exit 1; }

from=$(dirname "$(readlink -f "$0")")
prefix=${1:-$HOME/.local}
cd "$from"
sha256sum -c SHA256SUMS >/dev/null || die "a file is damaged. Nothing was installed"
# Without a command, bie prints its usage and exits with 2. The launcher exits with 1 if no build suits
# this CPU.
status=0
said=$(./bie 2>&1) || status=$?
case $status in 0 | 2) ;; *) die "bie doesn't run on this machine (status $status): $said" ;; esac

mkdir -p "$prefix/bin" "$prefix/lib"
prefix=$(cd "$prefix" && pwd)
lib=$prefix/lib/bie
[ ! -e "$lib" ] || [ -f "$lib/SHA256SUMS" ] || die "$lib exists and isn't a bie install"
[ ! -e "$prefix/bin/bie" ] || [ -L "$prefix/bin/bie" ] || die "$prefix/bin/bie exists and isn't a link"

# Copy first and swap at the end, so an interrupted install leaves the old one working. A running server
# keeps its open file.
new=$(mktemp -d "$prefix/lib/bie.XXXXXX")
trap 'rm -rf "$new"' EXIT
chmod 755 "$new"
cp -Rp bie bie-* install.sh LICENSE licenses deploy SHA256SUMS "$new"
rm -rf "$lib"
mv "$new" "$lib"
trap - EXIT
ln -sfn ../lib/bie/bie "$prefix/bin/bie"

echo "Installed $prefix/bin/bie"
case ":$PATH:" in *":$prefix/bin:"*) ;; *) echo "Add it to your PATH: export PATH=\"$prefix/bin:\$PATH\"" ;; esac
