#!/bin/bash
# unproved.sh RATTLE: compiles the oracle with AnTT and Rattle's reference front end, and writes vectors.txt.
#
# It needs no Rattle compiler, and PROVES NOTHING: it checks no contract, borrow or overflow. RATTLE is as in
# lemmas.sh, and `antt` has to be on the PATH. The library's names take up to 17 GB of memory. WORK names a folder to
# go on from, for the same sources.

set -euo pipefail

[ $# = 1 ] || { echo "usage: unproved.sh RATTLE" >&2; exit 2; }
rattle=$(realpath "$1") here=$(dirname "$(realpath "$0")")
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT

library=$rattle/library
cat > "$out/crates" <<END
core $library/core/src/lib.rt
os $library/os/src/lib.rt core
access $library/access/src/lib.rt core os
global $library/global/src/lib.rt core
alloc $library/alloc/src/lib.rt core global
heap $library/heap/src/lib.rt core access os
std $library/std/src/lib.rt core access alloc global heap os
dot $here/dot/src/lib.rt core std
ranges $here/ranges/src/lib.rt core std
oracle $here/oracle/src/main.rt core std dot ranges
END
"$rattle/reference/stage0/stage0.sh" --unproved "$out/crates" "$out/oracle"
"$out/oracle" > "$here/vectors.txt"
wc -l "$here/vectors.txt"
