#!/bin/bash
# check.sh RATTLE: proves every crate here, and prints the oracle's output into vectors.txt.
#
# RATTLE is the `rattle/` folder of a checkout of https://github.com/anthropics/rattle, with a compiler that its
# bootstrap.sh built in `build/rattle`. Bazel exits with 0 only if every proof checks.

set -euo pipefail

[ $# = 1 ] || { echo "usage: check.sh RATTLE" >&2; exit 2; }
rattle=$(realpath "$1")
cd "$(dirname "$0")"
[ -x "$rattle/build/rattle" ] || { echo "error: $rattle has no build/rattle. Run its bootstrap.sh first." >&2; exit 1; }

bazel build "--override_module=rattle=$rattle" //dot //ranges //oracle
bazel-bin/oracle/oracle > vectors.txt
wc -l vectors.txt
