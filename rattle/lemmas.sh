#!/bin/bash
# lemmas.sh RATTLE: checks the lemma files here with AnTT alone, which needs no Rattle compiler.
#
# RATTLE is the `rattle/` folder of a checkout of https://github.com/anthropics/rattle. The `antt` that its bootstrap
# builds first has to be on the PATH, or named by ANTT.
#
# These lemmas mention no function of `src/`, so this says nothing of the contracts there. Rattle's build would
# mount the modules under dotted names, which a project of AnTT's own can't have, so this checks renamed copies. It
# also has to write out the one type that the compiler would generate, `Tensor`.

set -euo pipefail

[ $# = 1 ] || { echo "usage: lemmas.sh RATTLE" >&2; exit 2; }
rattle=$(realpath "$1") here=$(dirname "$(realpath "$0")") antt=${ANTT:-antt}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export ANTT_CACHE_DIR=$work/cache

# project FOLDER NAME [MOUNT=FOLDER..]
project() {
  mkdir -p "$work/$1/src"
  { echo "{\"name\": \"$2\", \"native-extensions\": [\"nat\", \"char\", \"string\"], \"mounts\": {"
    for it in "${@:3}"; do echo "\"${it%%=*}\": \"$work/${it#*=}\","; done
    for it in assertions checker contracts coroutines denotation descriptions floats foreign futures generated glue \
      guarantees ieee integers language machine memory ownership reordering routines sep specs statements swapping \
      trees triples types typing; do
      folder=$rattle/logic/$it
      [ -d "$folder" ] || folder=$rattle/logic/semantics/$it
      echo "\"Rattle${it^}\": \"$folder\","
    done
    echo "\"RattleTypeCheck\": \"$rattle/logic/guarantees/typecheck\", \"RattleLinux\": \"$rattle/logic/linux/calls\","
    echo "\"RattleLinuxHost\": \"$rattle/logic/linux/host\", \"RattleLinuxInputs\": \"$rattle/logic/linux/inputs\","
    echo "\"std\": \"$rattle/../antt/lib\", \"native\": \"$rattle/../antt/lib/native\"}}"
  } > "$work/$1/antt-project.json"
}

project core CoreSpecs
cp -rL "$rattle/library/core/specs/." "$work/core/src"
find "$work/core/src" -name '*.antt' -exec sed -i 's/Rattle\.core\.specs/CoreSpecs/g' {} +

project dot_specs DotSpecs Rattle.core.specs=core
cp "$here/dot/specs/Lib.antt" "$work/dot_specs/src"
project dot DotProofs Rattle.core.specs=core Rattle.dot.specs=dot_specs

project types RangesTypes
printf '%s\n' 'from Prim.Native.Nat use ℕ' 'pub record Tensor : Type 0 where' '  pub start : ℕ' '  pub bytes : ℕ' \
  > "$work/types/src/Lib.antt"
project ranges_specs RangesSpecs Rattle.ranges.types=types
cp "$here/ranges/specs/Lib.antt" "$work/ranges_specs/src"
project ranges RangesProofs Rattle.ranges.types=types Rattle.ranges.specs=ranges_specs

# check CRATE NAME FILE..: antt exits with an error if it rejects anything, or finds a hole.
check() {
  local file
  for file in "${@:3}"; do
    echo "pub mod $file" >> "$work/$1/src/Lib.antt"
    sed "s/Rattle\.$1\.crate\.proofs\./$2./" "$here/$1/proofs/$file.antt" > "$work/$1/src/$file.antt"
  done
  for file in "${@:3}"; do (cd "$work/$1" && "$antt" check "src/$file.antt"); done
}
check dot DotProofs Sums Bytes Vectors Blocks Loops
check ranges RangesProofs Sizes
