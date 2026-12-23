#!/bin/bash
# copy-parts.sh [--check]: copies the specs and proofs of the finished kernels into this crate, with only their module
# names (and the names of the two functions that would clash) changed. With --check it only compares. No copy is edited by hand.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); k=$here/..; t=$(mktemp -d); mkdir -p "$t"/specs "$t"/proofs/{Q8,D4,D6}
note() { echo "-- Copied by copy-parts.sh from kernels/$1. Don't edit it here."; }
# names MODULE KERNEL SPEC: the renaming for one kernel, whose proofs become the folder MODULE and whose spec the module SPEC
names() { echo "s/Rattle\.$2\.crate\.proofs\./Rattle.mul_row.crate.proofs.$1./g; s/Rattle\.$2\.specs\.Half/Rattle.mul_row.specs.Half/g; s/Rattle\.$2\.specs\([ .]\)/Rattle.mul_row.specs.$3\1/g; s/Rattle\.$2\./Rattle.mul_row./g"; }
spec() { { note "$1/specs/Lib.antt"; sed -e '/^pub mod Half$/d; /^pub use .*Half as half$/d' -e "$(names X "$1" "$2")" "$k/$1/specs/Lib.antt"; } > "$t/specs/$2.antt"; }
proof() { { note "$1/proofs/$4.antt"; sed -e "$(names "$2" "$1" "$3")" ${5:+-e "$5"} "$k/$1/proofs/$4.antt"; } > "$t/proofs/$2/$4.antt"; }
# goals KERNEL MODULE SPEC SED: the answers to a kernel's goals, without those of its main
goals() { { note "$1/proofs/Lib.antt"; echo "from RattleGenerated.Prelude use ThisTarget"; echo "mod Goals ⦃this_target : ThisTarget⦄ where"
  sed -e '1,2d; /^pub mod /d; /as default_tactic$/d; /proofs\.Evidence use/d; /^pub main-/,$d; s/, *main-[^ ,]*//g; s/^ *main-[^ ]*-goal$//' -e "$(names "$2" "$1" "$3")" -e "$4" "$k/$1/proofs/Lib.antt" | perl -0pe 's/-goal,\s*\n+from/-goal\nfrom/'; } > "$t/proofs/$2/Goals.antt"; }
{ note f16_to_f32/specs/Lib.antt; cat "$k/f16_to_f32/specs/Lib.antt"; } > "$t/specs/Half.antt"
{ note f16_to_f32/proofs/Half.antt; sed "s/Rattle\.f16_to_f32\.specs/Rattle.mul_row.specs.Half/" "$k/f16_to_f32/proofs/Half.antt"; } > "$t/proofs/Half.antt"
{ note f16_to_f32/proofs/Lib.antt; echo "from RattleGenerated.Prelude use ThisTarget"; echo "mod HalfGoal ⦃this_target : ThisTarget⦄ where"
  sed -e '1,/^pub mod Half$/d' -e '/as default_tactic/d' -e "s/Rattle\.f16_to_f32\./Rattle.mul_row./" "$k/f16_to_f32/proofs/Lib.antt"; } > "$t/proofs/HalfGoal.antt"
spec quantize_q8_k Quantize; spec vec_dot_q4_k Dot4; spec vec_dot_q6_k Dot6; spec dequantize_q4_k Format4; spec dequantize_q6_k Format6
# A lemma named like a function counts as the answer to its goals, so `nearest` gets another name.
for f in Sums Math Floats Loops Block Peak Whole; do proof quantize_q8_k Q8 Quantize $f 's/^pub nearest :/pub nearest_int :/; s/^nearest (/nearest_int (/; s/IsScale, nearest,/IsScale, nearest_int,/; s/= nearest (/= nearest_int (/'; done
# left, right and their two equations are made public, as proofs/Glue4.antt needs them.
for f in Ints Real Rows; do proof vec_dot_q4_k D4 Dot4 $f; done
proof vec_dot_q4_k D4 Dot4 Dots 's/^  abbrev \([a-z8]*\) /  abbrev pub \1 /; s/^  \([a-z]*_is\) :/  pub \1 :/'
for f in Ints Real Dots Rows; do proof vec_dot_q6_k D6 Dot6 $f; done
goals quantize_q8_k Q8 Quantize 's/unfolding RattleFloats/unfolding RattleFloats/; s/Loops\.some_inj/Rattle.mul_row.crate.proofs.Q8.Loops.some_inj/'
rename() { for f in $2; do printf 's/%s-\\([a-z0-9]\\)/%s_%s-\\1/g; s/known\\.%s\\([-.]\\)/known.%s_%s\\1/g; ' "$f" "$f" "$1" "$f" "$f" "$1"; done; }
goals vec_dot_q4_k D4 Dot4 "$(rename q4 'vec_dot product quants_sum mins_sum')"
goals vec_dot_q6_k D6 Dot6 "$(rename q6 'vec_dot product quants_sum unpack')"
python3 -I "$here/copy-code.py" "$k" "$here/src/main.rt" "${1:-}"
(cd "$t" && find . -name '*.antt') | sed 's|^\./||' | sort | while read -r f; do
  if [ "${1:-}" = --check ]; then cmp "$t/$f" "$here/$f" || echo "differs: $f"; else mkdir -p "$(dirname "$here/$f")"; cp "$t/$f" "$here/$f"; fi
done; rm -r "$t"; [ "${1:-}" != --check ] || echo "checked"
