#!/bin/bash
# copy-into.sh NAME DIR: puts the half's spec and lemmas into the crate DIR (= .../NAME), as specs/Half.antt,
# proofs/Half.antt and proofs/HalfGoal.antt. The Rust-like function and three lines are pasted by hand: see README.md.
set -euo pipefail
name=$1; dir=$2; k=$(cd "$(dirname "$0")" && pwd); mkdir -p "$dir/specs" "$dir/proofs"
cp "$k/specs/Lib.antt" "$dir/specs/Half.antt"
sed "s/Rattle\.f16_to_f32\.specs/Rattle.$name.specs.Half/; s/Rattle\.f16_to_f32\./Rattle.$name./" "$k/proofs/Half.antt" > "$dir/proofs/Half.antt"
{ echo "from RattleGenerated.Prelude use ThisTarget"; echo "mod HalfGoal ⦃this_target : ThisTarget⦄ where"; echo
  sed -e '1,/^pub mod Half$/d' -e '/as default_tactic/d' -e "s/Rattle\.f16_to_f32\./Rattle.$name./" "$k/proofs/Lib.antt"; } > "$dir/proofs/HalfGoal.antt"
