#!/bin/bash
# Fast native check (seconds) of one pure module of proofs/: check.sh Reals. No verdict. After kernels/silu/check.sh:
# copies the texts under names without dots into build/softmax/native.
R=$(cd "$(dirname "$0")/../.." && pwd); K=$R/kernels/softmax; N=$R/build/softmax/native; P=$N/proofs/src
mkdir -p "$N/specs/src" "$P"; : > "$P/Lib.antt"
fix() { sed 's/Rattle\.core\.specs/RattleCore/g; s/Rattle\.softmax\.specs/SoftmaxSpecs/g; s/Rattle\.softmax\.crate\.proofs/SoftmaxProofs/g' "$1"; }
for f in "$K"/specs/*.antt; do fix "$f" > "$N/specs/src/$(basename "$f")"; done
for f in "$K"/proofs/*.antt; do b=$(basename "$f" .antt); case $b in Lib|Invariants) ;; *) fix "$f" > "$P/$b.antt"; echo "pub mod $b" >> "$P/Lib.antt";; esac; done
"$R/build/antt-native/release/antt" check --allow-holes -j 4 "$P/$1.antt" 2>&1 | sed "s|$P/||" |
  awk '/^antt: cache|: warning:/{skip=1;next} /: note: /{skip=1;next} /^[A-Za-z]+\.antt/{skip=0} !skip' | cut -c1-900 | head -c "${2:-6000}"
