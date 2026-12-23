#!/bin/bash
# Fast native check (3 s) of one pure module of proofs/: check.sh Errors. No verdict. Copies the texts under other
# library names into build/rms_norm/native, since antt outside Rattle takes no dots in a library's name.
R=$(cd "$(dirname "$0")/../.." && pwd); K=$R/kernels/rms_norm; N=$R/build/rms_norm/native; P=$N/proofs/src
mkdir -p "$N/specs/src" "$P"; : > "$P/Lib.antt"
fix() { sed 's/Rattle\.core\.specs/RattleCore/g; s/Rattle\.rms_norm\.specs/RmsNormSpecs/g; s/Rattle\.rms_norm\.crate\.proofs/RmsNormProofs/g' "$1"; }
for f in "$K"/specs/*.antt; do fix "$f" > "$N/specs/src/$(basename "$f")"; done
for f in "$K"/proofs/*.antt; do b=$(basename "$f" .antt); case $b in Lib|Invariants) ;; *) fix "$f" > "$P/$b.antt"; echo "pub mod $b" >> "$P/Lib.antt";; esac; done
"$R/build/antt-native/release/antt" check --allow-holes -j 4 "$P/$1.antt" 2>&1 | sed "s|$P/||" |
  awk '/^antt: cache|: warning:/{skip=1;next} /: note: /{skip=1;next} /^[A-Za-z0-9]+\.antt/{skip=0} !skip' | cut -c1-900 | head -c "${2:-6000}"
