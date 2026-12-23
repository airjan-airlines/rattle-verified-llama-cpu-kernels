#!/bin/bash
# fuzz/run.sh [SEED] [full|small] [MAIN.RT]: the kernel's own text, compiled without proofs, run on the cases of check.py.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); out=$root/build/softmax/fuzz${TAG:-}
mkdir -p "$out/crates/softmax_fuzz/src"
perl -0pe 's/#\[total\]\nfn main\(\).*//s; s/Rattle\.softmax\./Rattle.softmax_fuzz./g' "${3:-$here/../src/main.rt}" > "$out/crates/softmax_fuzz/src/main.rt"
cp -R "$here/../specs" "$out/crates/softmax_fuzz/"
cat "$here/harness.rt" >> "$out/crates/softmax_fuzz/src/main.rt"
python3 -I "$here/check.py" gen "$out/in.bin" "${2:-full}" "${1:-1}"
rm -f "$out/out.bin"
OUT=$out RR_MEM=3g "$root/toolchain/rr" "fuzz${TAG:-}" "$out/crates" --unproved --release --build-only -o /out/prog softmax_fuzz
# Docker would start the program under Rosetta, which has no FMA and dies, so name QEMU.
docker run --rm --network none -v "$out:/out" rattle-qemu qemu-x86_64 /out/prog
python3 -I "$here/check.py" check "$out/in.bin" "$out/out.bin"
