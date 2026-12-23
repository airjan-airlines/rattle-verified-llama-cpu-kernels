#!/bin/bash
# fuzz/run.sh [SEED] [CASES] [MAIN.RT]: the kernels' own text, compiled without proofs, against upstream's loops (bits)
# and against mpmath (the specs' bounds).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); out=$root/build/rope/fuzz${TAG:-}
mkdir -p "$out/crates/rope_fuzz/src"
perl -0pe 's/#\[total\]\nfn main\(\).*//s' "${3:-$here/../src/main.rt}" > "$out/crates/rope_fuzz/src/main.rt"
cp -R "$here/../specs" "$out/crates/rope_fuzz/"
cat "$here/harness.rt" >> "$out/crates/rope_fuzz/src/main.rt"
clang -O2 -ffp-contract=off -shared -o "$root/build/rope/upstream.dylib" "$here/upstream.c"
python3 -I "$here/check.py" gen "$out/in.bin" "${2:-2000}" "${1:-1}"
rm -f "$out/out.bin"
OUT=$out RR_MEM=3g "$root/toolchain/rr" "fuzz${TAG:-}" "$out/crates" --unproved --release --build-only -o /out/prog rope_fuzz
# Docker would start the program under Rosetta, which has no FMA and dies, so name QEMU.
docker run --rm --network none -v "$out:/out" rattle-qemu qemu-x86_64 /out/prog
python3 -I "$here/check.py" check "$out/in.bin" "$out/out.bin" "$root/build/rope/upstream.dylib"
