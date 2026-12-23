#!/bin/bash
# fuzz/run.sh [SEED] [CASES] [MAIN.RT]: compares the kernels' own text, compiled, with upstream's C loops.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$here/../../..; out=$root/build/elementwise/fuzz${TAG:-}
mkdir -p "$out/crates/elementwise_fuzz/src"
perl -0pe 's/#\[total\]\nfn main\(\).*//s' "${3:-$here/../src/main.rt}" > "$out/crates/elementwise_fuzz/src/main.rt"
cp -R "$here/../specs" "$out/crates/elementwise_fuzz/"
cat "$here/harness.rt" >> "$out/crates/elementwise_fuzz/src/main.rt"
clang -O2 -ffp-contract=off -o "$out/fuzz" "$here/fuzz.c"
"$out/fuzz" gen "${1:-1}" "${2:-30000}" > "$out/in.bin"
out=$(cd "$out" && pwd); rm -f "$out/out.bin"
OUT=$out "$root/toolchain/rr" "fuzz${TAG:-}" "$out/crates" --unproved --build-only -o /out/prog elementwise_fuzz
# Started directly, a program goes to Rosetta, which dies with an illegal instruction at its first IO. So name QEMU.
docker run --rm --network none -v "$out:/out" rattle-qemu qemu-x86_64 /out/prog
"$out/fuzz" check "$out/in.bin" "$out/out.bin"
