#!/bin/bash
# fuzz/run.sh [SEED] [ROWS] [MAIN.RT]: the kernels' own text, compiled without proofs, on ROWS random rows of each kind and
# some long ones; every output is tested on the specs' bounds and against upstream's own scalar loops in C.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); out=$root/build/rms_norm/fuzz${TAG:-}
mkdir -p "$out/crates/rms_norm_fuzz/src"
perl -0pe 's/#\[total\]\nfn main\(\).*//s' "${3:-$here/../src/main.rt}" > "$out/crates/rms_norm_fuzz/src/main.rt"
cp -R "$here/../specs" "$out/crates/rms_norm_fuzz/"
cat "$here/harness.rt" >> "$out/crates/rms_norm_fuzz/src/main.rt"
python3 -I "$here/check.py" gen "$out/in.bin" "${2:-150}" "${1:-1}"
rm -f "$out/out.bin"
OUT=$out RR_MEM=3g "$root/toolchain/rr" "fuzz${TAG:-}" "$out/crates" --unproved --release --build-only -o /out/prog rms_norm_fuzz
# Docker would start the program under Rosetta, which has no FMA and dies, so name QEMU.
docker run --rm --network none -v "$out:/out" rattle-qemu qemu-x86_64 /out/prog
cc -O1 -ffp-contract=off -o "$out/upstream" "$here/upstream.c" -lm; "$out/upstream" "$out/in.bin" "$out/upstream.bin"
python3 -I "$here/check.py" check "$out/in.bin" "$out/out.bin" "$out/upstream.bin"
