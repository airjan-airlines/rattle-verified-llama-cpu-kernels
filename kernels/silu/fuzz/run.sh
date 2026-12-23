#!/bin/bash
# fuzz/run.sh [SEED] [STEP] [MAIN.RT]: the kernels' own text, compiled without proofs. Each STEPth bit pattern of f32 is
# an argument, and others are added near the interesting points.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); out=$root/build/silu/fuzz${TAG:-}
mkdir -p "$out/crates/silu_fuzz/src"
perl -0pe 's/#\[total\]\nfn main\(\).*//s' "${3:-$here/../src/main.rt}" > "$out/crates/silu_fuzz/src/main.rt"
cp -R "$here/../specs" "$out/crates/silu_fuzz/"
cat "$here/harness.rt" >> "$out/crates/silu_fuzz/src/main.rt"
python3 -I "$here/check.py" gen "$out/in.bin" "${2:-1024}" "${1:-1}"
rm -f "$out/out.bin"
OUT=$out RR_MEM=3g "$root/toolchain/rr" "fuzz${TAG:-}" "$out/crates" --unproved --release --build-only -o /out/prog silu_fuzz
# Docker would start the program under Rosetta, which has no FMA and dies, so name QEMU.
docker run --rm --network none -v "$out:/out" rattle-qemu qemu-x86_64 /out/prog
python3 -I "$here/check.py" check "$out/in.bin" "$out/out.bin"
