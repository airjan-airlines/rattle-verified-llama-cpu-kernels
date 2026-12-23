#!/bin/bash
# fuzz/run.sh [SEED] [CASES] [MAIN.RT]: the crate's own text, compiled without proofs, against llama.cpp's scalar code and
# exact arithmetic. Each run writes about 10 KB per case, and deletes it.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); out=$root/build/mul_row/fuzz${TAG:-}
rm -rf "$out"; mkdir -p "$out/crates/mul_fuzz/src"
perl -0pe 's/#\[total\]\nfn main\(\).*//s' "${3:-$here/../src/main.rt}" > "$out/crates/mul_fuzz/src/main.rt"
cat "$here/harness.rt" >> "$out/crates/mul_fuzz/src/main.rt"
clang -O2 -DNDEBUG -ffp-contract=off -I "$root/third_party/llama.cpp/ggml/include" -o "$out/gen" "$here/gen.c"
"$out/gen" "${1:-1}" "${2:-2000}" "$out/in.bin" "$out/want.bin"
OUT=$out "$root/toolchain/rr" "mul_fuzz${TAG:-}" "$out/crates" --unproved --build-only -o /out/prog mul_fuzz
# Docker would start the program under Rosetta, which has no AVX2 and dies, so name QEMU.
docker run --rm -i --network none -v "$out:/out:ro" rattle-qemu qemu-x86_64 /out/prog < "$out/in.bin" > "$out/got.bin" || echo "the program stopped with exit $?"
c=0; python3 -I "$here/check.py" "$out/in.bin" "$out/want.bin" "$out/got.bin" || c=$?
rm -f "$out"/{in,want,got}.bin "$out/prog" "$out/gen"
exit $c
