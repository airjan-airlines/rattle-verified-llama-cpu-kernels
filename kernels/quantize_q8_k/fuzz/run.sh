#!/bin/bash
# fuzz/run.sh [SEED] [ROWS] [MAIN.RT]: the kernel's own text, compiled without proofs, against llama.cpp's scalar code.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); out=$root/build/quantize_q8_k/fuzz${TAG:-}
crate=$out/crates/quantize_q8_k_fuzz; mkdir -p "$crate/src"
perl -0pe 's/#\[total\]\nfn main\(\).*//s' "${3:-$here/../src/main.rt}" > "$crate/src/main.rt"
cat "$here/harness.rt" >> "$crate/src/main.rt"; rm -rf "$crate/specs"; cp -R "$here/../specs" "$crate/"
sed -i '' 's/Rattle\.quantize_q8_k\./Rattle.quantize_q8_k_fuzz./' "$crate/specs/Lib.antt"
clang -O2 -DNDEBUG -ffp-contract=off -I "$root/third_party/llama.cpp/ggml/include" -o "$out/fuzz" "$here/fuzz.c"
[ -n "${KEEP:-}" ] || "$out/fuzz" gen "${1:-1}" "${2:-4000}" > "$out/in.bin"
OUT=$out "$root/toolchain/rr" "fuzz${TAG:-}" "$out/crates" --unproved --build-only -o /out/prog quantize_q8_k_fuzz
docker run --rm -i --network none -v "$out:/out:ro" rattle-qemu qemu-x86_64 /out/prog < "$out/in.bin" > "$out/got.bin"
"$out/fuzz" check "$out/in.bin" "$out/got.bin"
