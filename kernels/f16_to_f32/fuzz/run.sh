#!/bin/bash
# run.sh [CRATE]: exhaustive test of CRATE/src/main.rt (default: this kernel's own) against the oracle.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd); k=$root/kernels/f16_to_f32; crate=${1:-$k}
out=$root/build/f16_to_f32/fuzz${2:+-$2}; rm -rf "$out"; mkdir -p "$out/f16_to_f32/src"
cp -R "$crate/specs" "$out/f16_to_f32/specs"
{ echo '#![targets("x86_64-linux")]'; echo 'use std::io::{self, Write};'
  perl -0pe 's/^#!\[.*\n//; s/#\[total\]\nfn main.*//s' "$crate/src/main.rt"; cat "$k/fuzz/driver.rt"; } > "$out/f16_to_f32/src/main.rt"
clang -O2 -ffp-contract=off -I "$root/third_party/llama.cpp/ggml/include" -o "$out/compare" "$k/fuzz/compare.c" -lm
# The program crashes under Docker Desktop's own emulator, so build it and then run it under QEMU by name.
OUT=$out "$root/toolchain/rr" fuzz "$out" --unproved --build-only -o /out/answers.bin f16_to_f32 > "$out/log" 2>&1 || { tail -20 "$out/log"; exit 1; }
docker run --rm -i --network none -v "$out:/out:ro" rattle-qemu qemu-x86_64 /out/answers.bin > "$out/answers"
"$out/compare" < "$out/answers"
