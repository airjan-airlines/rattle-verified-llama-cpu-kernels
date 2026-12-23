#!/bin/bash
# fuzz/run.sh [SEED] [MAIN.RT] [TAG]: the kernel's own text, compiled without proofs, against llama.cpp and exact arithmetic.
# With a TAG (a mutant), it uses a small set of cases. Inputs and answers are deleted after the comparison.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../../.." && pwd); name=$(basename "$(dirname "$here")")
out=$root/build/$name/fuzz${3:+-$3}; crate=${name}_fuzz; mkdir -p "$out/crates/$crate/src"
trap 'rm -f "$out/in.bin" "$out/got.bin" "$out/prog"' EXIT
if [ "$name" = dequantize_q6_k ]; then block=210 q6=-DQ6; else block=144 q6=; fi
{ perl -0pe 's/#\[total\]\nfn main\(\).*//s; s/^ghost .*\n//mg; s/^    (requires|ensures) .*\n//mg' "${2:-$here/../src/main.rt}"
  sed "s/BLOCK/$block/; s/KERNEL/dequantize_row_${name#dequantize_}/" "$here/harness.rt"; } > "$out/crates/$crate/src/main.rt"
clang -O2 $q6 -ffp-contract=off -I "$root/third_party/llama.cpp/ggml/include" -o "$out/fuzz" "$here/fuzz.c"
"$out/fuzz" gen "${1:-1}" "$out/in.bin" ${3:+few}
OUT=$out "$root/toolchain/rr" "fuzz${3:+-$3}" "$out/crates" --unproved --build-only -o /out/prog $crate > "$out/log" 2>&1 || { tail -20 "$out/log"; exit 1; }
docker run --rm -i --network none -v "$out:/out:ro" rattle-qemu qemu-x86_64 /out/prog < "$out/in.bin" > "$out/got.bin"
"$out/fuzz" check "$out/in.bin" "$out/got.bin"
