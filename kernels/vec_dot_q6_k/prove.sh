#!/bin/bash
# The verdict on the crate as it stands: freezes a copy, so that edits don't meet the run, and builds it with its proofs.
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd); b=$root/build/vec_dot_q6_k; f=$b/proved
rm -rf "$f"; mkdir -p "$f/vec_dot_q6_k" "$b/exe"; cp -R "$root"/kernels/vec_dot_q6_k/{src,specs,proofs} "$f/vec_dot_q6_k/"
OUT=$b/exe "$root/toolchain/rr" q6final "$f" --proved --build-only -o /out/final vec_dot_q6_k > "$b/proved.log" 2>&1; c=$?
echo "exit $c" | tee -a "$b/proved.log"
[ $c = 0 ] || exit $c
docker run --rm --network none -v "$b/exe:/out:ro" rattle-qemu qemu-x86_64 /out/final; echo "the program itself, under QEMU: exit $?" | tee -a "$b/proved.log"
