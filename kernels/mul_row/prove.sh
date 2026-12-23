#!/bin/bash
# The verdict on the crate as it stands: freezes a copy, so that edits don't meet the run, and builds it with its proofs.
# Then it runs the proved program under QEMU by name: Docker's own emulator lacks the AVX instructions (exit 132).
set -uo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd); b=$root/build/mul_row; f=$b/proved; log=$b/${LOG:-proved.log}
rm -rf "$f"; mkdir -p "$f/mul_row" "$b/exe"; cp -R "$root"/kernels/mul_row/{src,specs,proofs} "$f/mul_row/"
export RR_MEM=${RR_MEM:-3g}
OUT=$b/exe "$root/toolchain/rr" mul_row "$f" --proved --build-only -o /out/final mul_row > "$log" 2>&1; c=$?
echo "exit $c" | tee -a "$log"; [ $c = 0 ] || exit $c
docker run --rm --network none -v "$b/exe:/out:ro" rattle-qemu qemu-x86_64 /out/final; echo "the proved program itself: exit $?" | tee -a "$log"
