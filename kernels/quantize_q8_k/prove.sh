#!/bin/bash
# prove.sh [KERNELS NAME]: the verdict, from scratch. Then it runs the proved executable, by QEMU: Docker would run it
# under Rosetta, which lacks the AVX instructions that round_ties_even compiles to, and gives exit 132.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd); root=$(cd "$here/../.." && pwd); kernels=${1:-$root/kernels}; name=${2:-quantize_q8_k}
out=$root/build/quantize_q8_k/bin; mkdir -p "$out"; rm -f "$out/$name"
export RR_MEM=${RR_MEM:-3g}
OUT=$out "$root/toolchain/rr" prove "$kernels" --proved --build-only -o "/out/$name" "$name"; c=$?
echo "rattle-run --proved --build-only: exit $c"; [ $c = 0 ] || exit $c
docker run --rm --network none -v "$out:/out:ro" rattle-qemu qemu-x86_64 "/out/$name"; c=$?
echo "the proved executable: exit $c"; exit $c
