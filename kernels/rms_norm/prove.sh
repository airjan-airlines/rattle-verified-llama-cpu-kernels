#!/bin/bash
# The verdict, and then the proved program run under QEMU. `rattle-run` would run it under Rosetta, which has no AVX2
# or FMA, so that core's `exp` stops there with an illegal instruction (exit 132) after the proof has passed.
# prove.sh [DIR [NAME]]: DIR holds the crate NAME.
R=$(cd "$(dirname "$0")/../.." && pwd); D=${1:-$R/kernels}; N=${2:-rms_norm}; O=$R/build/rms_norm; mkdir -p "$O"; rm -f "$O/$N.proved"
OUT=$O RR_MEM=${RR_MEM:-3g} "$R/toolchain/rr" "$N" "$D" --proved --threads 4 --build-only -o "/out/$N.proved" "$N" || exit
docker run --rm --network none -v "$O:/out:ro" rattle-qemu qemu-x86_64 "/out/$N.proved"; c=$?
echo "[$N] the program: exit $c"; exit $c
