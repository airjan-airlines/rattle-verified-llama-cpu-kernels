#!/bin/bash
# Trial run, summary only. The whole output goes to build/rms_norm/dev.out.
R=$(cd "$(dirname "$0")/../.." && pwd); O=$R/build/rms_norm/dev.out; mkdir -p "$R/build/rms_norm"
RR_MEM=${RR_MEM:-3g} "$R/toolchain/rr" dev "$R/kernels" rms_norm "$@" > "$O" 2>&1
grep -nE '^error|^    goal|^\[dev' "$O" | cut -c1-600 | head -60
