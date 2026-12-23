#!/bin/bash
# The fast trial, with a filtered log. Extra arguments go to `rr dev`. No verdict.
root=$(cd "$(dirname "$0")/../.." && pwd); log=$root/build/mul_row/dev.log
RR_MEM=${RR_MEM:-3g} "$root/toolchain/rr" dev "$root/kernels" mul_row "$@" > "$log" 2>&1
grep -E '^error|^    goal|^\[dev|⊢|^  *[|] *-->|refused|Refused' "$log" | cut -c1-700
