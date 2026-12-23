#!/bin/bash
# The fast trial, with a filtered log. Extra arguments go to `rr dev`. No verdict.
root=$(cd "$(dirname "$0")/../.." && pwd); log=$root/build/vec_dot_q6_k/dev.log
"$root/toolchain/rr" dev "${PARENT:-$root/kernels}" vec_dot_q6_k "$@" > "$log" 2>&1
grep -E '^error|^    goal|^\[dev|⊢|^  *[|] *-->|refused|Refused' "$log" | cut -c1-900
