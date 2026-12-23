#!/bin/bash
# The fast trial, with a filtered log. Extra arguments go to `rr dev`.
root=$(cd "$(dirname "$0")/../.." && pwd); mkdir -p "$root/build/vec_dot_q4_k"; "$root/toolchain/rr" dev "$root/kernels" vec_dot_q4_k "$@" > "$root/build/vec_dot_q4_k/dev.log" 2>&1
grep -E '^error|^    goal|^\[dev|⊢|^  *[|] *-->|refused|Refused' "$root/build/vec_dot_q4_k/dev.log" | cut -c1-900
