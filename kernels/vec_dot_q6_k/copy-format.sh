#!/bin/bash
# copy-format.sh [--check]: copies dequantize_q6_k's spec of the q6_K format, which proofs/Format.antt compares with ours.
# With --check it only says whether the copies are still the same.
here=$(cd "$(dirname "$0")" && pwd); from=$here/../dequantize_q6_k/specs; t=$(mktemp -d)
{ echo "-- Copied by copy-format.sh from kernels/dequantize_q6_k/specs/Half.antt. Don't edit it here."; cat "$from/Half.antt"; } > "$t/Half.antt"
{ echo "-- Copied by copy-format.sh from kernels/dequantize_q6_k/specs/Lib.antt. Don't edit it here."
  sed '/^pub mod Half$/d; /^pub use .*Half as half$/d; s/Rattle\.dequantize_q6_k\.specs\.Half/Rattle.vec_dot_q6_k.crate.proofs.Half/' "$from/Lib.antt"; } > "$t/Q6K.antt"
for f in Half Q6K; do
  if [ "${1:-}" = --check ]; then cmp "$t/$f.antt" "$here/proofs/$f.antt" || c=1; else cp "$t/$f.antt" "$here/proofs/$f.antt"; fi
done; rm -r "$t"; [ -z "${c:-}" ] && echo "the copies are the same"
