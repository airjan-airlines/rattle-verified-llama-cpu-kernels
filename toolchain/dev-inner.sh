#!/bin/bash
# In the container: the prover's trial of crate /src/NAME, as bazel/dev.bzl runs it. It keeps its cache in /cache.
# It gives no verdict. dev-inner.sh NAME [--only PREFIX]...
set -euo pipefail
name=$1; shift; t=/opt/rattle/toolchain; root=/src/$name/src/main.rt; out=/cache/$name; mkdir -p /cache
extra=()
add() { [ -d "/src/$name/$2" ] || return 0; while read -r f; do extra+=("$1" "$3${f#/src/$name/$2/}=$f"); done < <(find -L "/src/$name/$2" -name '*.antt' | LC_ALL=C sort); }
add --antt proofs ""; add --spec specs ""; add --spec lemmas Lemmas/
step() { words=(); while IFS= read -r l; do
    if [ "$l" = @EXTRA@ ]; then words+=(${extra[@]+"${extra[@]}"}); else l=${l//@NAME@/$name}; l=${l//@OUT@/$out}; words+=("${l//@ROOT@/$root}"); fi
  done < "$t/steps/$1.args"; }
cd $t/root; s=$(date +%s)
step bodies; rattle "${words[@]}"
step theorem; records=(); for c in core access global alloc heap std os; do r=bazel-out/k8-fastbuild/bin/library/$c/$c.contracts.records; [ ! -f $r ] || records+=(--records $r); done
for i in "${!words[@]}"; do [ "${words[$i]}" != --threads ] || words[$((i+1))]=${THREADS:-4}; done
c=0; rattle "${words[@]}" --trial "${records[@]}" "$@" || c=$?
echo "[dev $name] exit $c, $(($(date +%s)-s)) s, peak $(($(cat /sys/fs/cgroup/memory.peak)/1048576)) MiB; no verdict" >&2; exit $c
