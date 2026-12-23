#!/bin/bash
# Usage: smoke.sh LABEL ARGS... ; runs rattle-run and reports exit status, time and peak memory.
l=$1; shift; s=$(date +%s); rattle-run "$@"; c=$?
exec 1>&2; echo "[$l] exit $c, $(($(date +%s)-s)) s, peak $(($(cat /sys/fs/cgroup/memory.peak)/1048576)) MiB"; exit $c
