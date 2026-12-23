#!/bin/sh
f=$1; o=../o/$(echo "$f" | tr '/' '_').o; [ "$o" -nt "$f" ] && exit 0
F="-O3 -DNDEBUG -mcpu=native -w -D_DARWIN_C_SOURCE -DGGML_USE_CPU -DGGML_USE_CPU_REPACK -DGGML_USE_LLAMAFILE -Iinclude -Isrc -Iggml/include -Iggml/src -Iggml/src/ggml-cpu"
case $f in *.c) clang -std=c11 $F -c "$f" -o "$o";; *) clang++ -std=c++17 $F -c "$f" -o "$o";; esac || echo "FAILED $f"
