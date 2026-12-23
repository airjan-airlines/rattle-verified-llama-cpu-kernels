#!/bin/bash
# Fetches the pinned sources into third_party/ and builds the Docker image that runs Rattle under QEMU.
set -euo pipefail
cd "$(dirname "$0")"
get() { # name, url, commit
  local d=third_party/$1
  [ ! -e "$d" ] || { echo "$d is already there"; return; }
  git init -q "$d"; git -C "$d" fetch -q --depth 1 "$2" "$3"; git -C "$d" checkout -q FETCH_HEAD; echo "$d at $3"
}
get llama.cpp https://github.com/ggml-org/llama.cpp 127699c614315eb978a84fc39c63f7fea3c3cec6
get rattle https://github.com/anthropics/rattle 3237c1496bb7566637d2bacf51c67d8c984d4e56   # only to read
docker build -t rattle-qemu toolchain
