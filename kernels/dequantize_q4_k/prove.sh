#!/bin/bash
# prove.sh: the verdict. Proves the crate from scratch and builds `main` from the proved text, then runs it.
# rattle-run would start the program itself, but Docker's own emulator lacks an instruction that it uses (exit 132),
# so build only, and run it by naming QEMU.
root=$(cd "$(dirname "$0")/../.." && pwd); name=$(basename "$(cd "$(dirname "$0")" && pwd)"); out=$root/build/$name/proved
rm -rf "$out"; mkdir -p "$out"
OUT=$out "$root/toolchain/rr" "$name" "$root/kernels" --proved --build-only -o /out/main "$name" || exit $?
docker run --rm --network none -v "$out:/out:ro" rattle-qemu qemu-x86_64 /out/main; c=$?; echo "[$name] the proved main ran: exit $c"; exit $c
