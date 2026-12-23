# Running Rattle on this Mac

The official compiler (sha256 f33002fb…47e0) runs under QEMU in the local image `rattle-qemu`, built from
`toolchain/Dockerfile`. Rosetta crashes it. There is no Bazel here: ignore `bazel` commands in Rattle's docs and
use these. The root is this repository's folder, called ROOT below.

| For | Command |
|---|---|
| Fast trial while proving. No verdict | `ROOT/toolchain/rr dev ROOT/kernels NAME [--only FUNCTION]` |
| The verdict: proves from scratch, then runs `main` | `ROOT/toolchain/rr LABEL ROOT/kernels --proved NAME` |
| Build without proofs, for tests | `OUT=DIR ROOT/toolchain/rr LABEL PARENT --unproved --build-only -o /out/x NAME`, then `docker run --rm -i --network none -v DIR:/out:ro rattle-qemu qemu-x86_64 /out/x < input`. Without `qemu-x86_64` it may die with exit 132 (Docker's own emulator) |

- A crate is `kernels/NAME/` with `src/main.rt`, `specs/Lib.antt`, `proofs/Lib.antt`, `proofs/Invariants.antt`, and
  if wanted `lemmas/`. NAME uses underscores. Only the crates of `std` can be dependencies, so copy shared text.
  `lemmas/X.antt` is passed as the spec `Lemmas/X.antt`.
- Redirect output to a file in your own folder, then `grep -E '^error|^    goal|^\[dev'`. A dump is long.
- **Put a hole on every goal that the default tactic can't do** (`goal known = ?name`). Otherwise the tactic burns its
  whole budget on it, and each run takes 200 s in place of 15 to 35 s. A hole also prints the goal unfolded.
- The first `dev` run of a crate takes about 3 minutes, and may be killed (exit 137) at 2 GB: use `RR_MEM=3g` for it. Never run two `dev` runs of one NAME at once: they share a cache.
- At most 4 runs go at once over all agents, and others wait their turn, so a slow run may just be queued. Don't raise
  RR_SLOTS. RR_MEM is 2g for each run. Only raise it if a run is killed (exit 137), to at most 3g.
- Give long commands a Bash timeout of 600000 ms, or run them in the background.
- Exit 0 of `--proved` is the only success. Then break the body on purpose once, and see it refused.
- `proved` `main` must be `#[total]` and call the kernel, and can't do IO. For fuzzing, make a second crate under
  `NAME/fuzz/` whose `main` is `#[unconfined]`, and have the test script copy the kernel's source into it, so that the
  text which is tested is the text which is proved.
- Mutants: put a copy of the crate in `NAME/mutants/ID/NAME/`, and run `rr dev NAME/mutants/ID NAME`. The names in the
  proofs then still resolve. Judge a mutant "accepted" only from exit 0. First run the unmutated copy, as a control.
- The oracle is C, built natively: `clang -O2 -ffp-contract=off -I ROOT/third_party/llama.cpp/ggml/include`, and
  `#include "ROOT/oracle/oracle.h"`. Put binaries in `ROOT/build/NAME/`.
- Don't change `third_party/`, `toolchain/`, `oracle/`, `docs/` or another kernel's folder.

What to read, in `ROOT/third_party/rattle`: `skills/rattle/SKILL.md`, `skills/antt/SKILL.md`, `skills/rattle/references/lemmas.md`
(Floats), and as needed `references/errors.md`, `references/large.md`. For floats see `rattle/logic/floats/src`
(`Value`: `val`, `fl`, `HasVal`; `Rounds`; `Proofs/FloatOps`, `Proofs/Rounding`, `Proofs/Bounds`) and
`rattle/library/core/specs/Numbers/Elementary.antt` (`exp`, `sin`, `cos`). Working examples:
`rattle/tests/programs/quadratic/roots` and `rattle/examples/ray_tracer`. In zsh, quote globs such as '--include=*.rt'.

## Finished kernels to copy from

- `kernels/f16_to_f32`: its README has the recipe (`copy-into.sh`), lemmas for f32, and lessons on `known` and tactics.
  Copy its layout for `fuzz/run.sh`, `mutants/run.py` and `proofs/Checks.antt` (negative lemmas and non-vacuity).
- Many lemmas in `RattleFloats.Proofs` are for binary64 only. Those for any format include `round_gives`, `mul_gives`,
  `fl-nat`, `Held-of_Multiple`, `same_val`. `//` binds tighter than `*`.
- `kernels/elementwise`: the pattern for a loop over slices with an elementwise postcondition (README, "The pattern";
  `proofs/Invariants.antt`, `proofs/Loops.antt`), and `rounds_of_round` in `proofs/Values.antt` for one rounded operation.

## More lessons

- **Check pure AnTT lemmas natively, in about 4 s**: `ROOT/build/antt-native/release/antt check --allow-holes FILE`, with a
  project file like `ROOT/build/elementwise/lem/antt-project.json` (make your own in `ROOT/build/NAME/lem`). Files that import
  `Rattle.core` or goals still need `rr dev`. Such a check is only for speed: the verdict is still `--proved`.
- For floats with no precondition about NaN, call the trait's method, `x.add(y)` or `x.mul(y)`, in place of the operator.
- State one strongest relation, prove the loop once for it, and derive the other clauses. A theorem that the contract allows
  only one answer makes negative lemmas short, and turns each mismatch in fuzzing into a violation of the spec.
- A mutant refused with `has no field` was refused only because a name in the proof changed. The prover didn't judge it,
  so back it with a wrong output that provably breaks the spec, and count such refusals apart in the table.
- `rr` may lose standard input. Pass test data through files under `/out`.
- Don't edit a crate while a check of it runs.
- Disk is short on this Mac. Delete large fuzz inputs and outputs right after each comparison, use a few MB for each mutant,
  and keep `ROOT/build/NAME` under about 200 MB. Never fill the disk: it would stop every agent.
