# Brief for a kernel

Goal: each numerical kernel of a Llama Q4_K_M forward pass, rewritten in Rattle and proved against a spec
that a reader can trust. Verification first. Speed is not a goal yet.

## Kernels

| # | Kernel | What the contract should say |
|---|---|---|
| 1 | `f16_to_f32` | Exact: the value of the result is the value of the half, for each finite input |
| 2 | `vec_dot_q4_K_q8_K` | Integer part exact, and the float result within a stated bound of the real dot product of the decoded blocks |
| 3 | `vec_dot_q6_K_q8_K` | As 2 |
| 4 | `quantize_row_q8_K` | Each quant is the nearest integer to the scaled input as computed, `bsums` exact, decode error bounded |
| 5 | `dequantize_row_q4_K` | Within a bound of the exact decoded value |
| 6 | `dequantize_row_q6_K` | As 5 |
| 7 | `rms_norm` | Within a relative bound of `x / sqrt(mean(x²) + eps)` |
| 8 | `rope` (rotation, and the sin/cos table) | Within a bound of the exact rotation |
| 9 | `softmax` | Within a bound of the exact softmax, results in [0, 1] |
| 10 | `silu` / `swiglu` | Within a bound of `x / (1 + exp(-x))` |
| 11 | `add`, `mul`, `scale` | Each element is the correctly rounded result |

Specs are over real or rational numbers, or integers. A spec that repeats the code's float operations in order
is only a refinement claim. If that is all that was proved, say so and don't call it an error bound.

## Rules on claims

1. Never get a pass by weakening an `ensures`, strengthening a `requires`, or using `proved = False`, `unproved`
   or `axioms`. If a goal stays open, report it as open.
2. "Proved" means that `bazel build` of a proof-enabled target (or `rattle-run --proved`) exited with 0 on the
   final text. `.dev` and `--unproved` give no verdict.
3. Rattle builds a library's theorem without some whole-program checks, so each kernel also needs a proved
   `main` that calls it.
4. List every precondition in the kernel's README in plain words, with why a real model meets it.
5. Give bounds as numbers for real sizes (say n = 4096), not only as formulas. A bound that is larger than the
   answer is a finding to report, not a success.
6. Read "Contracts that mislead" in `third_party/rattle/rattle/docs/THREAT_MODEL_DETAILS.md` and check each
   clause against it. In particular, a misspelled constructor or a constant in a pattern matches anything.
7. Where the code departs from llama.cpp (evaluation order, FMA, clamping, NaN), say so.

## Evidence, besides the proof

- **Fuzzing**: compare with `oracle/`, which is llama.cpp's scalar code copied verbatim. Exhaustive where the
  input space allows it (all 65,536 halves). Include extremes: zeros, subnormals, largest quants, mixed signs,
  lengths 0 and 1 block, and unaligned remainders where the kernel takes any length.
- **Mutants**: swapped operator, dropped remainder, off-by-one index, returned zero, skipped accumulator, wrong
  shift or mask, wrong sign. Try to prove each. Sort survivors into *equivalent* (say why) and *spec hole*
  (fix the spec, then rerun all). An open goal alone doesn't show that a mutant is wrong, so also show an input
  on which it breaks the spec, or prove that one exists.
- **Negative lemmas**, in AnTT: the spec rejects all-zero output, output with the last element dropped, NaN, and
  output from an off-by-one index, each for a concrete input that meets `requires`.
- **Non-vacuity**, in AnTT: a concrete, realistic input meets `requires`, and so does a general family (any
  length up to the limit, mixed signs, all finite values in range). The scalar reference meets `ensures`.

## Layout

`kernels/NAME/` holds `src/`, `specs/`, `proofs/`, `lemmas/`, `BUILD.bazel`, `fuzz/`, `mutants/`, and `README.md`
with: the claim in words, preconditions, bound at real sizes, commands with their output, mutant table, open goals.
Each agent writes only in its own folder. Propose shared lemmas in the README, and don't edit another's files.
