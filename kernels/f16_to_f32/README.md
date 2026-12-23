# f16_to_f32

Turns a half (IEEE binary16, as `u16`) into the `f32` with the same value. Upstream is
`ggml_compute_fp16_to_fp32` in `third_party/llama.cpp/ggml/src/ggml-impl.h`.

## What is proved

`f16_to_f32` in `src/main.rt` is `#[total]` (it ends, with no panic or overflow) and, for **every** `u16`:

- **finite** (exponent field below 31): the result is finite, its value is exactly the half's, and its sign bit is the
  half's, also for -0. The value is given in `specs/Lib.antt` as a rational, from the three fields:
  (-1)^s · t · 2^-24 for a subnormal, and (-1)^s · (1024 + t) · 2^(x - 25) for the others. There is no error bound, as the error is 0.
- **infinite**: the result is the infinity of the same sign.
- **nan**: the result is a NaN. Which NaN is left open.

There are no preconditions, no `unproved`, no axioms and no holes.

```
ROOT/toolchain/rr f16 ROOT/kernels --proved f16_to_f32
[f16] exit 0, 83 s, peak 2048 MiB
```

`main` is total and calls the kernel once. With the exponent's bias set to 113 the same command is refused:
`[broken] exit 1, 36 s, peak 1037 MiB`.

## Where the code departs from llama.cpp

- Upstream splits at the cutoff 2^27 on `two_w`, scales normals by a float product with 2^-112, and gets subnormals by
  subtracting 0.5. Ours puts together the bits of a normal, an infinity or a NaN with integers alone, and multiplies the
  fraction of a subnormal by ±2^-24. Both products and that subtraction are exact, so no rounding mode or FMA matters.
- NaN: upstream's product quiets a signalling NaN. Ours keeps it signalling, so 1,022 of 2,046 NaNs have other bits.
  The contract doesn't promise the NaN's sign or digits. No valid model holds a NaN half.
- On x86 with F16C, or by its lookup table, llama.cpp may not run this function at all. We compare with the scalar one.

## Exhaustive test

`fuzz/run.sh` puts the text of `src/main.rt` under a driver, builds it with `--unproved`, and compares all 65,536 answers
with the oracle, by bits (for a NaN, only that both are one):

```
PASS: 65536 halves, 0 differ; 2046 NaNs, of which 1022 have other bits than upstream's
```

So upstream's scalar function meets the same three clauses, by this test and not by proof.
The compiled text is the proved text, but this binary is from an unproved build with another `main`.

## Mutants

`python3 mutants/run.py [ID]...` proves with `rr dev` and tests on all halves. "Differ" counts halves whose bits are
wrong (or not a NaN where one is due). As the spec leaves one f32 for each half that is no NaN (`one_answer` below), each
of these breaks the spec, whatever the reason that the prover gave.

| ID | Change | Prover | Differ | First case |
|---|---|---|---|---|
| c00 | control, no change | accepted | 0 |  |
| e01 | each NaN becomes +0x7fc00000 | accepted | 0 |  |
| e02 | shifts and masks for `/` and `%` | refused (1) | 0 |  |
| e03 | factors swapped | refused (1) | 0 |  |
| m01 | sign dropped, normal arm | refused (1) | 30720 | 8400: got 38800000, want b8800000 |
| m02 | sign from `%` in place of `/` | refused (1) | 31745 | 4000: got c0000000, want 40000000 |
| m03 | exponent bias 113 | refused (1) | 61440 | 0400: got 39000000, want 38800000 |
| m04 | fraction shifted by 12, not 13 | refused (1) | 61380 | 0401: got 38801000, want 38802000 |
| m05 | exponent mask 15 | refused (1) | 32768 | 4000: got 00000000, want 40000000 |
| m06 | fraction mask 511 | refused (1) | 31746 | 0200: got 00000000, want 38000000 |
| m07 | returns zero | refused (1) | 65535 | 0001: got 00000000, want 33800000 |
| m08 | subnormal scale 2^-25 | refused (1) | 2046 | 0001: got 33000000, want 33800000 |
| m09 | special arm at exponent 30 | refused (1) | 4096 | 7800: got 7f800000, want 47000000 |
| m10 | sign dropped, subnormal arm | refused (1) | 1024 | 8000: got 00000000, want 80000000 |
| m11 | subnormals flushed to zero | refused (1) | 2046 | 0001: got 00000000, want 33800000 |
| m12 | infinity's exponent 254 | refused (1) | 2048 | 7c00: got 7f000000, want 7f800000 |
| m13 | NaN digits dropped, so a NaN is infinite | refused (1) | 2046 | 7c01: got 7f800000, want a NaN |
| m14 | off-by-one input | refused (1) | 63492 | 0000: got 33800000, want 00000000 |
| m15 | fraction subtracted | refused (1) | 61380 | 0401: got 387fe000, want 38802000 |
| m16 | subnormal arm at exponent 1 | refused (1) | 4096 | 0000: got 38000000, want 00000000 |
| m17 | infinity's sign dropped | refused (1) | 1 | fc00: got 7f800000, want ff800000 |
| m18 | one input wrong: 0x3c01 gives 1.0 | refused (1) | 1 | 3c01: got 3f800000, want 3f802000 |

- `e01` is accepted, and is allowed by the spec: only a NaN's sign and digits change. This is the one freedom that the spec has.
- `e02` and `e03` are equivalent code. Where one is refused, that is our proof, which follows the code's steps, and not the spec.
- No wrong mutant was accepted, so no spec hole was found. The spec wasn't changed.

## Checks of the spec (`proofs/Checks.antt`, proved in the same run)

- Known values: 1.0, -2.0, the largest 65504, the least normal 2^-14, the least 2^-24, and 1365/4096.
- `covered`, `apart`: each `u16` falls under one of the three clauses, and the finite one excludes the others.
- `one_answer`: two f32s that both decode a finite half are the same f32, so the clause fixes every bit. It takes `fits binary32` of both, which holds of any `f32` in a program.
- `one_half`: no f32 decodes two different halves. So the answer for a neighbour (`refuses_neighbour`, off-by-one) is refused, for every half.
- Refused: a NaN or an infinity for a finite half; zero of either sign for each half other than ±0; +0 for -0; the wrong infinity;
  an infinity or a number for a NaN.
- "Last element dropped" has no meaning for one number. Its place is taken by the dropped sign and the dropped digits (m01, m06, m13).
- Non-vacuity: there is no `requires`, and `main` calls the kernel. That these lemmas are really checked was tested by making one false: refused.

## For other kernels: what to copy

`copy-into.sh NAME DIR` writes three files into the crate `DIR` (named NAME):

| File | Holds |
|---|---|
| `specs/Half.antt` | `value`, `exponent`, `fraction`, `negative`, `Decodes`, `IsInfinity`, `IsNan` |
| `proofs/Half.antt` | `decodes_normal`, `decodes_subnormal`, and for callers `value_bound`, `decoded_bound` |
| `proofs/HalfGoal.antt` | `f16_to_f32-returns-clause-finite`, the answer to the function's one goal |

Then by hand:

1. `specs/Lib.antt`: `pub mod Half` and `pub use Rattle.NAME.specs.Half as half`. A clause can't say `specs.Half.X`, only `specs.half.X`.
2. `proofs/Lib.antt`: `pub mod Half`, `pub mod HalfGoal`, and
   `pub from Rattle.NAME.crate.proofs.HalfGoal use f16_to_f32-returns-clause-finite`. The default tactic has to be `auto`, or include it.
3. Paste `f16_to_f32` from `src/main.rt` at the crate's root, with `specs.` changed to `specs.half.`. Don't rename its variables, since the proof names them.

The lemma for callers, where `Decodes h r` is `known.f16_to_f32.ensures.finite proof_that_exponent_is_below_31`:

```antt
decoded_bound : (h : ℕ) (r : Float) → exponent h < 31 → Decodes h r → IsFinite r × (abs (val r) ≤ nat 65504)
```

This was tried in a crate `half_user`, whose `load` needs `h / 1024 % 32 < 31` and promises a finite f32 of size at most 65504:
`--proved half_user` gave `[user] exit 0, 69 s, peak 1529 MiB` (`ROOT/build/f16_to_f32/user/`).

## Open

Nothing in the contract is open. Not proved: that upstream's own steps meet the spec (tested on all inputs), and anything on NaN bits.
