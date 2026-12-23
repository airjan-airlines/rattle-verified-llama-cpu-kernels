# silu and swiglu

Rattle versions of llama.cpp's `ggml_vec_silu_f32` and `ggml_vec_swiglu_f32` (`ggml/src/ggml-cpu/vec.cpp`, lines 495
and 536), for slices of any length.

## Status

Proved: `kernels/silu/prove.sh` exits with 0 on this text. No goal is open, and no axiom, `unproved` or
`proved = False` is used. Rattle's own trusted base applies (its compiler, the x86-64 and Linux models).

## What is proved

Write S(x) = x / (1 + e^-x) over the real numbers, with `reals.Analysis.Exp` as e^. Every function terminates and
doesn't panic, for every input.

| Function | For | The result r |
|---|---|---|
| `silu(x)` | finite x | finite, and \|r - S(x)\| ≤ (2^-24 + 2^-48)·\|S(x)\| + 2^-150 + 2^-790 |
| | x = +∞ | +∞ |
| | x = -∞, or a NaN | a NaN |
| `gated(x, g)` | finite x, g | not a NaN. If finite, \|r - S(x)g\| ≤ (2^-23 + 2^-46)·\|S(x)g\| + (2^-150 + 2^-172)·\|g\| + 2^-150 |
| | | If +∞, S(x)g ≥ 2^128 - 2^106. If -∞, S(x)g ≤ -(2^128 - 2^106) |
| | x = -∞, x or g a NaN | a NaN |
| `vec_silu(y, x)` | any length | y has x's length, and each y[i] is as `silu(x[i])` |
| `vec_swiglu(y, x, g)` | any length | the same, with `gated(x[i], g[i])` |

**In numbers.** The relative part is 5.96e-8 for silu and 1.19e-7 for swiglu. The absolute part is 7.0e-46 for silu, half
of the least subnormal. These are bounds per element, so they are the same for n = 4096. The bound for silu is 2^-48
from the best that any f32 result can have, since one rounding costs 2^-24 and 2^-150.

**Large |x|.** Below about -91.9, S(x) is smaller than the normal f32 numbers, and from about -108.7 r is ±0, within 2^-150 of
the truth. Below about -709, e^-x overflows f64, and x/∞ = -0, where the truth is under 2^-860 in size. For large
positive x, e^-x vanishes and r is x.

**Not stated:** the sign of a zero, which NaN comes out, and `gated` with x = +∞ or an infinite g, but for the NaNs above.

This says that each element is close. It doesn't say that a model's output is.

## Preconditions

- `vec_silu`: y and x have one length. `vec_swiglu`: so do y, x and g. Upstream passes one n for all, so its callers
  promise it already.
- Nothing is asked of the values. The scalar functions have no precondition.
- By the types, y doesn't overlap an input. **Upstream may put a unary operator in place (y = x)**, which this doesn't
  cover. An engine has to give another slice, or add an in-place variant.

## Where it departs from llama.cpp

- **It computes in f64 and rounds once.** Upstream's scalar line is `x/(1.0f + expf(-x))` in f32. So this proves a better
  formula than upstream's, and says nothing of upstream's own code or its bits. Measured over all 4,278,190,080 finite f32 (`fuzz/upstream.c`, with macOS's
  `expf`, not glibc's):

| | Upstream's scalar line | f64 inside |
|---|---|---|
| Worst relative error, normal results | 1.74e-7 = 2^-22.45, at x = -16.651 | 2^-24.0000 |
| Normal S(x) that comes out as 0 | 410,772 arguments, from x = -88.72 on. Error up to 2.6e-37 | none |
| Worst error where S(x) is subnormal | 1.2e-38 | 2^-150 = 7.0e-46 |

  They differ in bits at 3.92% of the arguments, by at most 2^-22.04 relative where neither is 0. So **upstream's formula breaks this
  contract**, by up to 3 times the relative bound, and by flushing where `expf` overflows.
  The right column is a C transcription, which gave the kernel's bits at all 9,368,825 finite arguments of the fuzz run.
- Upstream's SIMD loops use another exponential (`ggml_v_expf`). They weren't measured or modelled.
- swiglu's product is in f32 as upstream's is. The SIMD loops don't fuse it either.
- No SIMD, and f64 `exp` for each element, so it is slower than upstream. Speed wasn't measured.

## Commands

```
$ kernels/silu/prove.sh          # rr silu kernels --proved --threads 4 --build-only -o /out/silu.proved silu, then the program
/root/.cache/rattleup/silu-58f370e4bfb06776/silu.bin
[silu] exit 0, 62 s, peak 1978 MiB
[silu] the program: exit 0
$ kernels/silu/fuzz/run.sh 2 512
2365 cases, 9402118 elements, 9368825 finite x, 274007 products overflowed
silu:   worst relative error 2^-24.0001 (normal results), worst absolute 2^-150.0000 (subnormal), 1.000000 of the bound
swiglu: worst relative error 2^-23.1351 (normal), 1.000000 of the bound
ALL CLAUSES HOLD
$ clang -O2 -ffp-contract=off -o build/silu/upstream kernels/silu/fuzz/upstream.c && build/silu/upstream
$ python3 kernels/silu/mutants/run.py
```

## Fuzzing

`fuzz/run.sh SEED STEP` compiles the kernels' own text, without proofs, and tests each clause of the specs on: each STEPth bit
pattern of f32, 1,000,000 arguments near the interesting points, all pairs of 105 special values (zeros, subnormals, infinities,
NaNs, the neighbours of -88, -103, -108.5, -709.78, 88.7), and lengths 0 to 70. All are screened in f64. The worst 200 of each
class, the special pairs and 20,000 at random are done again with mpmath at 400 bits against the exact bound.

| | Proved bound | Largest seen (9,402,118 elements) |
|---|---|---|
| silu, normal results | 2^-24 + 2^-48 relative (+ 2^-150) | 2^-24.0001 |
| silu, subnormal results | 2^-150 + 2^-790 absolute (+ 2^-24 relative) | 2^-150.0000 |
| swiglu, normal results | 2^-23 + 2^-46 relative | 2^-23.135 |

## Evidence that the contract is neither weak nor empty (`proofs/Evidence.antt`, checked by `--proved`)

| Theorem | Says |
|---|---|
| `at_one` | Every accepted silu(1) is in [0.49, 1.01] (S(1) is 0.731) |
| `refuses_zero`, `refuses_zeros`, `gated_refuses_zero` | 0 is refused at x = 1, so an all-zero output is |
| `refuses_nan`, `refuses_infinity`, `gated_refuses_nan` | A NaN is refused at every finite argument, and for silu an infinity |
| `refuses_argument` | r = x is refused, at 1/2 |
| `refuses_shorter`, `refuses_unwritten_last`, and `gated_` ones | A dropped last element, or one that kept its old 0, is refused |
| `refuses_shifted`, `gated_refuses_shifted` | Good results for the elements one place on are refused |
| `has_target` | Any list of x, of any length and any floats, has a y that meets `requires` |
| `has_room`, `within_range` | If \|x\| and \|g\| are at most 2^63, of any signs, the result is finite and within the bound |

That the code itself meets `ensures` is the main theorem, so the contract can be met at every input.

## Mutants

| Mutant | Proofs | Specs' clauses in the fuzz run | First break |
|---|---|---|---|
| `control` | PROVED | holds |  |
| `sign_of_x` | refused | BROKEN | silu(+inf) at x=inf, g=0.0 |
| `one_minus_exp` | refused | BROKEN | silu finite at x=0.0, g=0.0 |
| `one_dropped` | refused | BROKEN | silu finite at x=3.4028235e+38, g=0.0 |
| `two_for_one` | refused | BROKEN | silu bound at x=1.1754942e-38, g=0.0 |
| `product_for_quotient` | refused | BROKEN | silu finite at x=-3.4028235e+38, g=0.0 |
| `sigmoid` | refused | BROKEN | silu(+inf) at x=inf, g=0.0 |
| `returns_x` | refused | BROKEN | silu NaN at x=-inf, g=0.0 |
| `returns_zero` | refused | BROKEN | silu(+inf) at x=inf, g=0.0 |
| `negated` | refused | BROKEN | silu(+inf) at x=inf, g=0.0 |
| `nan_to_zero` | refused | BROKEN | silu NaN at x=nan, g=0.0 |
| `flush_small` | refused | BROKEN | silu NaN at x=-inf, g=0.0 |
| `relu_above_16` | refused | BROKEN | silu bound at x=16.599998, g=0.0 |
| `silu_last_dropped` | refused | BROKEN | silu NaN at x=nan, g=-1501241400000.0 |
| `silu_first_skipped` | refused | BROKEN | silu bound at x=0.0, g=0.0 |
| `silu_index_0` | refused | BROKEN | silu(+inf) at x=inf, g=0.0 |
| `silu_index_even` | refused | BROKEN | silu finite at x=1.0, g=-0.0 |
| `gate_dropped` | refused | BROKEN | swiglu NaN at x=0.0, g=nan |
| `gate_added` | refused | BROKEN | swiglu bound at x=3e-45, g=0.0 |
| `bilinear` | refused | BROKEN | swiglu NaN at x=-inf, g=1e-45 |
| `arguments_swapped` | refused | BROKEN | swiglu NaN at x=-inf, g=3e-45 |
| `gated_returns_zero` | refused | BROKEN | swiglu NaN at x=-inf, g=0.0 |
| `gated_saturates` | refused | BROKEN | swiglu bound at x=3.4028235e+38, g=3.4028235e+38 |
| `swiglu_last_dropped` | refused | BROKEN | swiglu NaN at x=nan, g=-1501241400000.0 |
| `swiglu_gate_index_0` | refused | BROKEN | swiglu no NaN at x=7.7797565, g=2.5364283e-26 |
| `swiglu_ungated` | refused | BROKEN | swiglu NaN at x=0.0, g=nan |
| `sum_order` | refused | holds |  |
| `product_order` | refused | holds |  |

`mutants/run.py` holds each edit. "Refused" is by `rr dev` with the proofs unchanged. For many it means only that a proof names a value that the
mutant no longer has, so the refusal alone shows little. The input in the last column is what shows that the mutant breaks the specs.

- 25 mutants are broken and refused. No broken one was accepted.
- `sum_order` and `product_order` are equivalent: floating-point `+` and `*` commute. The specs hold, but the proofs follow the code's order,
  so they are refused until two terms are swapped.
- `swiglu_last_dropped` was also tried with `--proved`, and refused (exit 1).

## Spec holes found, and fixed

- `gated` first said nothing where \|S(x)g\| > 2^127, so there any result but a NaN was accepted. Now a finite result has to be in the bound
  everywhere, and an infinite one needs a product of almost 2^128 on its side.
- `gated` first said nothing of NaN arguments, so a NaN could have come out as 0. Now it can't.

## For the other kernels

- `proofs/Errors.antt` (reals only): `Off e a b` (at most e apart), `Off-abs`, `Off-widen`, `fl_off` (one rounding), `rounded_off`
  (`RoundsWithin` to `Off`), `rounded_huge` (rounded to ∞, so large), `mul_size`, `mul_size_neg`, `quotient_off`.
- `proofs/Steps.antt` (floats): `val_small` (|f32| ≤ 2^128), `narrowed_val` (f64 to f32), `add_one`, `divided`, `divided_by_huge`, `add_cases`.
- `proofs/Overflow.antt`: `mul_rounds`, an f32 product with no range to prove (after `kernels/elementwise/proofs/Values.antt`).
- `proofs/Gated.antt`: `product_off`, the error of an approximate factor times an exact one. RoPE and softmax have that shape.
- `proofs/Filling.antt`: `filled_next`, `all_filled`, for any loop that fills a slice.
- `proofs/Bound.antt`: `same_finite`, `same_infinite`, `still_nan`, to remove `canonicalize`.

Lessons:

- **Check lemmas natively in 3 to 6 s.** `check.sh MODULE` runs `build/antt-native/release/antt` on the modules of
  `proofs/` that don't use `ThisTarget`. It copies them, and core's specs, under names without dots into
  `build/silu/native`. Use `dev` only for the goals of functions.
- A program that calls core's `exp` (or any FMA) dies with exit 132 in `rattle-run --proved`, *after* the
  proof: Docker runs the result under Rosetta. `prove.sh` passes `--build-only -o`, and starts it with `qemu-x86_64`.
- State each step's algebra over plain real variables, and give `lin` the products by `✕`. It then deals with 2^-1075 at once.
- Operators on floats have a goal "no NaN". `MaybeNan` avoids it, so a function needs no precondition on its values.
- A `known` field that doesn't exist (`known.zzz`) makes `dev` list the real ones in 20 s.
- A proof module can't be named as a name that `Lib.antt` brings in (`Silu`, `Steps`).
- `RR_MEM=3g` was needed once: at 2 GB one run was killed.
