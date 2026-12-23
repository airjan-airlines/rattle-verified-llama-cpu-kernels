# softmax

A Rattle version of what llama.cpp's `ggml_compute_forward_soft_max_f32` does to one row (`ggml/src/ggml-cpu/ops.cpp`,
line 5971), with its helpers `ggml_vec_max_f32`, `ggml_vec_soft_max_f32` and `ggml_vec_scale_f32`.

## Status

Proved: `kernels/softmax/prove.sh` exits with 0 on this text. No goal is open, and no axiom, `unproved` or
`proved = False` is used. Rattle's own trusted base applies (its compiler, the x86-64 and Linux models, and core's `exp`).

## What is proved

For a row x of length n, let S(x)ᵢ = e^xᵢ / Σⱼ e^xⱼ over the real numbers, where an entry of -∞ counts as 0
(`reals.Analysis.Exp` is e^). Every function terminates and doesn't panic, for every input of matching lengths.

`softmax(y, x)`, with y as long as x:

| Rows | Result |
|---|---|
| 1 ≤ n ≤ 2^24, each entry finite or -∞, at least one finite | each yᵢ is finite, 0 ≤ yᵢ ≤ 1, and \|yᵢ - S(x)ᵢ\| ≤ R(n)·S(x)ᵢ + 2^-148 |
| | yᵢ is exactly +0 where xᵢ = -∞ |
| | \|Σ yᵢ - 1\| ≤ R(n) + n·2^-148, the sum taken over the reals |
| any n, a NaN or +∞ somewhere, or every entry -∞ | each yᵢ is a NaN |
| n > 2^24, each entry finite or -∞, at least one finite | only that y keeps its length: **no bound is claimed** |

**R(n) = 2^-22 + 2^-34 + n·2^-51**

| n | R(n) |
|---|---|
| 4096 | 2.38479e-7 |
| 131,072 | 2.38535e-7 |
| 16,777,216 (the limit) | 2.4594e-7 |

2^-148 is 2.8e-45, two units of the least subnormal. Every row of 1 to 2^24 entries either has a softmax or
is one of those that give NaNs, never both (`covers` and `not_both` in `proofs/Evidence.antt`).

`softmax_masked(y, w, x, mask, scale)` first sets wᵢ to xᵢ·scale + maskᵢ, each operation rounded to f32 as IEEE 754 says, and
then y to the softmax of w. The bound above is about **w as computed**. For w itself the claim is only that it is this f32 expression, not how far
it is from the real x·scale + mask. If a product is finite and its mask -∞, w is -∞ (`mask_hides`), so y is exactly 0.

### Where the bound comes from

m is the largest entry, y'ᵢ = f32(exp(xᵢ - m)), s = Σ y'ᵢ in f64, r = f32(1 / s), and yᵢ = f32(y'ᵢ·r).

| Step | Relative | Absolute |
|---|---|---|
| xᵢ - m rounded in f64 (it isn't always exact) | 2^-41 down to -1024 | both sides below 2^-1000 beyond |
| core's f64 exp | about 2^-51 | |
| rounding to f32, for yᵢ and again within s | 2^-24, twice | 2^-150 |
| n additions in f64 | n·2^-52 | |
| 1 / s, rounded to f32 | 2^-24 | |
| the f32 product | 2^-24 | 2^-150 |

That is 4·2^-24 = 2^-22, and the rest has slack. No result can exceed 1: y'ᵢ ≤ 1 since xᵢ ≤ m, and the computed s is at least
1 - 2^-27, so 1/s ≤ 1 + 2^-25, which rounds to 1 in f32. A result of exactly 1 does occur.

## Preconditions

`requires` has only equal lengths. Everything else is a premise inside `ensures`, with the other rows answered too.
A model's rows meet the premise: attention scores are finite, the mask holds 0 or -∞, a token always sees itself, and rows are at most the
context length (131,072 for Llama 3.1). A NaN or +∞ means the model has already failed, and here it stays visible.

## How this departs from llama.cpp

- **f64 inside `exp`.** Upstream computes `expf(x[i] - max)` with an f32 subtraction, and its SIMD builds use `ggml_v_expf`. Here both the
  subtraction and exp are in f64, and the result is rounded to f32. The bound does not hold for upstream (see below).
- The rest has upstream's shape: a maximum from -∞ with `MAX`, an f64 sum, `1.0/sum` in f64 passed on as f32, an f32 product.
- Scalar code. SIMD builds of upstream also add each vector's lanes in f32 before the f64 sum.
- One row at a time. Not covered: the loop over rows and threads, tensor shapes, the ALiBi bias (`max_bias` > 0; without it the slope is 1),
  attention sinks, f16 masks, and output into the input's own buffer.
- Upstream asserts in debug builds that no score is a NaN. Here such rows are allowed and give NaNs, as upstream's release build does.

## Tests

`fuzz/run.sh SEED full` compiles this text and runs it under QEMU on 352 rows with 1,017,260 results: lengths 0 to 40, 64, 257, 1000, 4096
and 131,072; normal, uniform, peaked, spread over ±400, all equal, one unmasked, half masked, causal, any finite bits, near the
subnormals, overflowing scores, NaN, +∞ and all-masked rows. `check.py` checks every result against mpmath at 300 bits.

Seeds 1, 2, 3: every clause holds.

| | Largest seen | Proved |
|---|---|---|
| relative error, exact value ≥ 2^-126 | 1.695e-7 (n = 257) | 2.3848e-7 at n = 4096 |
| absolute error, exact value < 2^-126 | 1.53e-45 | 2.8e-45, plus the relative part |
| part of an entry's own bound used | 0.711 | 1 |
| \|Σ y - 1\| | 5.93e-8 | 2.38e-7 |
| result | 1 | 1 |

**Beside upstream's scalar path** (`fuzz/upstream.c`, the C loops with this Mac's `expf`; the same rows): 12.6 to 13.2% of results differ in bits,
by up to 60 units in the last place. The scores are the same bits and the NaNs are in the same places.
On seed 1 upstream is outside this bound at 28,260 of 1,017,260 results. Its worst relative error is 3.13e-6, or 13 times the bound, at a
result near 1e-31: the f32 subtraction moves the exponential by up to |x - max|·2^-24. Results of small x - max are close.
Upstream's SIMD paths were not run.

## What the specs refuse, and that they can be met

Proved in `proofs/Evidence.antt`, checked with the crate.

- For every row that has a softmax: all zeros (any n), a NaN or infinity anywhere, any other length, any value but +0 for a masked entry.
- For rows with a NaN, +∞ or all masked: a number anywhere.
- For the row [1, 0, -∞]: 1 for the largest entry (no division, or a sum without the other entry), 1/2 or less for it (the wrong sign, or a sum
  started at 1), an entry left at 0, and good results moved by one place.
- For scores: a finite score under a mask of -∞, if the product is finite.
- Met by: every list of 1 to 2^24 finite floats, of any signs and sizes (`finite_row`); [1, 0, -∞]; and scores under any mask of -∞ and
  numbers that leaves an entry and doesn't overflow (`masked_row`). The program's `main` calls both functions on a masked row.

## Mutants

`mutants/run.py` tries the unchanged proofs on each mutant and fuzzes it (seed 7, small). Full messages are in `mutants/results.tsv`.
The control, the unchanged code, is proved and holds. No mutant is proved.

**Wrong: refused by the proofs, and seen by the fuzzer to break a clause (26)**

| Mutant | Change | Clause seen broken first |
|---|---|---|
| `max_not_subtracted` | exp(x), with no maximum taken off | finite |
| `wrong_sign` | exp(max - x) | bound |
| `no_division` | 1 in place of 1 / sum | bound |
| `sum_without_last` | last element left out of the sum | finite |
| `sum_from_1` | sum started at 1 | bound |
| `last_not_written` | last output not written | range |
| `last_not_scaled` | last output not scaled | bound |
| `masked_gets_weight` | a masked entry has weight 1e-6 | bound |
| `masked_gets_least_float` | a masked entry has weight 2^-149 | masked |
| `power_index_even` | entry i/2·2 for i | bound |
| `power_index_0` | entry 0 for i | bound |
| `smallest` | the minimum for the maximum | finite |
| `max_skips_first` | maximum without the first entry | finite |
| `max_skips_last` | maximum without the last | finite |
| `all_zeros` | returns 0 | bound |
| `all_ones` | returns 1 | bound |
| `sum_for_part` | times the sum, not divided by it | bound |
| `nan_to_zero` | a NaN reciprocal becomes 0 | GivesNans |
| `small_flushed` | powers below 1e-9 become 0 | bound |
| `scale_dropped` | x + mask | AreScores |
| `mask_dropped` | x·scale | AreScores |
| `mask_index_0` | mask[0] for mask[i] | AreScores |
| `scale_after_mask` | (x + mask)·scale | AreScores |
| `scores_last_dropped` | last score not written | AreScores |
| `mask_ignored` | softmax of x, not of the scores | bound |
| `f32_subtraction` | x - max in f32, as upstream has it | bound |

**Correct: the clauses hold, but the unchanged proofs don't fit (4).** They follow the code's own expressions. The spec doesn't rule these out.

| Mutant | Why it is correct |
|---|---|
| `sum_order` | wide + sum: f64 addition commutes |
| `product_order` | v·y: f32 multiplication commutes |
| `max_strict` | `if v > max`: a NaN no longer enters the maximum, but it still reaches the sum |
| `masked_short_cut` | gives 0 for -∞ without calling exp; an all-masked row still gives 0·∞, a NaN |

These refusals are by `rr dev`. For `sum_from_1`, `--proved` was run too and refused it. A refusal shows that this proof fails, not that the spec
is false of the mutant. The broken clause in the first table, or a lemma above, shows that.

## Spec holes and limits

- No wrong mutant was accepted, so none was found by mutation.
- `IsScore` repeats the code's f32 operations. It shows that the right entries are combined, not that the scores are accurate.
- `sum` follows from `near` (`Rows.sums_to_one`), so it adds no strength. It is there for callers.
- Above 2^24 entries nothing is said about the values. A NaN result there would be allowed by the spec.

## Reusable lemmas

`proofs/Sums.antt`, for other kernels with an f64 accumulator: `added_off` (for up to 2^24 f32 values from 0 to 1, the f64 sum is within
n·2^-52·S + n·2^-1070 of the real sum S), `added_nan`, `sums_off` (entrywise bounds add up), `sum_scaled`,
`sum_at_most`, `member_below`. `proofs/Largest.antt`: a loop with `MAX` finds the largest entry.

## Files and commands

- `src/main.rt` the code, `specs/Lib.antt` the claims (read these two), `specs/Steps.antt` relations between the code's parts
- `prove.sh` the verdict; `dev.sh` and `check.sh MODULE` quick trials without one
- `fuzz/run.sh [SEED] [full|small]`; `fuzz/check.py compare IN OUT OTHER` sets upstream's output beside it
- `mutants/run.py [ID...]`

```
$ kernels/softmax/prove.sh
/root/.cache/rattleup/softmax-6fca4c353857ca6c/softmax.bin
[softmax] exit 0, 48 s, peak 1457 MiB
[softmax] the program: exit 0
```
