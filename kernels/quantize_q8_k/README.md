# quantize_q8_k: llama.cpp's `quantize_row_q8_K`, proved

`quantize_row(x, y)` turns `256 * y.len()` floats into `y.len()` blocks of one scale `d: f32`, 256 quants `qs: i8` and
16 sums `bsums: i16`. On x86, llama.cpp runs its scalar `quantize_row_q8_K_ref` here (`arch/x86/quants.c:505`), and this
is a rewrite of that function.

STATUS: proved, and all the evidence below is in. `./prove.sh` exits 0, on the texts in this folder. No goal is open, and no axiom is used.

## The claim (`specs/Lib.antt`, `IsQuantized` and `AreQuantized`)

For any number of blocks, and any finite floats. Each block, whose first element of the largest magnitude is `p`, gets:

| Always | |
|---|---|
| `d` | is finite |
| `qs` | are in [-127, 127]. So -128 is never reached, and upstream's `MIN(127, v)` never acts. |
| `bsums[j]` | is exactly the sum of `qs[16j .. 16j+16]`, over the integers, also in a block of zeros |

| If `abs p > 127/2^128` (3.7e-37), over the rationals | |
|---|---|
| Decode error | `abs(d q - x) <= c abs d` for each element, with c = 1/2 + 3/2^18 = 0.5000114 if `abs p >= 2^-119` (1.5e-36), and c = 1/2 + 9/2^18 = 0.5000343 below that, where `d` is subnormal |
| Scale | `abs(127 d + p) <= 2^-21 abs p`, and the quant of `p` is -127. This pins `d` and its sign. |
| Exact | `d` and each quant are bit for bit what upstream's operations give. **This is a refinement claim, not an error bound.** |

| If `abs p <= 127/2^128`, so also for zeros | |
|---|---|
| | `d` is +0 and all quants are 0. The decoded value is 0, off by at most 3.7e-37. |

At real sizes: `abs d` is about `abs p / 127`, so an activation is decoded to within 0.394% of the block's largest. The bound
is for each element and doesn't grow with n. It is nearly tight: fuzzing found 0.50001064 of the proved 0.50001144.

`proofs/Evidence.antt` also proves `only_one`: **for each block, at most one output meets the contract.** So a wrong output
can't meet it. What is left to trust in the spec is that its definitions say what is meant.

### Where the bound comes from

With s = fl(-127/p): `s x` is at most 127 (1 + 2^-24), and fl(s x) is within half a step there, 2^-18. The integer is within
1/2 of that. d = fl(1/s) is 1/s to within a part e = 2^-24, or 2^-22 where d is subnormal, and that is multiplied by a quant
of up to 127. So the error over `abs d` is at most (1/2 + 2^-18 + 127 e) / (1 - e). 1/2 alone is false.

## Preconditions

| In words | Why a real model meets it |
|---|---|
| `x` has exactly 256 floats for each block of `y` | Row lengths of a Q4_K_M model are multiples of 256, and upstream asserts it |
| Every float is finite | A NaN or an infinity in the activations means that the model has already broken down |

There is no condition on the size of the maximum.

## Differences from llama.cpp

1. `if max.abs() <= 127/2^128` stands for `if (!amax)`. For a nonzero block below that, a Release build of upstream gives the
   same zero quants and sums, by accident, and `d = -0` where `p > 0`. Ours is always `+0`.
2. In a block of zeros, upstream doesn't write `bsums`, and we write zeros.
3. `round_ties_even` and a saturating cast stand for `nearest_int`'s magic number. `fuzz/facts.c` finds no difference on all
   2,499,805,178 floats of size at most 4,194,303, which is all that `nearest_int` allows. Only up to 127.00001 occurs here.
   This is a test, not a proof.
4. `MIN(127, v)` is left out, since it is proved never to act.
5. A block is built on the stack, and then copied to `y`.

## Findings about upstream

- **A nonzero block whose largest magnitude is at most 127/2^128 = 0x1.fcp-122 (3.73e-37) breaks `quantize_row_q8_K_ref`.**
  `-127/max` overflows to infinity. With asserts on, `nearest_int` aborts. With `NDEBUG`, infinity and NaN happen to come out as quant 0, and `d` is
  ∓0, so the block is silently flushed to zero. The limit includes normal floats, from 1.2e-38 up. It is exact: `facts.c`
  tests each positive float. The absolute error is below 3.8e-37, so it is harmless in a real model.
- `bsums` is left as it was in a block of zeros. That matters to a caller whose buffer isn't cleared, since
  `vec_dot_q4_K_q8_K` reads `bsums`. There it is multiplied by `d = 0`, so the result is still right for finite scales.
- A NaN in `x` is ignored by the search for the maximum (`ax > amax` is false) and becomes quant 0, so NaNs are hidden. A block of only
  NaNs gives d = 0. An infinity gives `d` = ∓infinity and quants of 0, which decode to NaN.

## Commands

```
./prove.sh                    the verdict, then the proved executable, run by QEMU
fuzz/run.sh [SEED] [ROWS]     the kernel's text, compiled, against upstream's
mutants/run.py [ID]...        the mutants, into mutants/results.tsv
```

`./prove.sh` ends with

```
[prove] exit 0, 74 s, peak 1576 MiB
rattle-run --proved --build-only: exit 0
the proved executable: exit 0
```

`rattle-run --proved` without `--build-only` also proves it, but then exits 132: Docker runs the result under Rosetta, which
lacks the rounding instruction.

## Evidence

**Fuzzing.** 210,134 blocks (seed 1 with 4,000 rows, seeds 2 to 5 with 20,000) of 0 to 4 blocks a row: scales from 2^-149 to 2^127,
exact ties and their neighbours, subnormals, any bits, signed zeros, equal magnitudes of either sign, sparse blocks, the largest
at either end, and maxima around 127/2^128. No difference from upstream but those listed above, and no bound broken.

**Proved in `proofs/Evidence.antt`**, as part of the verdict:

| Lemma | Says |
|---|---|
| `any_finite_floats` | Any number of finite floats, with any signs, meets `requires` |
| `x_meets_requires`, `right_is_accepted` | A block of 127 and 255 times -1 meets it, and its right output meets the contract |
| `zeros_are_rejected`, `shifted_is_rejected` | For that block, quants of zeros, and those of an index that is one off, are refused for every `d` and `bsums` |
| `dropped_last_is_rejected`, `short_is_rejected` | So are a last quant that is left at 0, by the error bound alone, and a missing one |
| `nan_is_rejected`, `infinity_is_rejected` | For every block, `d` can't be a NaN or an infinity |
| `only_one` | At most one output for each block |

That upstream's scalar operations meet the contract is the theorem of `quantize_row` itself, since its "exact" part says that the
result is what they give, up to difference 3.

**Mutants.** 28 wrong mutants and 2 equivalent ones, and none was accepted. The control, an unmutated copy, was accepted.
Every wrong one differs from upstream on fuzzed blocks, and by `only_one` an output that differs breaks the contract. A
refusal alone doesn't show that, since the proofs follow the text: they also refuse m29 and m30, which are right (float
multiplication and the order of a sum of integers commute) and never differ. "Bounds broken" counts the fuzzer's checks
apart from exactness; it doesn't count in tiny blocks. m12 breaks no bound, so only the exact clause refuses it. Without that clause it would be
as good. Proofs were tried with `rr dev`; m16 also with `--proved`, which exits 1 and writes no executable.

| | Mutation | Proof | First goals or lemmas that fail | Fuzz, 9,962 blocks |
|---|---|---|---|---|
| m00 | none (control) | ACCEPTED |  | 0 blocks differ, 0 bounds broken |
| m01 | peak: > to < | refused (exit 1) | peak-loop-i-preserved | 7859 blocks differ, 1808424 bounds broken |
| m02 | peak: > to >=, so the last of equals | refused (exit 1) | peak-loop-i-preserved | 1250 blocks differ, 1250 bounds broken |
| m03 | peak: signed comparison | refused (exit 1) | peak-loop-i-preserved | 3316 blocks differ, 45591 bounds broken |
| m04 | peak: loses the sign | refused (exit 1) | peak-loop-i-preserved | 3316 blocks differ, 3316 bounds broken |
| m05 | peak: starts at 1 | refused (exit 1) | peak-loop-i-init | 801 blocks differ, 817 bounds broken |
| m06 | peak: last float skipped | refused (exit 1) | peak-returns-clause-largest | 19 blocks differ, 42 bounds broken |
| m07 | scale: wrong sign | refused (exit 1) | scaling | 7859 blocks differ, 7859 bounds broken |
| m08 | scale: -128 (upstream's older form) | refused (exit 1) | scaling | 7859 blocks differ, 334741 bounds broken |
| m09 | d: not inverted | refused (exit 1) | quantize_block-returns | 7859 blocks differ, 1798935 bounds broken |
| m10 | d: max / -127, one rounding fewer | refused (exit 1) | quantize_block-returns | 2102 blocks differ, 26 bounds broken |
| m11 | rounds toward zero | refused (exit 1) | parts | 7105 blocks differ, 505744 bounds broken |
| m12 | rounds ties away from zero | refused (exit 1) | parts | 757 blocks differ, 0 bounds broken |
| m13 | quants: last one dropped | refused (exit 1) | quantize_all-returns-clause-range, quantize_all-returns-clause-near, quantize_all-returns-clause-exact | 5994 blocks differ, 5992 bounds broken |
| m14 | quants: index off by one | refused (exit 1) | quantize_all-loop-i-preserved | 7859 blocks differ, 1409931 bounds broken |
| m15 | quants: divides | refused (exit 1) | not_nan_div-whole, parts | 7859 blocks differ, 2115636 bounds broken |
| m16 | sums: - for + | refused (exit 1) | sums-overflow_add-sum, sums-loop-k-preserved | 7859 blocks differ, 106470 bounds broken |
| m17 | sums: last addend skipped | refused (exit 1) | sums-loop-j-preserved | 6933 blocks differ, 94302 bounds broken |
| m18 | sums: wrong stride | refused (exit 1) | sums-loop-k-preserved | 7783 blocks differ, 97699 bounds broken |
| m19 | sums: starts at 1 | refused (exit 1) | loop-k-init | 7859 blocks differ, 125744 bounds broken |
| m20 | sums: last group dropped | refused (exit 1) | sums-returns | 6697 blocks differ, 6697 bounds broken |
| m21 | tiny test: <= to < | refused (exit 1) | scaling, quantize_block-returns-then-abs-from_bits | 343 blocks differ, 0 bounds broken |
| m22 | tiny test: only zeros, as upstream | refused (exit 1) | returns-then-abs-le0, scaling, quantize_block-returns-then-abs-from_bits | 1359 blocks differ, 0 bounds broken |
| m23 | tiny test: one float too many | refused (exit 1) | scaling, quantize_block-returns-then-abs-from_bits | 187 blocks differ, 48059 bounds broken |
| m24 | zeros: d = 1 | refused (exit 1) | quantize_block-returns-then-abs-from_bits | 2103 blocks differ, 0 bounds broken |
| m25 | always returns zeros | refused (exit 1) | returns-then-abs-ge0, scaling, quantize_block-returns-then-abs-from_bits | 7859 blocks differ, 1808424 bounds broken |
| m26 | row: first block skipped | refused (exit 1) | loop-i-init | 3999 blocks differ, 861512 bounds broken |
| m27 | row: always the first floats | refused (exit 1) | quantize_row-loop-i-preserved, quantize_row-quantize_block-y-requires-clause-finite | 5709 blocks differ, 997170 bounds broken |
| m28 | row: last block dropped | refused (exit 1) | quantize_row-returns-clause-blocks | 3999 blocks differ, 857700 bounds broken |
| m29 | v * iscale (equivalent) | refused (exit 1) | parts | 0 blocks differ, 0 bounds broken |
| m30 | sums from the end (equivalent) | refused (exit 1) | sums-loop-k-preserved | 0 blocks differ, 0 bounds broken |


## Spec holes found on the way

- The decode error alone accepts `d = 1e30` with quants of 0, since then every `x` is within `abs d / 2`. The scale clause closes it.
- The bounds alone accept ties rounded away from zero (m12). That is as good, but not llama.cpp's output. Only the exact clause refuses it.

No hole was found in the contract as it stands. Also of note: `d = max / -127` looks more accurate than upstream's `1 / iscale`, but isn't. Its rounding is
independent of the scale's, and it broke the 0.5000114 bound 26 times (m10).

## Layout

`proofs/Math.antt` (the bound, over the rationals), `Floats.antt` (each f32 operation), `Block.antt`, `Whole.antt`,
`Peak.antt`, `Loops.antt`, `Sums.antt` and `Lib.antt` (the goals). For others to copy: `Floats.closest_half`, `small_round`, `cast_whole` (a cast
of a whole float), `rounded`, `reciprocal`, `below_top`; `Loops.extend`, `write`, `write_next`, `of_take`, `of_drop`; `Sums.sum-next`.
