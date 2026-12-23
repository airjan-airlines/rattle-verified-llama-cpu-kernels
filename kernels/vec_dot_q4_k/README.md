# vec_dot_q4_K_q8_K, scalar

**Proved**: `prove.sh` builds the crate with `--proved` and exits with 0, for `src`, `specs` and `proofs` as they stand.

## The claim

For every pair of rows that meets the preconditions, `vec_dot` ends, doesn't overflow or index out of bounds, and
returns a finite f32 `r` with

    |r - dot| <= gamma(nb + 4) * size + (2 nb + 1) / 2^124        gamma(k) = k / (2^24 - k)

- `nb` is the number of 256-element blocks.
- `dot` is the exact rational sum over all elements of (d * scale * quant - dmin * min) * (dy * q8), each part read
  from the block's format (`specs/Lib.antt`).
- `size` is the sum over blocks of |d * dy * quants_sum| + |dmin * dy * mins_sum|.
- On the way, `quants_sum` and `mins_sum` equal their exact whole-number sums.

The bound is relative to `size`, not to `dot`: when blocks or the two terms cancel, the relative error of `r` can be large.
That holds for llama.cpp too.

| n | blocks | factor on `size` | absolute part |
|---|---|---|---|
| 256 | 1 | 2.98e-7 | 1.41e-37 |
| 2048 | 8 | 7.15e-7 | 8.0e-37 |
| 4096 | 16 | 1.19e-6 | 1.55e-36 |
| 16,777,216 | 65536 | 3.92e-3 | 6.2e-33 |

## Preconditions of `vec_dot`

| Precondition | Why a real model meets it |
|---|---|
| `x` and `y` have the same number of blocks | llama.cpp passes one `n` for both |
| At most 65536 blocks (n ≤ 16,777,216) | rows have a few thousand elements |
| Each `d` and `dmin` is finite and at most 2^16 in magnitude | every finite half is at most 65504 |
| Each activation block's `d` is finite and at most 2^64 | it is max / -127, so activations up to about 127 * 2^64 pass |
| Each `bsums[j]` is the sum of its 16 quants | `quantize_row_q8_K` writes it so |

The last one is not needed against overflow: 16 * 63 * 32768 = 33,030,144 fits an i32 for any i16 values. It is
needed for meaning, since the mins term reads `bsums` and not the quants.

## Departures from `ggml_vec_dot_q4_K_q8_K_generic`

- `d` and `dmin` are f32 that somebody has already decoded. `f16_to_f32` is another crate.
- One integer sum for each block, where llama.cpp keeps 8 (`aux32`) and 8 float sums. So the rounding differs.
- `(float) s` is written as a one-lane SIMD cast. Rattle's `s as f32` demands |s| ≤ 2^24, and the sum can reach 30,965,760.
- The products are i32 at once, not through i16. No FMA.

## Worst cases of the integer sums

- Quants: 256 * 63 * 15 * 128 = 30,965,760.
- Mins: 33,030,144 for any `bsums`, and 16 * 63 * 2048 = 2,064,384 when each is its quants' sum.

## Runs

The whole crate, `kernels/vec_dot_q4_k/prove.sh`, whose log is `build/vec_dot_q4_k/proved.log`:

```
rr q4final build/vec_dot_q4_k/proved --proved --build-only -o /out/final vec_dot_q4_k
[q4final] exit 0, 138 s, peak 1450 MiB
exit 0
the program itself, under QEMU: exit 0
```

`--build-only` is there because Docker starts the finished program outside QEMU, where it dies with an illegal
instruction (exit 132). So the script then runs it under `qemu-x86_64`.

## Fuzzing

`fuzz/run.sh SEED CASES` compiles the kernel's own text without proofs and compares, for every block and row:

- the two integer sums, with the decoder in the oracle, the oracle's kernel, and a third decoding in `check.py`. They must be equal;
- the result with the exact dot product in rational arithmetic, within the proved bound;
- the result with the oracle, within both error bounds together. The oracle's own bound is ours on paper, not proved.

Rows have 0 to 16 blocks. The cases have all-255 weights against all -128 quants, zero blocks, d and dmin that are 0, -0,
subnormal, the largest half and negative, and activation scales from 2^-149 to 2^64.

| Seed | Rows | Blocks | Failures | Worst error / proved bound |
|---|---|---|---|---|
| 2 | 1500 | 8401 | 0 | 0.443 |
| 3 | 6000 | 32063 | 0 | 0.404 |
| 4 | 6000 | 31252 | 0 | 0.469 |

The largest |ours - oracle| / `size` was 2.0e-5, which is above our own factor. llama.cpp's 8 partial sums can
cancel within a block, so its error goes by a larger size than ours. In that case, one block, those sums were 940 times
larger than `size`, and the error was 1.75e-32 for ours and 4.67e-30 for llama.cpp's.

## Mutants

`mutants/run.py [ID...]` tries the proofs with `rr dev` and fuzzes 400 rows (2141 blocks). "Worst" is the largest error over the
proved bound: above 1, some input that meets the preconditions breaks the contract.

| Mutant | Proofs | Fuzz failures | Worst | Verdict |
|---|---|---|---|---|
| control | accepted | 0 | 0.301 | unmutated |
| low_nibble_high | refused | 1464 | 1.11e+08 | wrong, and refused |
| nibbles_swapped_place | refused | 1464 | 7.07e+07 | wrong, and refused |
| nibble_shift_3 | refused | 2100 | 1.12e+08 | wrong, and refused |
| nibble_mask_7 | refused | 2093 | 6.64e+07 | wrong, and refused |
| scale_mask_1f | refused | 1991 | 2.52e+07 | wrong, and refused |
| min_top_bits_shift | refused | 1628 | 7e+06 | wrong, and refused |
| scales_and_mins_top_swapped | refused | 1679 | 6.78e+07 | wrong, and refused |
| scale_index_off_by_one | refused | 1687 | 4.33e+07 | wrong, and refused |
| min_index_mod | refused | 1655 | 1.79e+08 | wrong, and refused |
| last_quant_dropped | refused | 1949 | 6.44e+06 | wrong, and refused |
| last_bsum_dropped | refused | 1999 | 3.46e+07 | wrong, and refused |
| first_quant_twice | refused | 1691 | 2.45e+08 | wrong, and refused |
| mins_dropped | refused | 328 | 3.36e+06 | wrong, and refused |
| mins_added | refused | 332 | 6.71e+06 | wrong, and refused |
| last_block_skipped | refused | 248 | 3.36e+06 | wrong, and refused |
| first_block_skipped | refused | 302 | 3.36e+06 | wrong, and refused |
| same_activations | refused | 350 | 1.59e+13 | wrong, and refused |
| returns_zero | refused | 491 | 3.36e+06 | wrong, and refused |
| returns_sums_only | refused | 328 | 3.36e+06 | wrong, and refused |
| d_for_dmin | refused | 488 | 1.05e+07 | wrong, and refused |
| scale_dropped | refused | 541 | 1.33e+13 | wrong, and refused |
| sum_order | refused | 0 | 0.301 | legitimate: with `reordered.antt` and the proof pointed at it, `dev` exits with 0 |
| product_order | refused | 0 | 0.262 | legitimate by paper argument and fuzz, not proved |

A refusal alone only shows that this proof script no longer fits. The "worst" column shows that the mutant is wrong.
No wrong mutant was accepted, so no spec hole was found this way. `last_block_skipped` was also refused by a `--proved` run
(exit 1, `build/vec_dot_q4_k/broken.log`).

## What the contract refuses, and that it can be met

All in `proofs/Evidence.antt`, and checked by the same `--proved` run. The input is one block with every scale, min and quant
at its largest, d = dmin = 1, and activations of 1. The right answer is 225792.

- Refused: `refuses_zero`, `refuses_last_quant_dropped`, `refuses_no_mins`, `refuses_mins_added`; `refuses_nan` and
  `refuses_infinity` for all rows; `refuses_last_block_skipped` on two blocks; `refuses_off_by_one` on another block.
- Met: `accepts_exact` (225792 passes), `full_allowed`, `ones_allowed`, `loud_allowed` and `lowest_allowed` (preconditions).
- Families: `half_allowed` (every finite decoded half), `any_quants_allowed` with `sums_fit` (any 256 quants, with
  `sums_of` them as `bsums`, which fit an i16), `each_of_all` (rows of any length).

## Lemmas to reuse (names and statements are stable)

| File | Names |
|---|---|
| `Ints.antt` | `sum_next`, `sum_bounded`, `magnitude-add`, `magnitude_product`, `is_get_or`, `is_get_orℤ`, `word_read`, `word_written`, `by_eight`, `below_byte` |
| `Real.antt` | `product_is` (d * dy * s with its error), `State` with `started`, `added`, `subtracted`, `finished` (a float sum of n products), `int_near` (private), `rounded_near` |
| `Dots.antt` | `row-snoc`, `row-next`, `total-append`, `total-groups`, `total-scale`, `sum-ext`, `dot_split`, `size_split` |
| `Rows.antt` | `begun`, `quants_next`, `mins_next`, `ended`, `not_nan` |
| `Evidence.antt` | `half_allowed`, `sums_of`, `any_quants_allowed`, `each_of_all`, `by_sixteen`, `too_far` (private) |

`State` allows whole numbers up to 33,030,144 in magnitude, and scales up to 2^16 and 2^64.

## Open

- `d` and `dmin` are inputs here. Joining them to `f16_to_f32` is still to be done, as is joining `bsums` to `quantize_row_q8_K`.
- That llama.cpp's own C code stays within its bound is tested, not proved.
- `product_order` has no proof.
