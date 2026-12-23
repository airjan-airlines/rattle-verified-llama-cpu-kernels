# vec_dot_q6_K_q8_K, scalar

**Proved**: `prove.sh` builds the crate with `--proved` and exits with 0, for `src`, `specs` and `proofs` as they stand.
Made from `kernels/vec_dot_q4_k`. Upstream is `ggml_vec_dot_q6_K_q8_K_generic`.

## The claim

For every pair of rows that meets the preconditions, `vec_dot` ends, doesn't overflow or index out of bounds, and
returns a finite f32 `r` with

    |r - dot| <= gamma(nb + 3) * size + nb / 2^121        gamma(k) = k / (2^24 - k)

- `nb` is the number of 256-element blocks.
- `dot` is the exact rational sum over all elements of (d * scale * (quant - 32)) * (dy * q8), each part read from the
  block's format (`specs/Lib.antt`).
- `size` is the sum over blocks of |d * dy * quants_sum|.
- `quants_sum` equals, exactly, the whole-number sum over a block of scale(i / 16) * (quant(i) - 32) * q8(i), for **every**
  content of the bytes. No step overflows an i32.

| n | blocks | factor on `size` | absolute part |
|---|---|---|---|
| 256 | 1 | 2.38e-7 | 3.8e-37 |
| 2048 | 8 | 6.56e-7 | 3.0e-36 |
| 4096 | 16 | 1.13e-6 | 6.0e-36 |
| 16,777,216 | 65536 | 3.92e-3 | 2.5e-32 |

The bound is relative to `size`, not to `dot`. When blocks cancel, it can be larger than the answer. That is so for any
float sum in this order, and for llama.cpp too.

**The worst integer sum** is -2^27 = -134,217,728: each scale -128, each quant 0 (so -32) and each q8 -128
(`largest_sum`). So 256 * 128 * 32 * 128 is reached, and it is 1/16 of an i32's range. No range of q8 is needed beyond that of an i8.

## Preconditions of `vec_dot`

| Precondition | Why a real model meets it |
|---|---|
| `x` and `y` have the same number of blocks | llama.cpp passes one `n` for both |
| At most 65536 blocks (n ≤ 16,777,216) | rows have a few thousand elements |
| Each `d` is finite and at most 2^16 in magnitude | every finite half is at most 65504 (`half_allowed`) |
| Each activation block's `d` is finite and at most 2^64 | it is max / -127, so activations up to about 127 * 2^64 pass |

Nothing is asked of quants, scales or activations' quants. There is no `bsums` here, since q6_K has no mins.

## The format, and `dequantize_q6_k`

`proofs/Half.antt` and `proofs/Q6K.antt` are copies of that kernel's specs (`copy-format.sh --check` says whether they still are).
`proofs/Format.antt` proves that

- if a struct holds the parts of 210 bytes, its 256 weights are the 256 numbers of `dequantize_q6_k`'s spec (`same_number`);
- each struct with arrays of the right lengths, scales that fit an i8 and a decoded half as its `d` is what some 210 bytes hold
  (`some_bytes`), so that isn't empty.

## Departures from `ggml_vec_dot_q6_K_q8_K_generic`

- `d` is a decoded f32, as in `vec_dot_q4_k`. The crate doesn't call `f16_to_f32`.
- One integer sum for each block, where llama.cpp keeps 8 (`aux32`) and 8 float sums. So the rounding differs. Each `aux32` is at
  most 2^24 in size, so upstream's cast to float is exact, and ours isn't always.
- Each quant is worked out where it is used, with no `aux8`. The products are i32 at once, not through i16. No FMA.
- `(float) s` is written as a one-lane SIMD cast. Rattle's `s as f32` demands |s| ≤ 2^24, and the sum can reach 2^27.
- `BlockQ8K` has no `bsums`, which upstream's kernel doesn't read either.

## Runs

`kernels/vec_dot_q6_k/prove.sh`, whose log is `build/vec_dot_q6_k/proved.log`:

```
rr q6final build/vec_dot_q6_k/proved --proved --build-only -o /out/final vec_dot_q6_k
[q6final] exit 0, 83 s, peak 1188 MiB
exit 0
the program itself, under QEMU: exit 0
```

`--build-only` is there because Docker starts the finished program outside QEMU, where it dies with an illegal instruction.
There is no `unproved`, axiom or hole. The integer part alone had its own verdict first (`build/vec_dot_q6_k/stage1.log`, exit 0).

## Tests

`fuzz/run.sh SEED ROWS` puts the text of `src/main.rt` under a driver, builds it without proofs, and compares each integer sum
with the oracle's decoder, with the oracle's kernel (where floats hold it exactly) and with `check.py`'s own reading of the bytes.
Each result is held to the proved bound around the exact rational dot product. Extremes: rows of 0 blocks, sums of -2^27, all three factors at
either end, single places, d of ±0, subnormal and 65504, dy of 0, 2^64 and -2^-149.

| Seed | Rows | Blocks | Failures | Worst error / bound |
|---|---|---|---|---|
| 1 | 2000 | 10,617 | 0 | 0.392 |
| 2 | 6000 | 31,036 | 0 | 0.493 |
| 3 | 6000 | 32,181 | 0 | 0.406 |

**llama.cpp's scalar kernel doesn't meet our bound**: its result was outside it in 258 of these 14,000 rows, and up to 6.6e-5 * `size` from
ours. Its 8 sums can be large where a block's sum is small, so its error is relative to them. In each row it met such a bound
of its own (`theirs` in `check.py`).

## Mutants

`mutants/run.py` tries each mutant with the unchanged specs and proofs (`rr dev`), and fuzzes it on 400 rows (seed 7). A failure is a row whose
result breaks the proved bound, or a block whose integer sum is wrong, so it is an input on which the mutant breaks the spec,
whatever the reason that the prover gave. "Goal" means that some term of the
unchanged proof doesn't fit the mutant's goal (m18, m21, m22 and m24 also lost names). "Names" means that the prover only met names that were gone,
and judged nothing. Neither shows by itself that a mutant is wrong: the failures do.

| ID | Mutant | Proofs | Failures in 400 rows |
|---|---|---|---|
| c00 | control, no change | accepted | 0 |
| e01 | `+` and `*` for `\|` and `<<` | refused, goal | 0 |
| e02 | d * (dy * s) for (d * dy) * s | refused, goal | 0 |
| m01 | low nibble always | refused, goal | 1479 |
| m02 | nibbles swapped | refused, names | 1644 |
| m03 | low mask 7 | refused, goal | 1723 |
| m04 | low shift 3 | refused, goal | 1486 |
| m05 | 2-bit shift 3 for run 1 | refused, goal | 1070 |
| m06 | 2-bit shifts of runs 1 and 2 swapped | refused, goal | 1136 |
| m07 | 2-bit mask 1 | refused, goal | 1644 |
| m08 | high bits joined at bit 3 | refused, goal | 1875 |
| m09 | low byte off by one | refused, goal | 1644 |
| m10 | high byte off by one | refused, goal | 1595 |
| m11 | missing - 32 | refused, goal | 2438 |
| m12 | - 31 | refused, goal | 2423 |
| m13 | scale index off by one | refused, goal | 1946 |
| m14 | unsigned scale | refused, goal | 2282 |
| m15 | unsigned activation | refused, goal | 2007 |
| m16 | activation index off by one | refused, goal | 1948 |
| m17 | last product dropped | refused, goal | 1995 |
| m18 | last block skipped | refused, goal | 352 |
| m19 | first block skipped | refused, goal | 357 |
| m20 | each block against the first activations | refused, goal | 263 |
| m21 | sums not accumulated | refused, goal | 275 |
| m22 | subtracted | refused, goal | 439 |
| m23 | returns zero | refused, goal | 436 |
| m24 | d dropped | refused, goal | 564 |
| m25 | an error of 2^-20 | refused, goal | 172 |
| m26 | wrong at one input: a sum of -2^27 gives 0 | refused, goal | 217 |

No wrong mutant was accepted, and no spec hole was found. The two that pass the fuzzer are right, though the proofs, which name the code's own terms, refuse them:

- e01 gives the same bits: `joined` in `proofs/Ints.antt` proves that the `|` is that sum.
- e02 rounds otherwise, and meets the same contract: `mutants/judge.sh` builds it with its own proof (`mutants/reordered.antt`)
  and the unchanged specs, `--proved`, exit 0.

`judge.sh` also gives m11 (missing - 32) to `--proved`, which refuses it with exit 1.

## Checks of the spec (`proofs/Evidence.antt`, proved in the same run)

- Refused, each at an input that meets `requires`: zero (`refuses_zero`), the last product dropped, the last block skipped, a missing
  - 32, an unsigned scale, the wrong sign, the wrong nibble, a wrong 2-bit shift, the next scale, and quant i + 1 for quant i.
- Refused for all inputs: a NaN and an infinity.
- Met: `accepts_exact` (the exact result), `half_allowed` with `any_weights_allowed` and `any_quants_allowed` (any finite half and any bytes),
  and `each_of_all` (rows of any length).
- The contract doesn't settle the sign of a zero, or which of the nearby floats is returned.

## Open

- Joining `d` to `f16_to_f32`, and `dy` to `quantize_row_q8_K`.
- That llama.cpp's own C code stays within a bound is tested, not proved.
- The first addition, 0 + p, is exact, so gamma(nb + 2) should hold. The proof counts it as a rounding.
