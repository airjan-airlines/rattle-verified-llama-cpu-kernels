# rms_norm

Rattle versions of the row loop of llama.cpp's `ggml_compute_forward_rms_norm_f32` (`ggml/src/ggml-cpu/ops.cpp`), plain, in place
and fused with a multiplication.

## Status

Proved: `kernels/rms_norm/prove.sh` exits with 0 on this text. No goal is open, and no axiom, `unproved` or `proved = False` is
used. Rattle's own trusted base applies (its compiler, the x86-64 and Linux models).

## What is proved

Write R = (Σ x[j]²)/n + eps and N(x[i]) = x[i] / √R, exactly, over the real numbers (`reals.Analysis.Sqrt`'s root). Every function
terminates and doesn't panic. y has x's length, each y[i] is finite, and:

| Function | Steps | Bound on \|y[i] - N(x[i])\| | Precondition |
|---|---|---|---|
| `rms_norm(y, x, eps)` | f64, one rounding to f32 at the end | (2^-24 + (n+10)·2^-54)·\|N\| + 2^-150 + 2^-700 | `Row` |
| `rms_norm_f32(y, x, eps)` | upstream's own, in its order | (4.5·2^-24 + 2^-40 + n·2^-54)·\|N\| + 2^-150 | `RowF32` |
| `rms_norm_in_place_f32(y, eps)` | the same, x being y's old content | the same | `RowF32` |
| `rms_norm_mul_f32(y, x, w, eps)` | upstream's fused `x*scale*w` | for N(x[i])·w[i]: (5.5·2^-24 + 2^-40 + 2^-44 + n·2^-54)·\|N·w\| + (2^-150 + 2^-174)·\|w\| + 2^-150 | `RowF32`, `Weights` |

The relative part in numbers:

| n | `rms_norm` | `_f32` | `_mul_f32` |
|---|---|---|---|
| 2048 | 5.960476e-8 | 2.682220e-7 | 3.278267e-7 |
| 4096 | 5.960488e-8 | 2.682221e-7 | 3.278268e-7 |
| 65536 | 5.960829e-8 | 2.682255e-7 | 3.278302e-7 |
| 1048576 | 5.966286e-8 | 2.682801e-7 | 3.278848e-7 |

One rounding costs 2^-24 = 5.960464e-8 and 2^-150 = 7.0e-46, so no f32 result can do much better than `rms_norm`. The bounds
at 4096 and 2^20 are lemmas too (`bound_4096`, `bound_longest`).

This says that each element is close to the exact normal of the row it was given. It doesn't say that a model's output is.

## Preconditions

| | `Row` (`rms_norm`) | `RowF32` (the others) | Why a model meets it |
|---|---|---|---|
| Length | 1 to 2^20 | the same | A row is the embedding, or a head of it: a few thousand |
| Entries | finite | finite, \|x\| ≤ 2^63 = 9.2e18 | Activations are nowhere near 1e18. Not checked at run time |
| eps | finite, ≥ 0 | 0 to 2^126 | Llama's is 1e-5 or 1e-6. Upstream asserts eps ≥ 0 |
| R | above 0 | at least 2^-100 = 7.9e-31 | Holds of every row, zeros included, once eps ≥ 2^-100 (`any_row_f32`) |
| Weights | | finite, \|w\| ≤ 2^100 | They are constants of the model, near 1 |

y, x and w have one length. By the types, y overlaps neither x nor w. ggml may alias y and x, which is what the in-place function
is for. Aliasing in the fused loop isn't covered.

eps = 0 is covered for a row that isn't all 0 (`no_eps`). For an all-zero row with eps = 0 both upstream and this code compute
0·(1/0), a NaN. It is outside both preconditions.

## Findings about upstream

Upstream squares in f32 before it widens, so its result is far off where the squares leave f32's range. The fuzz run had
449 rows that `Row` admits and `RowF32` doesn't:

- \|x\| above about 1.8e19: the square is ∞, the scale 0, and **every output is 0**, where the right answers are around 1.
- eps = 0 and all \|x\| below about 1e-23: the squares lose their digits or vanish. The scale is then wrong or ∞.

Upstream gave all zeros in 299 of these rows (with an exact answer above 0.01), and an infinity or NaN in 5 (seed 1).
Another seed also gave a row that was finite and off by over 1%. No trained model should get there. `rms_norm` is within its bound on all of them.
In range, upstream's steps cost up to 2.86·2^-24 as measured, against 1.00·2^-24 for `rms_norm`.

## Where it departs from llama.cpp

- `rms_norm` is another formula than upstream's: f64 inside. The other three do upstream's operations in upstream's order. Their
  outputs had upstream's bits at all elements compared (NaNs counted as equal), against `fuzz/upstream.c`, a copy of its scalar loops
  built with `-ffp-contract=off`. That is a measurement. The theorem is the bound.
- Upstream's `ggml_vec_scale_f32` uses SIMD. A lane's product is the same f32 operation, but the SIMD code was neither run nor modelled.
- One row at a time. The loops over the other dimensions, threads and strides aren't here.
- No SIMD. Speed wasn't measured.

## Commands

```
$ kernels/rms_norm/prove.sh     # rr rms_norm kernels --proved --threads 4 --build-only -o /out/rms_norm.proved rms_norm, then the program
/root/.cache/rattleup/rms_norm-9c7ffd0f2f97005e/rms_norm.bin
[rms_norm] exit 0, 28 s, peak 1210 MiB
[rms_norm] the program: exit 0
$ kernels/rms_norm/fuzz/run.sh 1 150
rows: {'in Row': 1892, 'in RowF32': 1443, 'in neither': 1}
elements: {'compared with upstream': 14264091, 'rms_norm': 4754692, 'at 400 bits': 18566, 'f32': 4687921, 'in_place': 4687921, 'mul': 4687921}
bitwise differences from upstream's C: 0
finding: {'rows in Row outside RowF32': 449, '... where upstream gives all zeros, and an answer is above 0.01': 299, '... where upstream gives inf or NaN': 5}
rms_norm: largest error 0.9997851 of the bound (n=277, x=-6.57879e-27); largest relative error 0.99931738 x 2^-24
f32: largest error 0.99978197 of the bound (n=277, x=-6.57879e-27); largest relative error 2.863616 x 2^-24
in_place: largest error 0.99978197 of the bound (n=277, x=-6.57879e-27); largest relative error 2.863616 x 2^-24
mul: largest error 0.99972927 of the bound (n=43, x=-1.33939); largest relative error 12085.141 x 2^-24
ALL CLAUSES HOLD
$ python3 kernels/rms_norm/mutants/run.py
```

`check.sh MODULE` (native, seconds) and `dev.sh` are for working on it. Neither gives a verdict.

## Fuzzing

`fuzz/run.sh SEED ROWS` compiles the kernels' own text, without proofs, and tests finiteness and the bounds. Rows: lengths 1 to 70, random
ones to 299, 2048, 4096, 65536 and 2^20; zero rows; model-like; magnitudes mixed from 2^-149 to 2^63; tiny; huge; one element that
dominates; random bits; eps = 0. Errors are screened in f64. The three worst elements of each row and function, and those over 0.999 of the
bound, are done again with mpmath at 400 bits. For rows over 300 long, the sum of squares there is `math.fsum`'s, correctly rounded to f64.

| | Proved relative bound, n = 4096 | Largest relative error seen | Largest share of the full bound |
|---|---|---|---|
| `rms_norm` | 5.960488e-8 = 1.000004·2^-24 | 0.99932·2^-24 | 0.9998 |
| `f32` | 4.50002·2^-24 | 2.86362·2^-24 | 0.9998 |
| `in_place` | 4.50002·2^-24 | 2.86362·2^-24 | 0.9998 |
| `mul` | 5.50002·2^-24 (+ the absolute part) | 12085.14100·2^-24 | 0.9997 |

The share comes near 1 where the result is subnormal and 2^-150 is the whole bound. The fused kernel's large relative errors
are at subnormal products or subnormal x·scale, which the absolute part covers.

## Evidence that the contracts are neither weak nor empty (`proofs/Evidence.antt`, checked by `--proved`)

The concrete row is [1, 7] with eps = 11: R = 36, and the answers are 1/6 and 7/6.

| Theorem | Says |
|---|---|
| `any_row`, `any_row_f32`, `no_eps` | Whole families meet `requires`: 1 to 2^20 finite numbers of any signs, zero rows included, eps > 0 (for f32 \|x\| ≤ 2^63, 2^-100 ≤ eps ≤ 2^126) |
| `met`, `met_f32`, `met_weights` | So does the concrete row |
| `only_right`, `only_right_f32` | Any accepted output of that row has 2 entries, within 2^-20 of 1/6 and 7/6 |
| `right_accepted` | The f32 nearest to 1/6 and 7/6 meet `rms_norm`'s `ensures` |
| `zeros_refused`, `nan_refused`, `infinity_refused` | All zeros, a NaN and an infinity are refused |
| `last_dropped_refused`, `last_not_written_refused` | So is a missing last element, or one left at 0 |
| `next_index_refused`, `index_before_refused` | So are off-by-one indices |
| `argument_refused`, `negated_refused` | So are y = x and the wrong sign |
| `no_eps_refused`, `no_root_refused`, `no_mean_refused` | So are the results without eps, without the root, and with the sum in place of the mean |
| `weight_dropped_refused`, `weighted_zeros_refused`, `weighted_nan_refused`, `weighted_short_refused` | The same for the fused contract |

Each refusal but the weighted ones is for both `EachNormal` and `EachNormalF32`. That the code itself meets `ensures` is the main
theorem, so the contract can be met at every input that `requires` admits.

## Mutants

`mutants/run.py` tries the unchanged proofs on each changed text, and fuzzes that text against the specs. "refused" alone shows only
that these proofs don't fit. "BROKEN" shows that the specs exclude the mutant.

| Mutant | Proofs | Specs in the fuzz run |
|---|---|---|
| `control` | PROVED | holds |
| `missing_eps` | refused | BROKEN |
| `minus_eps` | refused | BROKEN |
| `missing_sqrt` | refused | BROKEN |
| `sum_for_mean` | refused | BROKEN |
| `n_plus_one` | refused | BROKEN |
| `n_minus_one` | refused | BROKEN |
| `not_inverted` | refused | BROKEN |
| `sum_of_values` | refused | BROKEN |
| `square_plus` | refused | BROKEN |
| `sum_minus` | refused | BROKEN |
| `sum_overwritten` | refused | BROKEN |
| `sum_starts_at_1` | refused | BROKEN |
| `sum_last_dropped` | refused | BROKEN |
| `sum_first_dropped` | refused | BROKEN |
| `output_last_dropped` | refused | BROKEN |
| `output_index_0` | refused | BROKEN |
| `returns_x` | refused | BROKEN |
| `returns_zero` | refused | BROKEN |
| `negated` | refused | BROKEN |
| `divided` | refused | BROKEN |
| `f32_missing_eps` | refused | BROKEN |
| `f32_missing_sqrt` | refused | BROKEN |
| `f32_sum_for_mean` | refused | BROKEN |
| `f32_n_plus_one` | refused | BROKEN |
| `f32_sum_last_dropped` | refused | BROKEN |
| `f32_square_times_x0` | refused | BROKEN |
| `f32_output_last_dropped` | refused | BROKEN |
| `f32_returns_x` | refused | BROKEN |
| `in_place_last_dropped` | refused | BROKEN |
| `in_place_twice` | refused | BROKEN |
| `mul_weight_dropped` | refused | BROKEN |
| `mul_weight_added` | refused | BROKEN |
| `mul_weight_index_0` | refused | BROKEN |
| `mul_last_dropped` | refused | BROKEN |
| `mul_returns_zero` | refused | BROKEN |
| `same_sum_order` | refused | holds |
| `same_product_order` | refused | holds |
| `within_f64_as_f32_steps` | refused | holds, not upstream's bits |

All 35 wrong mutants are refused and break the specs in the run, so no spec hole was found. Three others are right: two swap the operands of
a commutative operation, and `within_f64_as_f32_steps` takes the f64 scale rounded to f32 in `rms_norm_f32`, which stays within the bound
without having upstream's bits. The proofs refuse those too, since they follow the text. So the bound doesn't fix the bits, as intended.

## Not covered

- What happens outside the preconditions, which Rattle only stops proved callers from reaching.
- The sign of a zero result. The exact answer is 0 for x = ±0, and both zeros are within the bound.
- Whether 4.5 can be lowered: the largest seen is 2.86.
