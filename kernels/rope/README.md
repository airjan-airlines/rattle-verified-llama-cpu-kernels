# rope

Rattle version of llama.cpp's rotary position embedding as Llama uses it: `ggml_rope_cache_init`, `rope_yarn` and
`rotate_pairs` (`ggml/src/ggml-cpu/ops.cpp`, lines 6348 to 6470).

## Status

Proved: `kernels/rope/prove.sh` exits with 0 on this text. No goal is open, and no axiom, `unproved` or `proved = False` is
used. Rattle's own trusted base applies (its compiler, the x86-64 and Linux models), and the definitions of Cos and Sin in `reals`.

## What is proved

p is the position, f a pair's frequency (an f64 input), and θ = p · f the product of the two as real numbers, with no
rounding. Cos and Sin are the real functions of `reals.Analysis.Trig`. Every function terminates and doesn't panic.

| Function | For | Claim |
|---|---|---|
| `rotate_pair(x0, x1, c, s)` | any floats | y0 is IEEE 754's x0·c - x1·s and y1 its x0·s + x1·c, each operation rounded to f32 (`Computed`). This settles both outputs, but for which NaN |
| | finite x with \|x0\| + \|x1\| ≤ 2^127, and \|c\|, \|s\| ≤ 1 | y is finite, and each is within (2^-23 + 2^-48)·(\|a\| + \|b\|) + 2^-148 of the exact a ± b, where a and b are its two exact products (`RotatesNear`) |
| `table_pair(p, f)` | any i32 p, finite f with \|f\| ≤ 2^900 | c and s are finite and at most 1 in size. \|c - Cos θ\| ≤ (2^-24 + 2^-50)·\|Cos θ\| + (2^-53 + 2^-76)·\|θ\| + 2^-149, and the same for s and Sin θ |
| `fill_table`, `rotate`, `rotate_in_place` | any even length | the above for every pair k, at 2k and 2k + 1 |
| `rope`, `rope_in_place` | both conditions | y0 is within E of x0·Cos θ - x1·Sin θ, and y1 of x0·Sin θ + x1·Cos θ, with E = (3·2^-24 + 2^-46)·(\|a\| + \|b\|) + ((2^-53 + 2^-74)·\|θ\| + 2^-148)·(\|x0\| + \|x1\|) + 2^-148, for a and b the exact products |

`Computed` is a refinement claim. The others are error bounds against real numbers.

**In numbers** (`table_at_real_sizes`, `rope_at_real_sizes`, proved). For |θ| ≤ 131072, so for each position up to 131072 and
frequency up to 1:

- a table entry is within 2^-24 + 2^-35 = 5.96e-8,
- an output is within (3·2^-24 + 2^-35)·(|x0| + |x1|) + 2^-148, which is 1.79e-7 of |x0| + |x1|.

These are per pair, so the same for each dimension. **Norm** (`rope_keeps_norm`): y0² + y1² is x0² + x1² to within
2^-19 of itself, and 2^-140.

This says that each kernel is close to the exact rotation. It doesn't say that a model's output is.

## Preconditions

- Lengths: `x`, `y` and the table have one length, twice the number of frequencies (for `rotate` alone: any even length).
  Upstream asserts that `n_dims` is even, and its cache has room for `ne0`.
- `requires` asks nothing of the values. The numerical clauses have premises:
  - |x0| + |x1| ≤ 2^127. It rules out overflow in the sum. f32 ends at 2^128, and queries and keys are nowhere near that size (not measured here). `usual_inputs`: any
    two of at most 2^126 meet it.
  - |f| ≤ 2^900 and finite. A Llama frequency is `base^(-2k/n) / factor`, from 0 to 1 (`usual_frequency`).
  - |c|, |s| ≤ 1, only for `rotate` with a table from elsewhere. `fill_table` proves it of its own.
- The position is any i32, negative ones included, as in a KV shift.

## What of upstream this covers

- **Adjacent pairs**: `LLM_ARCH_LLAMA` gives `LLAMA_ROPE_TYPE_NORM` (`src/llama-model.cpp`, line 3463 on), and so `rotate_pairs(n_dims, 1, .., 1)`.
- **Forward only**: `sin_sign` = 1.
- **`ext_factor` 0, `attn_factor` 1**, the defaults (`get_yarn_attn_factor` changes nothing at `ext_factor` 0): `yarn_ext_factor` is 0 unless the scaling type is YaRN, or the user or the file sets it
  (`src/llama-context.cpp`, lines 212 and 312), and `yarn_attn_factor` and `rope_attn_factor` are 1 unless set
  (`src/llama-hparams.h`). A model with YaRN scaling isn't covered.
- **All dimensions rotated** (`n_dims` = `ne0`, `n_offs` = 0), as with Llama's `n_rot` = head size. Upstream's copy of the other channels is left out.
- **`freq_factors`** (Llama 3.x) and `freq_scale` aren't separate inputs. The caller folds them into f: f_k = freq_scale · base^(-2k/n) / factor_k.
  **Working out f_k itself isn't proved**: the claim starts at the f that is given.
- f32 rows. Upstream's f16 and bf16 variants, threads and the loops over heads are left out.

## Where it departs from llama.cpp

- **The angle.** Upstream keeps θ in f32 and gets each next one by `theta *= theta_scale`, so its error grows with k and p.
  Here θ is `p * f` in f64, then `sin_cos` in f64, then one rounding to f32. **So this proves a better table than upstream's, and
  says nothing of upstream's.** Upstream's would break this contract. Measured against Cos and Sin of the true angle p · base^(-2k/n)
  (`fuzz/upstream_error.py`, some 300 positions up to each limit, with macOS's `cosf`, not glibc's; this kernel's formula transcribed to numpy):

| Dimension, base | Positions up to | Upstream's worst error | This kernel's |
|---|---|---|---|
| 64, 10000 | 8192 | 3.9e-4 | 2^-25 = 3.0e-8 |
| 64, 500000 | 131072 | 6.7e-3 | 2^-25 |
| 128, 10000 | 131072 | **1.9e-2** | 2^-25 |
| 128, 500000 | 131072 | 9.4e-3 | 2^-25 |

  Whether that matters for a model's output wasn't measured.
- **The rotation** gives upstream's bits for the same table, in the scalar loop with no FMA (fuzzed). GCC may contract upstream's
  `x0*c - x1*s` into an FMA, and then bits differ. The numerical bound allows for either, but `Computed` doesn't.

## Commands

```
$ kernels/rope/prove.sh          # rr rope kernels --proved --threads 4 --build-only -o /out/rope.proved rope, then the program
[rope] exit 0, 37 s, peak 1826 MiB
[rope] the program: exit 0
$ kernels/rope/fuzz/run.sh 20261222 3000
$ python3 -I kernels/rope/fuzz/upstream_error.py build/rope/upstream.dylib
$ python3 kernels/rope/mutants/run.py; python3 kernels/rope/mutants/table.py
```

## Fuzzing

`fuzz/run.sh SEED CASES` compiles the kernels' own text without proofs. It compares bits with upstream's loops (`fuzz/upstream.c`), for
`rotate` with any table of any bits, `rotate_in_place`, `rope` and `rope_in_place`, and tests the bounds with Cos and Sin from
mpmath at 400 bits. Cases: dimension 64 and 128 with bases 10000 and 500000, with and without Llama 3.1's factors, at positions 0 to 131072;
other even lengths from 0 to 78; positions at the ends of i32; frequencies of 0, ±2^-1074, 2^899, -2^900; inputs at 2^126; and any bits.

```
3000 cases, 121786 pairs, 91664 of them with a position up to 131072, a frequency up to 1 and usual inputs
those, table:  worst error 2^-25.000 absolute
those, rope:   worst error 2^-22.840 of the pair's length |x|
largest part of the proved bound that was reached: table 0.9946, rope 0.9064, rotate 0.9416
ALL CLAUSES HOLD
```

| | Proved bound | Largest seen, in the cases above with usual inputs |
|---|---|---|
| Table entry, \|θ\| ≤ 131072 | 2^-24 + 2^-35 | 2^-25.000 |
| Output of `rope`, of the pair's length \|x\| | 3·2^-24 = 2^-22.42, by the main term, since \|a\| + \|b\| ≤ \|x\| (that step isn't proved here) | 2^-22.840 |

"Largest part of the bound" is over all cases, extremes included: at most 0.995 for the table, 0.906 for `rope` and 0.942 for the
rotation alone. The bounds aren't loose.

On purpose, two texts were broken and refused by `--proved` with exit 1: `rotate_in_place` storing y0 twice, and a false lemma
(a table error of 2^-25) at the end of `Evidence.antt`.

## Evidence that the contract is neither weak nor empty (`proofs/Evidence.antt`, checked by `--proved`)

At p = 1, f = 1 and (x0, x1) = (1, 0), the truth is (Cos 1, Sin 1) = (0.540, 0.841).

| Theorem | Says |
|---|---|
| `rope_at_one`, `table_at_one` | Every accepted result there is in [0.49, 0.55] and at least 0.83 |
| `refuses_zero_first`, `refuses_zero_second`, `refuses_zeros`, `table_refuses_zero` | 0 is refused in either place, and so is a row of zeros |
| `refuses_nan`, `refuses_not_finite` | A NaN or an infinity is refused at every input that meets the premises |
| `refuses_swapped`, `table_refuses_swapped` | Good results in the wrong order, as from swapped sine and cosine |
| `refuses_backward` | A second output of at most 0, as from a sine of the wrong sign |
| `refuses_shorter`, `refuses_unwritten_pair`, `refuses_unrotated_pair`, `table_refuses_unfilled` | A last pair that is dropped, or left at 0, or not rotated in place |
| `refuses_shifted` | Good results one element on |
| `computed_decides` | `Computed` allows one result only, but for which NaN |
| `has_rows` | Any list of frequencies, any floats, has a row of a length that meets `requires` |
| `usual_frequency`, `usual_inputs` | Any \|f\| ≤ 1, and any inputs up to 2^126 of any signs, meet the premises |

That the code meets `ensures` at every input is the main theorem, so the contract can be met.

## Mutants

29 texts: the control and 28 mutants (`mutants/run.py`; first error and first failure of each in `mutants/results.tsv`). The proofs stay as they are.
"Where" says whether `dev` refused at a goal, or only because a name that the proofs use is gone, which judges nothing. The last column has the
clauses that the mutant's own outputs break in the fuzzer (seed 7, 160 cases), so that is what shows it wrong. For the in-place mutants
it compares with the right rotation's bits.

| Mutant | Proofs | Where | Clauses broken by its outputs |
|---|---|---|---|
| control | PROVED | - | none |
| sine_sign | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| backward | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| sin_cos_swapped | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| first_from_second | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| x1_dropped | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| outputs_swapped | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| zeros | refused | names | `Computed`, `RopePair`, `RotatesNear` |
| products_turned | refused | a goal | none |
| sum_turned | refused | a goal | none |
| table_swapped | refused | a goal | `TablePair`, `RopePair` |
| table_sine_negated | refused | a goal | `TablePair`, `RopePair` |
| table_constant | refused | a goal | `TablePair`, `RopePair` |
| angle_sum | refused | a goal | `TablePair`, `RopePair` |
| angle_in_f32 | refused | a goal | `TablePair`, `RopePair`, `IsUnit` |
| fill_last_dropped | refused | a goal | `TablePair`, `RopePair`, `IsUnit` |
| fill_first_frequency | refused | a goal | `TablePair`, `RopePair` |
| fill_stored_swapped | refused | a goal | `TablePair`, `RopePair` |
| rotate_last_dropped | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| rotate_first_dropped | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| rotate_wrong_pair | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| rotate_first_angle | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| rotate_neox_pairs | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |
| place_overwritten | refused | a goal | `Computed` |
| place_last_dropped | refused | a goal | `Computed` |
| place_next_pair | refused | a goal | `Computed` |
| rope_table_unfilled | refused | a goal | `Computed`, `RopePair` |
| rope_twice | refused | a goal | `Computed` |
| zeros_named | refused | a goal | `Computed`, `RopePair`, `RotatesNear` |

- **No mutant is accepted, so no spec hole was found.** 26 are wrong and break a clause.
- `products_turned` and `sum_turned` are **equivalent**: c·x0 for x0·c, and a turned sum. No clause breaks. The proofs refuse them only
  because `Computed` is written in the code's order, and commutativity isn't used.
- `zeros` is refused for names only. `zeros_named` keeps the names and is refused at a goal, and the lemma `refuses_zeros` covers it too.
- `angle_in_f32` rounds the angle to f32 first, a step towards upstream's way. The contract refuses it.

## Not covered

- The sign of a zero, and which NaN comes out, are not stated for `rope`. `rotated` with `Computed` settles the sign.
- Frequencies (see above), YaRN, other pair layouts, the backward direction, f16 and bf16.
- For `rope`, an input out of the premises (a NaN, an infinity, above 2^127) has only `Computed` with the table, which is an output too.

## For the other kernels

- `proofs/Pairs.antt`: a loop that writes two elements a turn, in another slice or in place (`Untouched`). `turned` in `proofs/Lib.antt`
  moves a fact from the elements that the code read to any that stand at those indices.
- `proofs/Reals.antt`: `rotated_off` (two rounded products and their rounded sum), `product_off`, `size_near`.
- `proofs/Angle.antt`: `near_off` (core's `Near64` to an inequality between reals), `cast_unit` (|x| ≤ 1 stays so in f32), `position_size`.
- `proofs/Evidence.antt`: `square_nonneg`, which `lin` doesn't know.

Lessons:

- **`cos_bounded` and `sin_bounded`** (`Rattle.core.specs.Lemmas.Numbers.Elementary.OfAngles`) give |result| ≤ 1 and finite from the clause of
  core's `sin` and `cos`. `reals.Analysis.Trig` has `cos_lipschitz`, `pythagoras`, `cos_lower` and more.
- An i32 fits f64 exactly, so p · f has one rounding, and an error in the angle passes on unchanged (Lipschitz).
- Do the algebra first, as lemmas over plain real variables with sizes as extra variables. `lin` then did each at the first try, products of three
  variables included. If it says `NotByTheseFacts`, a fact is missing, such as `n * n` not being negative.
- Modules that use `Rattle.core.specs.Lemmas.Unsafe.Elements` can be checked natively if `Each` is stubbed in the copy of core (`check.sh`
  uses `build/rope/native`).
- `lin (h.0 ✕ k.0 ..)` proves bounds of products over the rationals too, with `RattleFloats.Solve.Rat`.
