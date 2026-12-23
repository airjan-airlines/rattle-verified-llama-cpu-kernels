# mul_row: one element of llama.cpp's `mul_mat`, from the bytes of a GGUF row and f32 activations

**Proved**: `./prove.sh` builds the crate with `--proved` and exits with 0, for `src`, `specs` and `proofs` as they stand.
Everything else here (fuzzing, mutants) is testing, and is marked so.

## The claim

`dot_q4_k(w, x, weights, quants)` takes a row of q4_K weights as raw bytes (144 for each 256 numbers) and as many f32s.
`dot_q6_k` does the same for q6_K (210 bytes). Each reads the blocks, decodes their halves, quantizes `x` to q8_K and
calls the dot product kernel. `weights` and `quants` are scratch, one item per block, and their old contents don't matter.

For all inputs that meet the preconditions, each ends, doesn't overflow or index out of bounds, and returns a finite f32 `r` with

    |r - sum of W(i) x(i)| <= Q + R

    Q = sum of |W(i)| * slip(i)                                          what 8-bit activations lose
    R = gamma(nb + k) * sum of mass(i) * (|x(i)| + slip(i)) + under(nb)   what the float operations lose

    slip(i) = peak / 254 * (1 + 2^-13) + 127 / 2^128        peak: the largest |x| in the block of i
    gamma(m) = m / (2^24 - m)                               nb: the number of blocks

- `W(i)` is the exact rational that the bytes stand for, by the spec of `dequantize_q4_k` / `dequantize_q6_k` (`Format4.exact`,
  `Format6.exact`), and `x(i)` is the original f32. Neither is a decoded or rounded value.
- q4_K: k = 4, under = (2 nb + 1) / 2^124, and mass = |d scale quant| + |dmin min|, since W is their difference.
  q6_K: k = 3, under = nb / 2^121, and mass = |W|.
- `slip` is half a quantization step (peak / 127), plus 2^-13 of it for the rounding of the scale, plus 3.8e-37
  for blocks so small that they become zeros.

Three more postconditions say more. Two give the first stage: `quants` holds the q8_K form of `x` (`quantize_q8_k`'s own contract), and `r` is within
gamma(nb + k) * sum of mass(i) |a(i)| + under(nb) of the exact dot product with the quantized activations a(i). That part has no Q.

The last, `sharp`, is the tightest. `weights` holds exactly the row's blocks, and `r` is within the dot kernel's own bound for them and `quants`:
gamma(nb + k) * (the sum over the blocks of |the block's sum|) + under(nb), where q4_K takes the sum of d * scale * quant and that of dmin * min apart. It takes
sizes after the terms of a block cancel, and the clauses above take them before.

**Read the four together.** `near` is the one about the original activations, and alone it lets a result be off by about 0.4% of peak * sum |W|. With a
result 1 part in 100,000 too large, no row in the tests left it, and `near_quantized` caught it. Where the terms inside a block cancel, even those two allow the
wrong sign, and `sharp` doesn't. Across blocks, terms can still cancel, and then even `sharp` says little about the relative error.

### How large that is

**Q is nearly all of it, and it is inherent in the format**: 8 bits for each activation lose up to 0.39% of the block's largest one
(1/254), whatever code does the sum. R's factor is 1.2e-6 for n = 4096. It is a worst case, reached only
if each loss has the sign of its weight. The fuzzer builds such rows and reaches 0.998 of the bound, so it can hardly be made smaller.

Rows whose terms cancel get a bound that says little about the *relative* error. For 4096 weights and activations drawn at random from
bell curves (sd 1, independent; a simulation, not a proof), sum |W x| is 2600, the dot product is about 65, Q is 39, R is 0.02 for q4_K (0.003 for q6_K, whose masses are smaller),
and the real loss is about 0.4. So Q is 1.5% of sum |W x|, but more than half of a typical such dot product, and 90 times the usual loss.

For up to 4096 numbers with each |x| <= P, `Evidence.at_4096_q4` and `at_4096_q6` prove the simpler
`|r - dot| <= P / 253 * M + 2^-117 * (M + 1)`, where M is the sum of the masses.

## Preconditions

| Precondition | Why a real model meets it |
|---|---|
| `x` has 256 nb floats, `w` has 144 nb (or 210 nb) bytes, and each scratch has nb items | they are the row's sizes |
| nb <= 65536 (n <= 16,777,216) | rows have a few thousand numbers |
| Each half in `w` (d and dmin, or d) is finite | an infinite or NaN scale is a broken file. The loader must check it: nothing here does |
| Each `x(i)` is finite and **\|x(i)\| <= 2^70 (1.2e21)** | expected to be far smaller in real models (not measured here). `Evidence.ordinary_allowed`: any finite x up to 65504, the largest half, will do |

The last one is a real limit and not only a formality: a finite f32 can be up to 3.4e38. The dot product kernels are proved for activation scales
|dy| <= 2^64. `quantize_q8_k` promises |dy| <= peak / 127 * (1 + tiny), so 2^70 / 127 = 0.504 * 2^64 fits. It is
the largest power of two that does (127 * 2^64 is just below 2^71). For larger x nothing is claimed.

That `bsums` holds the sums of the quants is **not** a precondition. It follows from `quantize_q8_k`'s postcondition (`Glue.sums_hold`).

## Where the parts come from

The kernels are copies, made by `copy-parts.sh` (specs and proofs) and `copy-code.py` (code). `./copy-parts.sh --check` compares them with
`kernels/{f16_to_f32,quantize_q8_k,vec_dot_q4_k,vec_dot_q6_k,dequantize_q4_k,dequantize_q6_k}`. Changed in the copies: module names; the suffixes `_q4` and `_q6`
on functions that both dot products have; `Copy, Clone` on two structs; one shared `BlockQ8K`; five lemmas made `pub`; and one lemma's name (`nearest` to `nearest_int`).

Own work: `src/main.rt` below the marker line, `specs/Lib.antt` (the contract), and in `proofs/`: `Glue` (lists, sums, the slip, the joining of the two
bounds), `Glue4` and `Glue6` (each format), `GlueGoals` (answers to the goals), `Invariants`, `Inputs` (for `main`) and `Evidence`.
The bytes are tied to the blocks by `Holds4` / `Holds6`, field by field, and `Glue4.same_weight` / `Glue6.same_weight` show
that a block's weight in the dot kernel's spec is the one in the dequantizer's.

## Departures from llama.cpp

- One integer sum for each block and one or two float sums, where upstream keeps 8 lanes. So the last bits can differ. Upstream's results were within our bound in all fuzzing, but that isn't proved.
- Upstream quantizes `x` once for a whole matrix and calls the dot product for each row. `dot_q4_k` quantizes at each call. The numbers are the same.
- For a block of zeros upstream leaves `bsums` unset, and here they are 0. The scale is 0, so the result is the same.

## Runs

```
kernels/mul_row/prove.sh          # rr mul_row build/mul_row/proved --proved --build-only -o /out/final mul_row
[mul_row] exit 0, 139 s, peak 1991 MiB
exit 0
the proved program itself: exit 0
```

The script freezes a copy of the crate first, and the log is `build/mul_row/proved.log`. `--build-only` is there because Docker starts the finished program outside QEMU, where
it dies with exit 132. The script then runs it under `qemu-x86_64`. There is no `unproved`, axiom or hole.

Other scripts: `dev.sh` (a fast trial, no verdict), `exports.py` (rewrites the export list in `proofs/Lib.antt`), `copy-parts.sh [--check]`.

## Evidence

Lemmas in `proofs/Evidence.antt`, part of the proved crate:

- The preconditions can be met: `rows_allowed` (rows of any number of blocks up to 65536, for both formats), `ordinary_allowed`, `ones_sized`.
- The contract accepts the exact answer when a float holds it (`accepts_exact4`, `accepts_exact6`).
- It refuses NaN and infinities for all inputs (`refuses_nan`, `refuses_infinity`).
- With x all 1, it refuses: 0 for a block of full weights (`refuses_zero4`, `refuses_zero6`); the result without the mins, which is what zeroed `bsums` give
  (`refuses_no_mins4`); the result with d and dmin swapped (`refuses_swapped4`); 0 where only the last weight counts (`refuses_dropped_last4`, `refuses_dropped_last6`);
  and, for rows of 1 to 16 blocks, the sum without one block (`refuses_skipped_block4`, `refuses_skipped_block6`).

- The first stage refuses errors that the main clause has room for: with activations of -127, a q4_K result 1 part in 100,000 off, and a q6_K result
  2 parts in 1,000,000 off (`refuses_slightly_off4`, `refuses_slightly_off6`).

- Where all but 2^-17 cancels inside a block, `sharp`'s bound refuses -2^-17 (`refuses_wrong_sign4`, `refuses_wrong_sign6`).

All but NaN and infinity are for chosen weights. Where terms cancel, a result of 0 can be within Q, and then the contract accepts it, as it must.

### Fuzzing (testing, not proof)

`fuzz/run.sh SEED CASES` compiles the crate's own code without proofs, with all scratch full of garbage (NaN scales, wrong quants and sums), and compares each result with the exact dot product by whole numbers (its
own decoder in `check.py`), and with llama.cpp's scalar `quantize_row_q8_K_ref` and `ggml_vec_dot_q{4,6}_K_q8_K_generic`. The cases have 0 to 16 blocks and one of 512 per format, halves that are 0,
subnormal and the largest, x up to 2^70, ties, subnormals, zeros, and losses that all have their weight's sign.

From seed 21 on, it also checks the two clauses on the quants that the function leaves in the scratch: d and qs equal upstream's in each bit (or are all 0 in a tiny
block), `bsums` are their sums, and the result is within the first stage's bound of the exact dot product with them. The worst error was 0.425 of that bound.
From seed 31 on, it checks `sharp` too, and a sixth of the rows have blocks that cancel but for one pair. The worst error was 0.412 of `sharp`'s bound.

| Seed | Rows | Blocks | Failures | Worst error / bound, q4 and q6 | Equal to upstream in each bit |
|---|---|---|---|---|---|
| 11 | 2000 | 7663 | 0 | 0.998, 0.998 | 1096 |
| 12 | 2000 | 7473 | 0 | 0.998, 0.998 | 1074 |
| 13 | 2000 | 7142 | 0 | 0.998, 0.998 | 1082 |
| 21, 22, 23 | 700 each | 9752 in all | 0 | 0.998, 0.998 | 1144 in all |
| 31, 32, 33 | 600 each | 8957 in all | 0 | 0.998, 0.998 | 1019 in all |

Upstream's result was inside our bound in every row too. That is an observation, not a theorem. The largest difference between the two was 3.3e-7 of the sum of mass * (|x| + slip).

### Mutants

`mutants/run.py` changes one thing in the body and keeps contracts and proofs. A refusal can mean only that the proof script no longer fits, so each
change is also run through the fuzzer (seed 7, 120 rows, garbage in the scratch). The counts are rows, of 60 for each format. The first two break `near`, the main
postcondition. The third is a result that `near` allows, but that is further from upstream's than the roundings of both can explain. The fourth, which overlaps
them, breaks `quantized`, `near_quantized` or `sharp` with a finite result. The fifth is those of them that break `sharp`.

| Id | Change | `rr dev` | Not finite | Outside the bound | Within it, but too far from upstream | Breaks a clause on the scratch | Breaks `sharp` | Example (result, exact, bound) |
|---|---|---|---|---|---|---|---|---|
| c00 | control: no change | accepted | 0 | 0 | 0 | 0 | 0 | |
| a01 | q4: d and dmin swapped | refused, goal | 0 | 40 | 5 | 55 | 55 | 5.944e+29, 6.785e+28, 3.12e+28 |
| a02 | q4: dmin read from d's bytes | refused, goal | 0 | 23 | 22 | 45 | 45 | 1.185e+29, 6.785e+28, 3.12e+28 |
| a03 | q4: scales from 1 byte early | refused, goal | 0 | 27 | 9 | 47 | 47 | 2.567e+29, 6.785e+28, 3.12e+28 |
| a04 | q4: quants from 1 byte early | refused, goal | 0 | 24 | 8 | 33 | 33 | 3.465e+28, 6.785e+28, 3.12e+28 |
| a05 | q4: the last scale byte isn't read | refused, goal | 0 | 13 | 27 | 40 | 40 | -1073, -1035, 31.9 |
| a06 | q4: the last quant byte isn't read | refused, goal | 0 | 20 | 21 | 43 | 43 | -951.6, -1035, 31.9 |
| a07 | q4: the last block isn't read, so scratch is stale | refused, goal | 59 | 0 | 0 | 0 | 0 | |
| a08 | q4: the first block isn't read, so scratch is stale | refused, goal | 59 | 0 | 0 | 0 | 0 | |
| a09 | q4: block index off by one, around the end | refused, goal | 0 | 28 | 7 | 39 | 39 | -5.248e+28, 6.785e+28, 3.12e+28 |
| a10 | q4: blocks 143 bytes apart | refused, goal | 16 | 17 | 2 | 19 | 19 | 0.04587, 1.74e+04, 5500 |
| a11 | q4: the row isn't read | refused, script | 59 | 0 | 0 | 0 | 0 | |
| a12 | q4: x isn't quantized, so scratch is stale | refused, script | 59 | 0 | 0 | 0 | 0 | |
| a13 | q4: bsums zeroed after quantizing | refused, script | 0 | 24 | 16 | 56 | 41 | 1.347e+29, 6.785e+28, 3.12e+28 |
| a14 | q4: the dot product before the quantizing | refused, script | 59 | 0 | 0 | 0 | 0 | |
| a15 | q4: returns 0 | refused, goal | 0 | 38 | 7 | 55 | 55 | 0, 6.785e+28, 3.12e+28 |
| a16 | q4: 1% too large | refused, goal | 0 | 3 | 42 | 55 | 55 | -7.577e+05, -6.764e+05, 7.42e+04 |
| a17 | q4: 1 part in 100,000 too large | refused, goal | 0 | 0 | 3 | 52 | 52 | |
| a18 | q4: wrong sign when below 2^-16 | refused, script | 0 | 8 | 1 | 10 | 10 | -2.074e-22, 2.008e-22, 6.69e-23 |
| b01 | q6: d read 2 bytes early | refused, goal | 23 | 16 | 5 | 28 | 28 | 4.514e-17, 5.337e-18, 1.35e-18 |
| b02 | q6: low bits from 1 byte late | refused, goal | 0 | 21 | 10 | 34 | 34 | 1.484e-17, 5.337e-18, 1.35e-18 |
| b03 | q6: high bits from 1 byte early | refused, goal | 0 | 25 | 6 | 34 | 34 | 1.597e-17, 5.337e-18, 1.35e-18 |
| b04 | q6: scales from 1 byte early | refused, goal | 0 | 15 | 6 | 33 | 33 | 8.405e-18, 5.337e-18, 1.35e-18 |
| b05 | q6: the last scale isn't read | refused, goal | 0 | 17 | 13 | 30 | 30 | -1.415e+30, -1.087e+30, 2.65e+29 |
| b06 | q6: scales from 128 on taken as 255 - v | refused, goal | 0 | 28 | 5 | 33 | 33 | 1.109e+30, -1.087e+30, 2.65e+29 |
| b07 | q6: the last block isn't read, so scratch is stale | refused, goal | 59 | 0 | 0 | 0 | 0 | |
| b08 | q6: block index off by one, around the end | refused, goal | 0 | 31 | 6 | 42 | 42 | 8.548e+30, -1.087e+30, 2.65e+29 |
| b09 | q6: blocks 208 bytes apart | refused, goal | 18 | 16 | 3 | 22 | 22 | -7.56e-15, 5.337e-18, 1.35e-18 |
| b10 | q6: x isn't quantized, so scratch is stale | refused, script | 59 | 0 | 0 | 0 | 0 | |
| b11 | q6: bsums zeroed after quantizing | refused, script | 0 | 0 | 0 | 49 | 0 | |
| b12 | q6: 1% too large | refused, goal | 0 | 4 | 32 | 46 | 46 | -1.135, -0.4882, 0.639 |
| b13 | q6: 1 part in 100,000 too large | refused, goal | 0 | 0 | 5 | 45 | 45 | |
| b14 | q6: wrong sign when below 2^-16 | refused, script | 0 | 3 | 0 | 5 | 5 | -3.992e-18, 5.337e-18, 1.35e-18 |
| e01 | equal in effect: x quantized before the row is read | accepted | 0 | 0 | 0 | 0 | 0 | |
| h01 | both: the bytes of a half swapped | refused, goal | 23 | 57 | 4 | 81 | 81 | 0.04794, 1.74e+04, 5500 |
| h02 | both: quantizing skips the last block | refused, goal | 118 | 0 | 0 | 0 | 0 | |

"goal": a goal of the changed code can't be proved. "script": the proofs name a step that the change took away, or the change adds a
loop without an invariant, so this refusal alone shows nothing about the contract, and the wrong output does.

- 29 changes give results that break `near`, and all are refused. None of them was accepted.
- `a18` and `b14` do so too, and both also break `sharp` in every row that they get wrong.
- **A 1% error (`a16`, `b12`) is within the main bound in most rows**, because Q is that large. What pins the arithmetic down is
  the first-stage postcondition `near_quantized`, whose bound has no Q.
- `a17` and `b13` are within the main bound in **every** row. `near_quantized` catches both.
- `b11` gives right results, since the q6_K product doesn't read `bsums`. It breaks only `quantized`, which promises true sums.
- `e01` is as good as the original, and is accepted.

`a09` was also built with `--proved`: `rr mul_row_broken build/mul_row/broken --proved --build-only -o /out/broken mul_row` ends with exit 1
(`build/mul_row/broken.log`).

## Open

- Scalar code only. llama.cpp runs SIMD versions, which are not modelled.
- Whether an activation is at most 2^70, and whether halves are finite, is for the caller to check.
- R in the main clause uses the sum of the masses. `sharp` has the smaller size, but only against the quantized activations.
- Nothing is said about speed. The function hasn't been timed.

## Spec holes

One was found after the kernel was first called finished, by the review in `docs/SPEC_AUDIT.md` and not by the tests here. The contract had only the first three
clauses, and with those a result of the wrong sign was allowed where terms cancel inside a block. The code was right, and the proof had the sharper bound inside, but the contract
didn't pass it on. `sharp` now does.

Two things that it would be easy to read into it, and that it doesn't say:

- It bounds the distance to the exact result, not to llama.cpp's.
- Where terms cancel, Q can exceed |dot|, so neither the sign nor the size of a small result is certain. This is so for any code with these formats.

## Lessons

- A lemma that is `pub` and has a function's name is taken as an answer to its goals. That is why `nearest` had to be renamed on joining crates.
- Every file in `proofs/` needs a `mod` line, or the crate is refused. A file that was added while a check was copying the crate cost one run.
- For the q6_K scales, `v as i8` is allowed only below 128, so `signed_byte` goes through i32.
- Checking pure lemmas natively with `antt check` takes about 2 s, against 10 s for a trial and 2 minutes for a verdict.
- Fill scratch with NaNs when fuzzing. With zeroed scratch, a skipped block can look like a small error.
