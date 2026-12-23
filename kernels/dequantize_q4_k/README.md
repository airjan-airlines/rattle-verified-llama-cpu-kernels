# dequantize_row_q4_K

Turns a row of q4_K blocks into f32s, as `get_rows` does for the embedding. Upstream is `dequantize_row_q4_K`, with
`get_scale_min_k4`, in `third_party/llama.cpp/ggml/src/ggml-quants.c`.

## What is proved

`dequantize_row_q4_k(x: &[u8], y: &mut [f32])` is `#[total]` (it ends, with no panic, overflow or bad index). For a row
of any number of blocks, 0 included, and **every** content of the bytes with finite halves:

- `length`: y keeps its length.
- `rounded`: number i of y is finite, and is the **correctly rounded** exact number: the f32 nearest to
  d · scale(i / 32) · quant(i) - dmin · min(i / 32), ties to even, over the rationals. All is read straight from the
  packed bytes, for each index, by `exact` in `specs/Lib.antt`.
- `near`: so it is within 2^-24 of that number, relative to it (`IsNear`). There is no extra term for underflow.

No f32 is nearer to the exact number, so no code can do better. This is a statement on real values, not a repetition of
the code's float operations: three of the four operations are proved exact, and only the subtraction rounds.

**Why it holds.** A finite half is ±m · 2^e / 2^25, with m < 2^11 and e ≤ 30. Times a scale (6 bits) and a quant (4 bits), m
stays below 2^21, and times a min below 2^17. An f32 holds 24 bits, so the products are exact. All are multiples of 2^-24,
also with a subnormal d, so nothing is lost near 0. Nothing overflows, as sizes stay below 2^27.

**Numbers.** No exact number is above 66,028,032 = 65504 · 63 · 16 in size, so no error reaches 4
(`exact_size` and `absolute_error` in `proofs/Checks.antt`). That is for the largest halves. For an embedding weight of size
0.1, the error is at most 6.0e-9. The bound doesn't grow with the length. The tests met errors of 1.0000 · 2^-24, so it is tight.

**Left open.** Where the exact number is 0, y may hold +0 or -0 (`either_zero`). In tests, the sign was always upstream's.

## Preconditions

| Clause | In words | Why a real model meets it |
|---|---|---|
| `whole`, `blocks` | y has 256 numbers for each 144 bytes of x, and no more | A tensor's row has whole blocks. Upstream asserts the same (`k % QK_K == 0`) |
| `finite` | No `d` or `dmin` is an infinity or a NaN | llama.cpp's `ggml_validate_row_data` refuses such q4_K blocks if a load asks for the check. A loader should run it once for each file |

By the types, y doesn't overlap x. `more_blocks` proves that any number of blocks meets `finite`, each with any two finite
halves (negative, subnormal, 65504) and any 140 other bytes.

## The layout

x is the bytes of `block_q4_K` in order, as in a GGUF file and in memory: `d` (bytes 0 and 1, low byte first), `dmin` (2, 3),
12 bytes of packed scales and mins, 128 bytes of quants. The tests hand the same bytes to upstream's struct.

## Where the code departs from llama.cpp

- One loop over runs of 32 numbers, with the nibble picked by the run's parity, for upstream's pairs of loops. The order of
  writes and the operations on each number are the same: `d * sc`, `min * m`, `d1 * q`, and then `- m1`.
- As the products are exact, a compiler that fuses the last two operations changes no number. The theorem isn't about upstream's text.
- `f16_to_f32` is the proved one of `kernels/f16_to_f32`, by `copy-into.sh`.
- The `finite` clause: upstream would go on, and write infinities and NaNs.

## Commands

```
kernels/dequantize_q4_k/prove.sh
[dequantize_q4_k] exit 0, 59 s, peak 1131 MiB
[dequantize_q4_k] the proved main ran: exit 0
kernels/dequantize_q4_k/fuzz/run.sh 1
PASS: 3230 rows, 136086 blocks, 34838016 numbers; 0 differ from llama.cpp in a bit, 0 are not the exact value rounded;
14519598 exact values are no f32; worst relative error 1.0000 * 2^-24; 696516 zeros, 167365 of them -0 upstream
python3 kernels/dequantize_q4_k/mutants/run.py
```

`prove.sh` runs `rattle-run --proved --build-only`, and then the proved `main` under QEMU by name. Without `--build-only`,
`rattle-run` starts it under Docker's own emulator, which dies with exit 132 after the proofs have passed.
There is no `unproved`, axiom or hole.

## Tests

`fuzz/run.sh [SEED]` puts the text of `src/main.rt` under a driver, with its contracts taken out, and compares each number
with llama.cpp's scalar code by bits, and with the exact number, worked out in doubles by a third reading of the layout
(`exact` in `fuzz.c`; a double holds it). The cases: 0 blocks; each pair of 13 special halves (zeros, least, largest
subnormal, least normal, ±65504, ±1) with bytes at random, all 0xFF, 0x00, 0x80 and 0x7F; each of the 63,488 finite
halves as `d` and as `dmin`; rows of 1 to 40 blocks. The tested binary is from an unproved build with another `main`.

## Mutants

`mutants/run.py` gives each mutant to `--proved` with the specs and proofs unchanged, and to the fuzzer. "Wrong" counts the
numbers that aren't the exact one correctly rounded, so any count above 0 is an input on which the mutant
breaks the spec, whatever the reason that the prover gave. The first mutants were tested on the full set of cases, and the later ones on a small set
(`few` in `fuzz.c`), to save disk. The kernel itself always gets the full set. "First case" is the first
number with other bits than upstream (`want`), so it may show only the sign of a zero.

| ID | Change | Prover | Wrong | Other bits than upstream | Numbers tested | First case |
|---|---|---|---|---|---|---|
| c00 | control, no change | accepted | 0 | 0 | 34838016 |  |
| e01 | a fused multiply and subtract | refused (1) | 0 | 0 | 34838016 |  |
| e02 | d * (sc * q) for (d * sc) * q | refused (1) | 0 | 0 | 827904 |  |
| e03 | `+` and `*` for `\|` and `<<` in the scales | refused (1) | 0 | 0 | 827904 |  |
| e04 | +0 for each zero | refused (1) | 0 | 23583 | 827904 | number 0: got 00000000, want 80000000 |
| m01 | nibbles swapped | refused (1) | 30076645 | 30076645 | 34838016 | number 0: got 37ff0000, want 377f0000 |
| m02 | low nibble always | refused (1) | 15037757 | 15037757 | 34838016 | number 32: got 35c80000, want 36480000 |
| m03 | quant mask 7 | refused (1) | 8279571 | 8279571 | 34838016 | number 2: got 37990000, want 38328000 |
| m04 | quant shift 3 | refused (1) | 15763854 | 15763854 | 34838016 | number 32: got 36c80000, want 36480000 |
| m05 | scale mask 31 | refused (1) | 7913857 | 7913857 | 34838016 | number 0: got 36be0000, want 377f0000 |
| m06 | min mask 127 | refused (1) | 8198980 | 8198980 | 34838016 | number 0: got b6d00000, want b6200000 |
| m07 | high bits of the scale shifted by 5 | refused (1) | 13650347 | 13650347 | 34838016 | number 128: got 38070000, want 375c0000 |
| m08 | high bits of the scale dropped | refused (1) | 11743768 | 11743768 | 34838016 | number 128: got 36700000, want 375c0000 |
| m09 | high bits of scale and min swapped | refused (1) | 12334330 | 12334330 | 34838016 | number 128: got b6000000, want b6400000 |
| m10 | scale index off by one | refused (1) | 33056800 | 33056800 | 34838016 | number 0: got b5f80000, want b6200000 |
| m11 | scale and min swapped | refused (1) | 32907403 | 32907403 | 34838016 | number 0: got b6740000, want b6200000 |
| m12 | min added | refused (1) | 31264609 | 31598336 | 34838016 | number 0: got 36200000, want b6200000 |
| m13 | min skipped | refused (1) | 31264606 | 31430968 | 34838016 | number 0: got 00000000, want b6200000 |
| m14 | sign of the whole | refused (1) | 34141500 | 34492281 | 34838016 | number 0: got 80000000, want 00000000 |
| m15 | returns zero | refused (1) | 34141500 | 34308865 | 34838016 | number 0: got 00000000, want b6200000 |
| m16 | last block dropped | refused (1) | 826624 | 826624 | 34838016 | number 0: got 4640e6b6, want 00000000 |
| m17 | last number of a run dropped | refused (1) | 1088688 | 1088688 | 34838016 | number 31: got 4640e6b6, want 00000000 |
| m18 | last run dropped | refused (1) | 4354752 | 4354752 | 34838016 | number 224: got 4640e6b6, want 00000000 |
| m19 | byte off by one | refused (1) | 29224051 | 29224051 | 34838016 | number 0: got 37b28000, want 377f0000 |
| m20 | quants read 32 bytes off in the second half | refused (1) | 21918629 | 21918629 | 34838016 | number 32: got 36960000, want 36480000 |
| m21 | d and dmin swapped | refused (1) | 34176567 | 34501050 | 34838016 | number 0: got 80000000, want 00000000 |
| m22 | every block reads the first | refused (1) | 33846406 | 33911427 | 34838016 | number 256: got c61e5800, want bc342d80 |
| m23 | halves with the high byte first | refused (1) | 34285566 | 34482422 | 34838016 | number 0: got b9c80000, want 00000000 |
| m24 | a second rounding: m1 times 1 + 2^-23 | refused (1) | 16513473 | 16513473 | 34838016 | number 0: got b6200001, want b6200000 |
| m25 | one input wrong: quant 15 of scale 63 as 14 | refused (1) | 484676 | 484676 | 34838016 | number 0: got 385c8000, want 386c4000 |
| m26 | output index off by one | refused (1) | 29224051 | 29224051 | 34838016 | number 0: got 00000000, want 377f0000 |

**No spec hole was found.** Each of m01 to m26 has wrong numbers in the tests, and none was accepted. The prover may refuse a
mutant only because our proof text no longer fits it, so a refusal alone says little; the wrong numbers are the evidence.

**Four mutants aren't wrong in the tests.** e01, e02 and e03 gave upstream's bits everywhere, and e04 differs only in the sign of
zeros, which the spec leaves open. They are refused because the proofs were written for our text. We did not prove them
right with proofs of their own, so that they meet the spec is tested, not proved.

**Broken on purpose.** A false lemma in `Checks.antt` (number 128 as 67, not 68) was refused. So was the kernel without the clause
`finite`: with the answers for the row taken out as well, the goals that `d1` and `m1` are no NaN are open. So the clause is used.

## Checks of the spec (`proofs/Checks.antt`, proved in the same run)

- Met: `no_blocks`, `more_blocks` (above), `same_bytes` (the input of `main`). That `rounded` and `near` can be met is the kernel's own theorem.
- One answer: `one_answer`, for all inputs: two f32s with the same sign that meet `rounded` are the same f32.
- Refused for all inputs: a NaN or an infinity (`refuses_nan`, `refuses_infinity`, `refuses_a_nan`), a zero of either sign where
  the exact number isn't 0 (`refuses_zero`, from `near` alone), and an output with its last number dropped (`refuses_shorter`, by `length`).
- Refused at `sample`, a block with d = 1, dmin = 1/2 and scales, mins and quants that differ: all zeros (`refuses_zeros`), a last number that
  was never written (`refuses_unwritten_last`), and at index 0 the right number for index 1, 32 or 128 (`refuses_other_place`).
- The clause `rounded` says nothing of a number that isn't there, so it needs `length` beside it. It has it.
- Five numbers of the sample are worked out by hand: 2, 8, 8, 68, 38. Number 128 takes high bits of a scale (17) and a min (34).

## For other kernels

- `proofs/Products.antt` names no kernel: `Short n q` says that q is ±m · 2^e / 2^25 with m ≤ n. `half_short` starts from a half,
  `short_times` multiplies by a whole number, `product_exact` gives an exact `mul` while n ≤ 2^24, `difference_rounds` a
  `sub` with one rounding, and `rounded_near` the error with no term for underflow.
- Give all nested loops the same invariant, "filled up to n", with n written in the loops' own variables (`FilledTo`).

## Open

Nothing in the contract is open. Not proved: that upstream's own text meets the spec (tested only), and the sign of a zero.
