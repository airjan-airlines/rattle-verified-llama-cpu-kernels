# dequantize_row_q6_K

Turns a row of q6_K blocks into f32s, as `get_rows` does for the embedding. Upstream is `dequantize_row_q6_K` in
`third_party/llama.cpp/ggml/src/ggml-quants.c`. It was made from `kernels/dequantize_q4_k`.

## What is proved

`dequantize_row_q6_k(x: &[u8], y: &mut [f32])` is `#[total]` (it ends, with no panic, overflow or bad index). For a row
of any number of blocks, 0 included, and **every** content of the bytes with finite halves:

- `length`: y keeps its length.
- `exact`: number i of y is finite, and its value **is** d · scale · (quant - 32), over the rationals. **The error is 0.**
  All is read straight from the packed bytes, for each index, by `exact` in `specs/Lib.antt`.

**Why it holds.** A finite half is ±m · 2^e / 2^25, with m < 2^11 and e ≤ 30. A scale is at most 128 in size and quant - 32
at most 32, so the product has m ≤ 2047 · 128 · 32 = 8,384,512, below 2^24, and an f32 holds it. It is a multiple of
2^-24, also with a subnormal d, and below 2^29 in size, so nothing is lost near 0 and nothing overflows.

So the order of the products, fused operations and the rounding mode can't change a value. It is the same at any length.

**Left open.** Where the exact number is 0, y may hold +0 or -0 (`either_zero`). In tests, the sign was always upstream's.

## Preconditions

| Clause | In words | Why a real model meets it |
|---|---|---|
| `whole`, `blocks` | y has 256 numbers for each 210 bytes of x, and no more | A tensor's row has whole blocks. Upstream asserts the same (`k % QK_K == 0`) |
| `finite` | No `d` is an infinity or a NaN | llama.cpp's `ggml_validate_row_data` refuses such q6_K blocks if a load asks for the check. A loader should run it once for each file |

By the types, y doesn't overlap x. `more_blocks` proves that any number of blocks meets `finite`, each with any finite
half (negative, subnormal, 65504) and any 208 other bytes.

## The layout

x is the bytes of `block_q6_K` in order, as in a GGUF file and in memory: 128 bytes with the low 4 bits of the quants, 64
with their high 2 bits, 16 signed scales, and `d` (low byte first). The tests hand the same bytes to upstream's struct.

## Where the code departs from llama.cpp

- **Order.** Upstream writes y[l], y[l + 32], y[l + 64] and y[l + 96] in one turn. Ours goes from first to last, in runs of 32
  (run j % 4 is upstream's q1 to q4). x and y can't overlap, so the order of writes doesn't show.
- Each number has upstream's operations, in their order: `d * sc`, and then `* q`.
- `sc` and `q` are i32 here and int8_t there, with the same values: -128 to 127, and -32 to 31.
- `f16_to_f32` is the proved one of `kernels/f16_to_f32`, by `copy-into.sh`.
- The `finite` clause: upstream would go on, and write infinities and NaNs.

## Commands

```
kernels/dequantize_q6_k/prove.sh
[dequantize_q6_k] exit 0, 47 s, peak 1210 MiB
[dequantize_q6_k] the proved main ran: exit 0
kernels/dequantize_q6_k/fuzz/run.sh 1
PASS: 1458 rows, 71719 blocks, 18360064 numbers; 0 differ from llama.cpp in a bit, 0 are not the exact value rounded;
0 exact values are no f32; worst relative error 0.0000 * 2^-24; 732165 zeros, 377290 of them -0 upstream
python3 kernels/dequantize_q6_k/mutants/run.py
```

`prove.sh` runs `rattle-run --proved --build-only`, and then the proved `main` under QEMU by name. Without `--build-only`,
`rattle-run` starts it under Docker's own emulator, which dies with exit 132 after the proofs have passed.
There is no `unproved`, axiom or hole.

## Tests

`fuzz/run.sh [SEED]` puts the text of `src/main.rt` under a driver, with its contracts taken out, and compares each number
with llama.cpp's scalar code by bits, and with the exact number, worked out in doubles by a third reading of the layout
(`exact` in `fuzz.c`; a double holds it). The cases: 0 blocks; each of 13 special halves (zeros, least, largest
subnormal, least normal, ±65504, ±1) with bytes at random, all 0xFF, 0x00, 0x80 and 0x7F; each of the 63,488 finite
halves; rows of 1 to 40 blocks. The tested binary is from an unproved build with another `main`.

## Mutants

`mutants/run.py` gives each mutant to `--proved` with the specs and proofs unchanged, and to the fuzzer. "Wrong" counts the
numbers that aren't exact, so any count above 0 is an input on which the mutant breaks the spec, whatever
the reason that the prover gave. The first mutants were tested on the full set of cases, and the later ones on a small set
(`few` in `fuzz.c`), to save disk. The kernel itself always gets the full set. "First case" is the first
number with other bits than upstream (`want`), so it may show only the sign of a zero.

| ID | Change | Prover | Wrong | Other bits than upstream | Numbers tested | First case |
|---|---|---|---|---|---|---|
| c00 | control, no change | accepted | 0 | 0 | 18360064 |  |
| e01 | d * (sc * q) for (d * sc) * q | refused (1) | 0 | 23804 | 401920 | number 119: got 00000000, want 80000000 |
| e02 | `+` and `*` for `\|` and `<<` | refused (1) | 0 | 0 | 401920 |  |
| e03 | +0 for each zero | refused (1) | 0 | 14754 | 401920 | number 1: got 00000000, want 80000000 |
| m01 | nibbles swapped | refused (1) | 16502573 | 16502573 | 18360064 | number 0: got 37700000, want 36800000 |
| m02 | low nibble always | refused (1) | 8251281 | 8251281 | 18360064 | number 64: got 39520000, want 38ff0000 |
| m03 | low mask 7 | refused (1) | 4556645 | 4556645 | 18360064 | number 0: got 37400000, want 36800000 |
| m04 | low shift 3 | refused (1) | 8380459 | 8380459 | 18360064 | number 64: got 390e8000, want 38ff0000 |
| m05 | high shift 3 for run 1 | refused (1) | 3163993 | 3175359 | 18360064 | number 33: got 80000000, want 00000000 |
| m06 | high shifts of runs 1 and 2 swapped | refused (1) | 6326336 | 6348570 | 18360064 | number 32: got 80000000, want 00000000 |
| m07 | high mask 1 | refused (1) | 2281101 | 2297305 | 18360064 | number 0: got 80000000, want 00000000 |
| m08 | high bits dropped | refused (1) | 13427737 | 13492866 | 18360064 | number 0: got 80000000, want 00000000 |
| m09 | high bits shifted by 3 | refused (1) | 13427737 | 13492866 | 18360064 | number 0: got 80000000, want 00000000 |
| m10 | missing - 32 | refused (1) | 375440 | 398853 | 401920 | number 1: got 00000000, want 80000000 |
| m11 | - 31 | refused (1) | 375440 | 375476 | 401920 | number 63: got 00000000, want 80000000 |
| m12 | scale index off by one | refused (1) | 280304 | 283409 | 401920 | number 0: got 80000000, want 00000000 |
| m13 | one scale for 32 numbers | refused (1) | 140073 | 141590 | 401920 | number 16: got 80000000, want 00000000 |
| m14 | scale read as unsigned | refused (1) | 200332 | 204768 | 401920 | number 16: got 80000000, want 00000000 |
| m15 | scale's sign dropped | refused (1) | 200332 | 204768 | 401920 | number 16: got 80000000, want 00000000 |
| m16 | scale skipped | refused (1) | 390991 | 395427 | 401920 | number 16: got 80000000, want 00000000 |
| m17 | returns zero | refused (1) | 370981 | 385735 | 401920 | number 1: got 00000000, want 80000000 |
| m18 | product negated | refused (1) | 370981 | 401920 | 401920 | number 0: got 80000000, want 00000000 |
| m19 | last block dropped | refused (1) | 25856 | 25856 | 401920 | number 0: got 4640e6b6, want 00000000 |
| m20 | last number of a run dropped | refused (1) | 12560 | 12560 | 401920 | number 31: got 4640e6b6, want 80000000 |
| m21 | last run dropped | refused (1) | 50240 | 50240 | 401920 | number 224: got 4640e6b6, want 00000000 |
| m22 | low byte off by one | refused (1) | 267025 | 267025 | 401920 | number 0: got 36000000, want 36800000 |
| m23 | high byte off by one | refused (1) | 213794 | 215245 | 401920 | number 0: got 80000000, want 00000000 |
| m24 | every block reads the first | refused (1) | 374848 | 375526 | 401920 | number 256: got 80000000, want 3be6a800 |
| m25 | one half high byte first | refused (1) | 375082 | 386171 | 401920 | number 0: got 3a5c0000, want 80000000 |
| m26 | one input wrong: scale -128 as -127 | refused (1) | 25588 | 25588 | 401920 | number 0: got 397e0000, want 39800000 |
| m27 | output index off by one | refused (1) | 280729 | 282146 | 401920 | number 0: got 80000000, want 00000000 |
| m28 | an error of one unit: times 1 + 2^-23 | refused (1) | 370981 | 370981 | 401920 | number 0: got 36800001, want 36800000 |

**No spec hole was found.** Each of m01 to m28 has wrong numbers in the tests, and none was accepted. The prover may refuse a
mutant only because our proof text no longer fits it, so a refusal alone says little; the wrong numbers are the evidence.

**Three mutants aren't wrong in the tests.** e02 gave upstream's bits everywhere. e01 and e03 differ only in the sign of zeros,
which the spec leaves open. They are refused because the proofs were written for our text. We did not prove them
right with proofs of their own, so that they meet the spec is tested, not proved.

**Broken on purpose.** A false lemma in `Checks.antt` (number 1 as 8, not 9) was refused.

## Checks of the spec (`proofs/Checks.antt`, proved in the same run)

- Met: `no_blocks`, `more_blocks` (above), `same_bytes` (the input of `main`). That `exact` can be met is the kernel's own theorem.
- One answer: `one_answer`, for all inputs: two f32s with the same sign that meet `exact` are the same f32.
- Refused for all inputs: a NaN or an infinity (`refuses_nan`, `refuses_infinity`, `refuses_a_nan`), a zero of either sign where
  the exact number isn't 0 (`refuses_zero`), and an output with its last number dropped (`refuses_shorter`, by `length`).
- Refused at `sample`, a block with d = 1 and scales and quants that differ: all zeros (`refuses_zeros`), a last number that was never
  written (`refuses_unwritten_last`), and at index 1 the right number for index 0, 64 or 16 (`refuses_other_place`).
- The clause `exact` says nothing of a number that isn't there, so it needs `length` beside it. It has it.
- Five numbers of the sample are worked out by hand: -45, 9, -105 (with the scale -5), 14 and -182.

## Open

Nothing in the contract is open. Not proved: that upstream's own text meets the spec (tested only), and the sign of a zero.
