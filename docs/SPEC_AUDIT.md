# Review of the twelve scalar kernel contracts

Reviewed GitHub main at `7e32cb0`, with llama.cpp at `127699c6`. The proofs concern Rattle implementations. A defensible headline is **Machine-checked numerical guarantees for twelve scalar Rattle kernels based on llama.cpp**.

The exact and rounded contracts have substantial content. The approximation constants are generally sensible for binary32. The most useful improvement is to preserve a stronger bound already proved inside the row kernel. The most important wording change is to distinguish mixed error from pure relative error.

## 1. A wrong sign passes both public row bounds

[The Q4 and Q6 entry points](../kernels/mul_row/src/main.rt#L388) guarantee both closeness to the original dot and closeness to the dot after quantization. The latter [takes absolute values per element](../kernels/mul_row/specs/Lib.antt#L86). Inside the function, the dot routine [takes them after the integer reduction](../kernels/mul_row/specs/Dot6.antt#L95). This distinction matters even when quantization loses **nothing**.

Use one 256-element block. Start with alternating −127/128 and +127/128, then change the first value to −126/128. The first peak is positive. Q8 uses scale −128 and d = −1/128, so every activation decodes exactly. Supply the actual quants and their correct group sums.

| Format | Weight construction with d = 1/1024 | Exact dot |
|---|---|---|
| Q4_K | Set dmin and all mins to zero. Use scale 1 and quant 1 for the first 32 values, then scale 63 and quant 15. | 2^-17 |
| Q6_K | Use scale 1 and code 33 for the first 16 values, then scale 64 and code 48. Codes are offset by 32. | 2^-17 |

Every pair cancels except the first. Returning **−2^-17** incurs error 1.525879e-5. All three public result clauses allow that output with the correct Q8 scratch buffer.

| Format | Original dot allowance | Decoded dot allowance | Inner dot allowance |
|---|---:|---:|---:|
| Q4_K | 0.807777 | 6.11349e-5 | 2.27374e-12 |
| Q6_K | 0.937732 | 5.67771e-5 | 1.81899e-12 |

This is a counterexample to sign preservation by the exported contract. The inner proof excludes the wrong value. Both packed examples returned +2^-17 in the extracted upstream scalar C. Run `python3 docs/check_bounds.py` to reproduce the inequalities with rational arithmetic. The script evaluates the formulas independently and does not invoke Rattle.

**Recommended proof change.** Keep the raw-input estimate. Also expose that the final weight scratch contains the decoded blocks (`AllHold4/6` with the correct length), that the quantized row has the right length, and that `dot4.IsDot` or `dot6.IsDot` holds for those final buffers and the returned scalar. The [existing proof](../kernels/mul_row/proofs/GlueGoals.antt#L190) passes exactly this inner dot fact to `of_bytes`. Add rejection lemmas for these witnesses. This preserves cancellation within each integer sum. Cancellation across blocks can still make a relative bound poor.

The [row README](../kernels/mul_row/README.md#L34) reports a test reaching 0.998 of the error budget. That supports worst-case tightness of a uniform quantization coefficient. It leaves room for much tighter bounds on particular inputs. Its illustrative R ≈ 0.02 also needs a format label. For Q6, the given totals imply R ≈ 1.13249e-6 × (2600 + 39) ≈ 0.00299. Q4 requires the separate scale and minimum masses.

## 2. State the mixed error directly

Use `|result − target| ≤ a |target| + b`. The following coefficients round upward from the specs at length 4096. The finite-result qualification matters for SwiGLU.

| Function | a | b |
|---|---:|---|
| Softmax, per probability | 2.4e-7 | 2^-148 |
| RMSNorm, upstream steps | 2.7e-7 | 2^-150 |
| RMSNorm, wide steps | 6.0e-8 | 2^-150 + 2^-700 |
| SiLU | 6.0e-8 | 2^-150 + 2^-790 |
| SwiGLU | 1.2e-7 | (2^-150 + 2^-172) × abs(gate) + 2^-150 |

The [README summary](../README.md#L35) mentions an absolute term afterwards. The words “relative error at most” are still false as a standalone statement.

* Softmax of 4095 zeros and one −110 has a positive last probability below half the smallest binary32 subnormal. Zero satisfies the bound and has 100% relative error.
* For RMSNorm, a row of 4096 smallest positive subnormals and epsilon 16 has exact outputs just below 2^-151. Zero is again allowed.
* SiLU(−110) rounds to zero. With gate 2^127 the real SwiGLU target is about −3.16e-8. The intermediate rounding loses the entire value and the gate amplifies that loss. Even a normal final target can have 100% relative error.

Separate integer safety from floating-point behavior. The [elementwise contract](../kernels/elementwise/specs/Lib.antt#L44) permits infinity for max-finite times two. SiLU can overflow its intermediate exponential. Replace “without ... an overflow” with “The functions terminate without panic or out-of-bounds access under their preconditions. Floating-point overflow and nonfinite results follow each function's contract.”

## 3. Domain and target checks

| Kernel | What the proof actually constrains |
|---|---|
| [Half conversion](../kernels/f16_to_f32/src/main.rt#L5) | All 65,536 inputs fall into disjoint cases. Finite values preserve sign including −0, infinities preserve sign, NaNs need only remain NaNs. Avoid claiming exact NaN payloads. |
| [Q4](../kernels/dequantize_q4_k/specs/Lib.antt) and [Q6](../kernels/dequantize_q6_k/specs/Lib.antt) decoding | Whole blocks, finite scale halves and output length are enforced by the entry points. Byte offsets, nibble order, signed Q6 scales and offset 32 agree with the pinned layouts. Q4 rounds the exact affine value once. Q6 is exact, consistent with at most 11 half significand bits and an integer factor of magnitude at most 4096. Neither numerical predicate distinguishes signed zero. |
| [Elementwise](../kernels/elementwise/src/main.rt) | Indexed IEEE operations plus real rounding, signs and special cases. In-place calls refer to old values. NaN payloads are free. |
| [Q8](../kernels/quantize_q8_k/specs/Lib.antt#L95) | For scaled blocks the first signed peak, exact rounded scale and quants, sums, and decoded error are constrained. The bound is 0.50003434 steps or less. Peaks **at or below** 127/2^128 ≈ 3.7322e-37 flush to zero. Upstream's zero path leaves bsums untouched. |
| [Q4 dot](../kernels/vec_dot_q4_k/specs/Lib.antt) and [Q6 dot](../kernels/vec_dot_q6_k/specs/Lib.antt) | At 4096 elements the factors are 1.192095e-6 and 1.132490e-6 rounded up, times sums of absolute block contributions plus underflow allowances. Q4 counts minimum terms separately and requires consistent Q8 sums. At 65,536 blocks the factors approach 0.00393. No uniform relative guarantee on the final dot. |
| [Row product](../kernels/mul_row/src/main.rt#L459) | Finite weight halves, aligned byte and scratch lengths, at most 65,536 blocks and finite activations of magnitude at most 2^70. The actual weights come from bytes. See the cancellation example above. |
| [RoPE](../kernels/rope/specs/Lib.antt#L86) | Adjacent pairs and the supplied f64 frequency. At abs(angle) ≤ 131072 the table bound is below 6e-8. Each rotated coordinate has error ≤ 1.8e-7 × (abs(x0) + abs(x1)) + 2^-148 for finite pairs with that sum ≤ 2^127. The much larger allowed frequency range can make the angle term exceed one. Frequency generation is outside the theorem. |
| [RMSNorm](../kernels/rms_norm/specs/Lib.antt) | Exact mean of squares plus epsilon inside the root. Length 1 through 2^20. The wide path requires positive radicand. The f32 path requires radicand ≥ 2^-100, abs(x) ≤ 2^63 and epsilon in [0, 2^126]. Fused weights have their own limit and error term. |
| [Softmax](../kernels/softmax/specs/Lib.antt#L113) | Entrywise accuracy, exact +0 for masked entries and a real sum bound for valid rows through 2^24. Longer otherwise valid rows have only output length guaranteed. NaN, +∞ or all-masked rows give NaNs. |
| [SiLU and SwiGLU](../kernels/silu/specs/Lib.antt#L79) | Finite inputs constrain finite answers and the sign and minimum magnitude needed for overflow. For x = +∞ and gate = 1, both gated predicates allow any answer. The kernel README acknowledges this. Add an IEEE multiplication relation to the computed SiLU result if special values matter. |

The [masked softmax entry point](../kernels/softmax/src/main.rt#L107) proves accuracy against the **rounded scores**. For x = [2^24 + 2, 0], scale = 1.5 and mask = [−3 × 2^23, 0], real scores are [3, 0]. Rounding the first product to binary32 gives scores [4, 0]. The first probability changes from 0.95257 to 0.98201. Keep the target explicit in summaries.

## Verification scope

I checked the public preconditions and postconditions against the mathematical definitions, inspected generated-goal proof bindings and evidence lemmas, and compared the packed examples against the pinned scalar oracle. The extracted oracle matched a fresh extraction. `kernels/mul_row/copy-parts.sh --check` passed. A mutant failing to reprove with an old script is weaker evidence than a theorem that its output violates the contract. The arithmetic witnesses above concern what the stated predicates permit. They do not imply an implementation failure or establish C equivalence.

To exercise the packed inputs against the repository's C oracle from the repository root, with pinned llama.cpp sources present, run

```sh
clang -O2 -ffp-contract=off -I. -Ithird_party/llama.cpp/ggml/include docs/check_packed.c -o build/check_packed
build/check_packed
```

Both lines should show `0x1p-17`. A fresh proof replay was blocked by a Docker storage error during image construction. This review does not independently certify the checker runs listed in STATUS.md.
