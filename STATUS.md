# Status, 2026-12-23

Audited = contract read, and the proof rerun from scratch by the main session, not only by its agent.

| Kernel | State |
|---|---|
| f16_to_f32 | Audited; exhaustive test rerun |
| elementwise: add, mul (also in place), scale | Audited; fuzz rerun |
| silu, swiglu | Audited; fuzz rerun. No in-place variant |
| quantize_q8_k | Audited; fuzz rerun |
| rope | Audited; fuzz rerun. Frequencies are an input, and computing them is not proved |
| dequantize_q4_k, dequantize_q6_k | Audited; fuzz rerun |
| vec_dot_q4_k | Audited; fuzz rerun |
| softmax (with masked rows) | Audited; fuzz rerun. No in-place variant |
| vec_dot_q6_k | Audited; fuzz rerun |
| rms_norm (f64, and upstream-step f32: separate, in place, fused with mul) | Audited; fuzz rerun |
| mul_row (raw weight bytes and f32 activations to one dot product, q4_K and q6_K) | Audited; fuzz rerun. Contract strengthened after `docs/SPEC_AUDIT.md`, then proved and fuzzed again |

Not covered: SIMD, speed, a run on a real model, RoPE frequencies, the KV cache, in-place softmax and silu, how errors
add up across a model. The proofs are about the Rattle code. Only fuzzing links it to llama.cpp's scalar C.
Whoever loads a model must check that every half in it is finite.
