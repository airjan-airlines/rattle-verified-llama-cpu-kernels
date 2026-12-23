# llama.cpp's CPU kernels, rewritten in Rattle and formally verified

**What is verified is the Rattle rewrites, not llama.cpp's own C code.**

[llama.cpp](https://github.com/ggml-org/llama.cpp) runs language models on ordinary computers. Most of that work happens in a few
small functions called kernels: dot products, softmax, rotary position embeddings and so on. They use rounded numbers, so their
results are often slightly off. Normally, people test that the error is small enough.

This project proves it instead. It rewrites the scalar kernels used by a Llama model in the Q4_K_M format in
[Rattle](https://github.com/anthropics/rattle), a Rust-like language from Anthropic in which code carries machine-checked proofs.

## What it's about

Each kernel here has three parts:

1. **Code** (`src/`): the kernel, rewritten from llama.cpp's scalar C.
2. **A contract** (`specs/`): what the result must be, stated against exact math. For example, each softmax output must be within a
   given distance of the true softmax.
3. **A proof** (`proofs/`): that the code meets the contract for every input it allows, not only for the inputs that were tested.

Rattle's checker accepts all 12 proofs. The Rattle code is then fuzzed against llama.cpp's own C, to check that it does the same job.

The long-term goal is a small engine that runs a real model of about 1B parameters on proven kernels. That engine doesn't exist yet.

## Kernels

| Kernel | What is proved about the result |
|---|---|
| [`f16_to_f32`](kernels/f16_to_f32) | Exact, for all 65,536 halves |
| [`dequantize_q6_k`](kernels/dequantize_q6_k) | Exact |
| [`dequantize_q4_k`](kernels/dequantize_q4_k) | The f32 nearest to the exact value |
| [`elementwise`](kernels/elementwise): add, mul, scale | The f32 nearest to the exact value, or an infinity if that is too large for an f32 |
| [`quantize_q8_k`](kernels/quantize_q8_k) | Each element is within 0.50004 of a quantization step (blocks whose largest element is at most 3.7e-37 become 0) |
| [`vec_dot_q4_k`](kernels/vec_dot_q4_k), [`vec_dot_q6_k`](kernels/vec_dot_q6_k) | Integer sums exact. Float rounding is about 1.2e-6 of the terms' total size, at n = 4096 |
| [`mul_row`](kernels/mul_row): raw GGUF row and f32 activations to one dot product | Within a stated bound: the 8-bit activations' loss (up to 0.4% of a block's largest one, each), plus rounding. The rounding alone is bounded separately, and more tightly |
| [`rope`](kernels/rope) | sin/cos table within 6.0e-8 for angles up to 131,072. Rotation within 1.8e-7 · (\|x0\| + \|x1\|) + 2^-148 |
| [`rms_norm`](kernels/rms_norm) | Within 2.7e-7 of the exact value's size at n = 4096 with llama.cpp's own steps, 6.0e-8 with f64 steps, plus 2^-149 |
| [`softmax`](kernels/softmax) | Within 2.4e-7 of the exact value's size at n = 4096, plus 2^-148, and in [0, 1]. With a mask and a scale, "exact" means the softmax of the scores after they are rounded to f32 |
| [`silu`](kernels/silu): SiLU, SwiGLU | SiLU: within 6.0e-8 of the exact value's size, plus 2^-149. SwiGLU: within 1.2e-7 of it, plus 2^-149 · (\|gate\| + 1), unless the result overflows to an infinity |

These are summaries, with numbers rounded up. The absolute terms such as 2^-149 (1.4e-45) matter only for results near the smallest floats, except in SwiGLU,
where a huge gate makes its term large. Most kernels have preconditions, such as finite inputs. Each
kernel's README states the full contract and why a real model meets it.

Every kernel is also proved to terminate, without a panic, an integer overflow or an index out of bounds. Float results can overflow to an infinity where a
kernel's contract says so.

## What this doesn't show

- **The proofs are about the Rattle code, not llama.cpp's C.** Fuzzing links the two. It is testing, not proof.
- Each kernel is within its own bound. That is not a proof that a model's output is correct, and how errors add up over a
  model is not covered.
- Everything here is scalar. llama.cpp usually runs SIMD versions of these kernels, which are neither proved nor compared.
- Speed was not measured, and no model has been run on these kernels.
- RoPE's frequencies are an input. Computing them is not proved. The KV cache is not covered either.
- You trust Rattle itself: its proof checker, its compiler, and its models of x86-64 and Linux.

## How the specs were checked

A proof is only as good as its spec, so each kernel also has:

- **Fuzzing** of the same source text that is proved, against llama.cpp's scalar code and exact or higher-precision arithmetic.
  Some kernels round differently from llama.cpp on purpose, and are then tested against their bounds.
- **Mutants**: broken versions that the spec should refuse. In SwiGLU they exposed two holes in the spec, since fixed.
- **A separate review** of all the contracts, in [`docs/SPEC_AUDIT.md`](docs/SPEC_AUDIT.md). It found a hole in `mul_row`'s contract, which allowed a wrong sign where
  terms cancel inside a block, and several claims in this README that were too strong. These are fixed since.
- **Proved evidence** that the spec refuses wrong outputs, and that realistic inputs meet the preconditions.

## Does RoPE drift matter?

llama.cpp builds each row of its RoPE table by multiplying a 32-bit angle repeatedly, so errors grow with position. With Llama 3 8B's
settings, the largest table error at 131,072 positions was 0.013. In our test on Llama 3.2 1B (largest error 0.008), the effect on the
output could not be told apart from last-digit rounding noise. So this is not evidence of a bug in llama.cpp. See
[`experiments/rope_effect`](experiments/rope_effect).

## Run it

You need Docker, clang, Python 3 and Perl. This was only run on an Apple silicon Mac.

```
./setup.sh                                                      # pinned sources and the Rattle image (several GB)
toolchain/rr NAME kernels --proved --build-only -o /tmp/x NAME  # prove one kernel, e.g. NAME = rope. Exit 0 = proved
kernels/NAME/fuzz/run.sh                                        # fuzz it against llama.cpp
```

If a proof is killed with exit 137, set `RR_MEM=3g`. More in [`docs/TOOLING.md`](docs/TOOLING.md), and the state of each kernel
in [`STATUS.md`](STATUS.md). The `check.sh` scripts need a native build of `antt`, which `setup.sh` doesn't make. They only help while
writing proofs.

## Credits

Claude agents wrote the kernels, specs and proofs. Rattle's checker verified the proofs.

`oracle/generated.inc`, `kernels/*/fuzz/` and `experiments/rope_effect/ops.patch` contain code from
[llama.cpp](https://github.com/ggml-org/llama.cpp), under the MIT license in [`LICENSES/llama.cpp-MIT.txt`](LICENSES/llama.cpp-MIT.txt).

## License

MIT, in [`LICENSE`](LICENSE). Code from llama.cpp keeps its own notice, as above.
