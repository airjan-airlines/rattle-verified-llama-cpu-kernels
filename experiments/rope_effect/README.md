# Does the drift of llama.cpp's RoPE table change a model's output?

Not measurably here. Llama 3.2 1B Instruct Q4_K_M, llama.cpp's CPU backend on an Apple M4, text from Moby Dick.
KL is from the logits with an exact (f64) table. "Noise" is the exact table with each entry moved by up to 2^-23 of itself.

| Table | mean KL, copy 130,000 positions away (200 places) | mean KL, 7168 tokens of plain text (400 places) |
|---|---|---|
| llama.cpp | 0.0052 | 0.0055 |
| noise | 0.0049 to 0.0065 (3 seeds) | 0.0051 (1 seed) |
| llama.cpp's drift x10 / x30 / x100 | 0.0063 / 0.0083 / 0.036 | not run |

- In the first test the second half of 2048 tokens repeats the first, and its positions are moved on by 129,000. It is not
  a full 131,072-token context, which was not run.
- The noise floor is high, probably because activations are rounded to 8 bits. A smaller effect could hide under it.
- One model, one text, one machine.

Largest table error (`drift.c`, macOS math library):

| Settings | llama.cpp's repeated product | each angle directly in f32 |
|---|---|---|
| Llama 3.2 1B, 131,072 positions | 0.0078 | 0.0062 |
| Llama 3 8B sizes, 131,072 | 0.013 | 0.0062 |
| dim 128, base 10000, 131,072 | 0.021 | 0.0077 |
| Llama 2 7B, 4,096 | 0.00063 | 0.00024 |

`ops.patch` is the change to llama.cpp. The build and the model (bartowski/Llama-3.2-1B-Instruct-GGUF, Q4_K_M) were in `build/rope_effect`, which is not in git.
