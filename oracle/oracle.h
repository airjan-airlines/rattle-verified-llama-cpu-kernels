// llama.cpp's scalar kernels, for tests. Compile with -ffp-contract=off, or ARM fuses multiply and add.
#pragma once
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#define GGML_COMMON_DECL_C
#include "../third_party/llama.cpp/ggml/src/ggml-common.h"
#undef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define UNUSED(x) (void)(x)
#ifndef GGML_RESTRICT
#define GGML_RESTRICT restrict
#endif
typedef uint16_t ggml_fp16_t;
#define GGML_FP16_TO_FP32(x) ggml_compute_fp16_to_fp32(x)
#define GGML_CPU_FP16_TO_FP32(x) ggml_compute_fp16_to_fp32(x)
#include "generated.inc"
