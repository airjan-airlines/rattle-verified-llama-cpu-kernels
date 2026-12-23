// Writes cases for the harness, and what the oracle says of them.
// gen SEED COUNT CASES EXPECTED ; EXPECTED holds, for each block, the oracle's two integer sums, and for each row
// its result. The integer sums come from one-block runs of the oracle with d = dy = 1 and the other scale 0,
// where every step is exact: each aux32 is below 2^24, and so is the total for all but the most extreme blocks,
// for which this file's own sum over `dequantize_row_q4_K`'s decoding is used as well.
#include "../../../oracle/oracle.h"
#include <stdio.h>
#include <stdlib.h>
static uint64_t st;
static uint32_t rnd(void) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st >> 32; }
static uint16_t half(int kind) {
  switch (kind) {
    case 0: return 0;                                    // zero
    case 1: return 0x8000;
    case 2: return (rnd() & 0x8000) | (rnd() % 0x400);   // subnormal
    case 3: return (rnd() & 0x8000) | 0x7bff;            // largest
    case 4: return 0x1000 | (rnd() & 0x83ff);            // like a real model's: about 5e-4
    default: { uint16_t h; do h = rnd(); while ((h & 0x7c00) == 0x7c00); return h; }
  }
}
static int32_t isum(const block_q4_K *x, const block_q8_K *y) {
  // By the decoder, with d = 1 and dmin = 0, where each weight is a whole number.
  block_q4_K z = *x; z.d = 0x3c00; z.dmin = 0; float w[256]; dequantize_row_q4_K(&z, w, 256);
  int32_t s = 0; for (int i = 0; i < 256; i++) s += (int32_t)w[i] * y->qs[i]; return s;
}
static int32_t msum(const block_q4_K *x, const block_q8_K *y) {
  block_q4_K z = *x; z.d = 0; z.dmin = 0xbc00; float w[256]; dequantize_row_q4_K(&z, w, 256);
  int32_t s = 0; for (int j = 0; j < 16; j++) s += (int32_t)w[16*j] * y->bsums[j]; return s;
}
int main(int argc, char **argv) {
  st = 0x9e3779b97f4a7c15u ^ strtoull(argv[1], 0, 0) * 0x100000001b3u; long count = atol(argv[2]);
  FILE *in = fopen(argv[3], "wb"), *ex = fopen(argv[4], "wb"); long checked = 0;
  for (int i = 0; i < 20; i++) rnd();
  for (long t = 0; t < count; t++) {
    static const uint32_t sizes[] = {0, 1, 1, 1, 2, 3, 4, 8, 16, 16};
    uint32_t nb = sizes[rnd() % 10]; int style = rnd() % 8, dk = rnd() % 8, mk = rnd() % 8;
    static block_q4_K x[16]; static block_q8_K y[16]; memset(x, 0, sizeof x); memset(y, 0, sizeof y);
    for (uint32_t b = 0; b < nb; b++) {
      for (size_t i = 0; i < 12; i++) x[b].scales[i] = style == 1 ? 255 : style == 2 ? 0 : rnd();
      for (size_t i = 0; i < 128; i++) x[b].qs[i] = style == 1 || style == 3 ? 255 : rnd();
      x[b].d = half(dk); x[b].dmin = half(mk);
      if (style == 4) { // a real quantization
        float f[256]; double size = pow(10, (int)(rnd() % 7) - 3);
        for (int i = 0; i < 256; i++) f[i] = (float)(size * ((int32_t)rnd() / 2147483648.0));
        quantize_row_q8_K_ref(f, &y[b], 256);
      } else {
        for (int i = 0; i < 256; i++) y[b].qs[i] = style == 1 ? -128 : style == 5 ? (rnd() & 1 ? 127 : -128) : style == 6 && b % 2 ? 0 : (int8_t)rnd();
        for (int j = 0; j < 16; j++) { int s = 0; for (int i = 0; i < 16; i++) s += y[b].qs[16*j+i]; y[b].bsums[j] = s; }
        switch (rnd() % 6) {
          case 0: y[b].d = 0; break;
          case 1: y[b].d = 0x1p64f; break;
          case 2: y[b].d = -0x1p-149f; break;
          case 3: y[b].d = ldexpf(1 + (rnd() & 0x7fffff) * 0x1p-23f, (int)(rnd() % 212) - 148) * (rnd() & 1 ? 1 : -1); break;
          default: y[b].d = ldexpf(1 + (rnd() & 0x7fffff) * 0x1p-23f, -(int)(rnd() % 12)) * (rnd() & 1 ? 1 : -1);
        }
      }
    }
    fwrite(&nb, 4, 1, in);
    for (uint32_t b = 0; b < nb; b++) {
      float d = GGML_FP16_TO_FP32(x[b].d), m = GGML_FP16_TO_FP32(x[b].dmin);
      fwrite(&d, 4, 1, in); fwrite(&m, 4, 1, in); fwrite(x[b].scales, 1, 12, in); fwrite(x[b].qs, 1, 128, in);
      fwrite(&y[b].d, 4, 1, in); fwrite(y[b].qs, 1, 256, in); fwrite(y[b].bsums, 2, 16, in);
      int32_t q = isum(&x[b], &y[b]), s = msum(&x[b], &y[b]);
      // The kernel itself, where a float holds the sums exactly
      block_q4_K z = x[b]; block_q8_K v = y[b]; float r; v.d = 1;
      z.d = 0x3c00; z.dmin = 0; ggml_vec_dot_q4_K_q8_K_generic(256, &r, 0, &z, 0, &v, 0, 1);
      if (abs(q) < 1 << 23) { checked++; if (r != (float)q) { printf("the oracle disagrees with the decoder: quants\n"); return 1; } }
      z.d = 0; z.dmin = 0xbc00; ggml_vec_dot_q4_K_q8_K_generic(256, &r, 0, &z, 0, &v, 0, 1);
      if (r != (float)s) { printf("the oracle disagrees with the decoder: mins\n"); return 1; }
      fwrite(&q, 4, 1, ex); fwrite(&s, 4, 1, ex);
    }
    float r = 0; ggml_vec_dot_q4_K_q8_K_generic(256 * nb, &r, 0, x, 0, y, 0, 1);
    fwrite(&r, 4, 1, ex);
  }
  fclose(in); fclose(ex);
  printf("wrote %ld cases; %ld blocks' quants_sum also read off the kernel\n", count, checked);
  return 0;
}
