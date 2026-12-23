// Writes cases for the harness, and what the oracle says of them: gen SEED COUNT CASES EXPECTED
// EXPECTED holds, for each block, its integer sum by the oracle's decoder, and for each row the oracle's result.
// The integer sum is also read off the oracle's kernel, with d = dy = 1, where a float holds each step exactly.
// The first 6 rows are fixed: no blocks, the largest sums of each sign, and 3 of single places.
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
int main(int argc, char **argv) {
  st = 0x9e3779b97f4a7c15u ^ strtoull(argv[1], 0, 0) * 0x100000001b3u; long count = atol(argv[2]);
  FILE *in = fopen(argv[3], "wb"), *ex = fopen(argv[4], "wb"); long checked = 0, blocks = 0; int32_t low = 0, high = 0;
  for (int i = 0; i < 20; i++) rnd();
  for (long t = 0; t < count; t++) {
    static const uint32_t sizes[] = {0, 1, 1, 1, 2, 3, 4, 8, 16, 16};
    uint32_t nb = sizes[rnd() % 10]; int style = rnd() % 9, dk = rnd() % 8, yk = rnd() % 6;
    if (t < 6) { nb = t > 0; style = t == 1 ? 1 : t == 2 ? 2 : 7; dk = 4; yk = 5; }
    static block_q6_K x[16]; static block_q8_K y[16]; memset(x, 0, sizeof x); memset(y, 0, sizeof y);
    for (uint32_t b = 0; b < nb; b++) {
      // 1: quants -32, scales -128, activations -128: the sum is -2^27. 2: the same with 127, the largest above 0.
      // 3: quants 31 and scales 127 or -128. 5: each of the three at one end or the other. 7: one place alone counts.
      for (int i = 0; i < 128; i++) x[b].ql[i] = style == 1 || style == 2 ? 0 : style == 3 ? 255 : style == 5 ? (rnd() & 1) * 255 : rnd();
      for (int i = 0; i < 64; i++) x[b].qh[i] = style == 1 || style == 2 ? 0 : style == 3 ? 255 : style == 5 ? (rnd() & 1) * 255 : rnd();
      for (int i = 0; i < 16; i++) x[b].scales[i] = style == 1 || style == 2 ? -128 : style == 3 || style == 5 ? (rnd() & 1 ? 127 : -128) : style == 6 && rnd() % 2 ? 0 : (int8_t)rnd();
      if (style == 5) for (int i = 0; i < 128; i++) { if (rnd() & 1) x[b].ql[i] ^= 15; }
      x[b].d = half(dk);
      if (style == 4) { // a real quantization
        float f[256]; double size = pow(10, (int)(rnd() % 7) - 3);
        for (int i = 0; i < 256; i++) f[i] = (float)(size * ((int32_t)rnd() / 2147483648.0));
        quantize_row_q8_K_ref(f, &y[b], 256);
      } else {
        int only = t == 3 ? 0 : t == 4 ? 255 : rnd() % 256;
        for (int i = 0; i < 256; i++) y[b].qs[i] = style == 1 ? -128 : style == 2 ? 127 : style == 5 ? (rnd() & 1 ? 127 : -128)
          : style == 7 ? (i == only ? (rnd() & 1 ? 1 : -1) : 0) : (int8_t)rnd();
        switch (yk) {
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
      float d = GGML_FP16_TO_FP32(x[b].d);
      fwrite(&d, 4, 1, in); fwrite(x[b].ql, 1, 128, in); fwrite(x[b].qh, 1, 64, in); fwrite(x[b].scales, 1, 16, in);
      fwrite(&y[b].d, 4, 1, in); fwrite(y[b].qs, 1, 256, in);
      block_q6_K z = x[b]; block_q8_K v = y[b]; float w[256], r; z.d = 0x3c00; v.d = 1; dequantize_row_q6_K(&z, w, 256);
      int64_t s = 0, lanes[8] = {0}, run = 0; int exact = 1;
      for (int i = 0; i < 256; i++) { s += (int64_t)w[i] * v.qs[i]; lanes[i % 8] += (int64_t)w[i] * v.qs[i]; }
      for (int l = 0; l < 8; l++) { run += lanes[l]; if (llabs(lanes[l]) > 1 << 24 || llabs(run) > 1 << 24) exact = 0; }
      if (s < low) low = s;
      if (s > high) high = s;
      blocks++;
      ggml_vec_dot_q6_K_q8_K_generic(256, &r, 0, &z, 0, &v, 0, 1);
      if (exact) { checked++; if (r != (float)s) { printf("the oracle disagrees with its decoder\n"); return 1; } }
      int32_t q = s; fwrite(&q, 4, 1, ex);
    }
    float r = 0; ggml_vec_dot_q6_K_q8_K_generic(256 * nb, &r, 0, x, 0, y, 0, 1);
    fwrite(&r, 4, 1, ex);
  }
  fclose(in); fclose(ex);
  printf("wrote %ld rows, %ld blocks with sums from %d to %d; %ld sums also read off the oracle's kernel\n", count, blocks, low, high, checked);
  return 0;
}
