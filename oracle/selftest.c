// Checks the oracle against independent decoders, so that a bad extraction can't pass as a reference.
#include "oracle.h"
#include <stdio.h>
#include <stdlib.h>
static double half(uint16_t h) {
  int e = h >> 10 & 31, m = h & 1023; double s = h >> 15 ? -1 : 1;
  if (e == 31) return m ? NAN : s * INFINITY;
  return s * (e ? ldexp(1024 + m, e - 25) : ldexp(m, -24));
}
static uint64_t st = 0x9e3779b97f4a7c15u;
static uint32_t rnd(void) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st >> 32; }
static void fill(void *p, size_t n) { for (size_t i = 0; i < n; i++) ((uint8_t *)p)[i] = rnd(); }
static int bad = 0;
#define CHECK(c, ...) do { if (!(c)) { if (bad++ < 10) { printf(__VA_ARGS__); puts(""); } } } while (0)
int main(void) {
  for (int h = 0; h < 65536; h++) {
    float f = ggml_compute_fp16_to_fp32(h); double d = half(h);
    CHECK(isnan(d) ? isnan(f) : f == d && !signbit(f) == !signbit(d), "half %04x: %g %g", h, f, d);
  }
  double worst4 = 0, worst6 = 0, worstq = 0;
  for (int t = 0; t < 20000; t++) {
    enum { NB = 4, N = NB * 256 };
    float x[N]; block_q8_K y[NB]; memset(y, 0, sizeof y);
    double size = pow(10, (int)(rnd() % 9) - 4);
    for (int i = 0; i < N; i++) x[i] = (float)(size * ((int32_t)rnd() / 2147483648.0));
    quantize_row_q8_K_ref(x, y, N);
    for (int b = 0; b < NB; b++) {
      for (int j = 0; j < 16; j++) { int s = 0; for (int i = 0; i < 16; i++) s += y[b].qs[16*j+i]; CHECK(s == y[b].bsums[j], "bsums"); }
      for (int i = 0; i < 256; i++) { double e = fabs((double)y[b].d * y[b].qs[i] - x[256*b+i]) / fabs(y[b].d); if (e > worstq) worstq = e; }
    }
    block_q4_K a[NB]; block_q6_K c[NB]; fill(a, sizeof a); fill(c, sizeof c);
    for (int b = 0; b < NB; b++) { a[b].d = 0x1000 | (a[b].d & 0x83ff); a[b].dmin = 0x1000 | (a[b].dmin & 0x83ff); c[b].d = 0x1000 | (c[b].d & 0x83ff); }
    float w4[N], w6[N], r4, r6;
    dequantize_row_q4_K(a, w4, N); dequantize_row_q6_K(c, w6, N);
    ggml_vec_dot_q4_K_q8_K_generic(N, &r4, 0, a, 0, y, 0, 1); ggml_vec_dot_q6_K_q8_K_generic(N, &r6, 0, c, 0, y, 0, 1);
    double s4 = 0, s6 = 0, m4 = 0, m6 = 0;
    for (int i = 0; i < N; i++) { double v = (double)y[i/256].d * y[i/256].qs[i%256]; s4 += w4[i]*v; m4 += fabs(w4[i]*v); s6 += w6[i]*v; m6 += fabs(w6[i]*v); }
    double e4 = fabs(r4 - s4) / m4, e6 = fabs(r6 - s6) / m6;
    if (e4 > worst4) worst4 = e4;
    if (e6 > worst6) worst6 = e6;
  }
  CHECK(worstq <= 0.501, "q8_K error"); CHECK(worst4 < 1e-5, "q4 dot"); CHECK(worst6 < 1e-5, "q6 dot");
  printf("halves: all 65536; dot error / sum|terms|: q4_K %.2e, q6_K %.2e; q8_K error in steps %.6f; failures %d\n", worst4, worst6, worstq, bad);
  return bad != 0;
}
