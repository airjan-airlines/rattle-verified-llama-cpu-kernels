// Reads the 65,536 answers of the Rattle kernel and compares bits with llama.cpp's scalar code.
#include "../../../oracle/oracle.h"
#include <stdio.h>
int main(void) {
  static uint32_t got[65537];
  size_t n = fread(got, 4, 65537, stdin);
  if (n != 65536) { printf("FAIL: %zu answers\n", n); return 1; }
  int bad = 0, nans = 0, nan_bits = 0;
  for (uint32_t h = 0; h < 65536; h++) {
    float want = ggml_compute_fp16_to_fp32((ggml_fp16_t)h); uint32_t w; memcpy(&w, &want, 4);
    float g; memcpy(&g, &got[h], 4);
    if (isnan(want)) { nans++; nan_bits += w != got[h]; if (!isnan(g)) { if (bad++ < 5) printf("%04x: got %08x, want a NaN\n", h, got[h]); } }
    else if (w != got[h]) { if (bad++ < 5) printf("%04x: got %08x, want %08x\n", h, got[h], w); }
  }
  printf("%s: 65536 halves, %d differ; %d NaNs, of which %d have other bits than upstream's\n", bad ? "FAIL" : "PASS", bad, nans, nan_bits);
  return bad != 0;
}
