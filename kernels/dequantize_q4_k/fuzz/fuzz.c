// fuzz gen SEED IN [few]: writes cases (with `few`, about 2,500 blocks, for mutants). fuzz check IN GOT: compares the answers with llama.cpp's, by bits, and with exact
// arithmetic. With -DQ6 this is for q6_K, else for q4_K. All halves are finite, as the contract demands.
#include "../../../oracle/oracle.h"
#include <stdio.h>
#include <stdlib.h>
#ifdef Q6
typedef block_q6_K block;
#define UPSTREAM dequantize_row_q6_K
#define HALVES 1
static uint8_t * half(uint8_t * b, int i) { (void)i; return b + 208; }
#else
typedef block_q4_K block;
#define UPSTREAM dequantize_row_q4_K
#define HALVES 2
static uint8_t * half(uint8_t * b, int i) { return b + 2 * i; }
#endif
static uint64_t s;
static uint32_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
static const uint16_t special[] = {0, 0x8000, 1, 0x8001, 0x3ff, 0x83ff, 0x400, 0x8400, 0x7bff, 0xfbff, 0x3c00, 0xbc00, 0x3555};
#define NS ((int)(sizeof special / sizeof *special))
static uint16_t finite(void) { uint16_t h; do h = rnd() % 5 ? rnd() : special[rnd() % NS]; while ((h >> 10 & 31) == 31); return h; }
static void put_half(uint8_t * b, int i, uint16_t h) { half(b, i)[0] = h & 255; half(b, i)[1] = h >> 8; }
// fill: 0 random, 1 all ones, 2 zeros, 3 0x80, 4 0x7f, 5 one random byte everywhere
static void fill(uint8_t * b, int how) {
    int one = rnd() & 255;
    for (size_t i = 0; i < sizeof(block); i++) b[i] = how == 0 ? rnd() : how == 1 ? 255 : how == 2 ? 0 : how == 3 ? 128 : how == 4 ? 127 : one;
    for (int i = 0; i < HALVES; i++) put_half(b, i, finite());
}
static void row(FILE * f, uint8_t * b, uint32_t nb) { fwrite(&nb, 4, 1, f); fwrite(b, sizeof(block), nb, f); }
// The exact value from the packed bytes, by the GGUF layout. A double holds it: a multiple of 2^-24 below 2^28.
static double decode(const uint8_t * h) {
    int v = h[0] | h[1] << 8, e = v >> 10 & 31, t = v & 1023; double r = e ? ldexp(1024 + t, e - 25) : ldexp(t, -24); return v >> 15 ? -r : r; }
static double exact(const uint8_t * b, int k) {
#ifdef Q6
    int g = k / 128, r = k % 128, low = b[64 * g + r % 64], high = b[128 + 32 * g + r % 32];
    int q = (r < 64 ? low & 15 : low >> 4) + (high >> 2 * (r / 32) & 3) * 16;
    return decode(b + 208) * (int8_t)b[192 + k / 16] * (q - 32);
#else
    const uint8_t * p = b + 4; int j = k / 32;
    int sc = j < 4 ? p[j] & 63 : (p[j + 4] & 15) + (p[j - 4] >> 6) * 16, m = j < 4 ? p[j + 4] & 63 : (p[j + 4] >> 4) + (p[j] >> 6) * 16;
    int v = b[16 + k / 64 * 32 + k % 32], q = k % 64 < 32 ? v & 15 : v >> 4;
    return decode(b) * sc * q - decode(b + 2) * m;
#endif
}
int main(int argc, char ** argv) {
    static uint8_t b[1 << 20];
    int few = argc == 5; if (argc >= 4 && !strcmp(argv[1], "gen")) {
        s = strtoull(argv[2], 0, 10) * 0x9e3779b97f4a7c15u + 1; FILE * f = fopen(argv[3], "wb");
        row(f, b, 0);
        // each special half (and pair of them) with each filling
        for (int i = 0; i < NS; i++) for (int j = 0; j < (HALVES == 2 ? NS : 1); j++) for (int how = 0; how < 5; how++) {
            fill(b, how); put_half(b, 0, special[i]); if (HALVES == 2) put_half(b, 1, special[j]); row(f, b, 1); }
        // each finite half as d (and as dmin), with random bytes, 64 blocks to a row
        for (int i = 0; i < HALVES; i++) { uint32_t n = 0;
            for (uint32_t h = 0; h < 65536; h++) if ((h >> 10 & 31) != 31 && (!few || h % 61 == 0)) {
                fill(b + n * sizeof(block), 0); put_half(b + n * sizeof(block), i, h); if (++n == 64) { row(f, b, n); n = 0; } } }
        // rows of 1 to 40 blocks of any filling
        for (int c = 0; c < (few ? 20 : 400); c++) { uint32_t nb = 1 + rnd() % 40; for (uint32_t i = 0; i < nb; i++) fill(b + i * sizeof(block), rnd() % 6); row(f, b, nb); }
        return fclose(f);
    }
    FILE * in = fopen(argv[2], "rb"), * got = fopen(argv[3], "rb"); uint32_t nb; static block x[1024]; static float y[1024 * 256], g[1024 * 256];
    long rows = 0, blocks = 0, numbers = 0, differ = 0, wrong = 0, inexact = 0, zeros = 0, minus = 0; double worst = 0; int shown = 0;
    while (fread(&nb, 4, 1, in) == 1) {
        if (fread(x, sizeof(block), nb, in) != nb || fread(g, 4, nb * 256, got) != nb * 256) { puts("FAIL: short file"); return 1; }
        UPSTREAM(x, y, nb * 256); rows++; blocks += nb;
        for (uint32_t i = 0; i < nb * 256; i++) { uint32_t p, q; memcpy(&p, y + i, 4); memcpy(&q, g + i, 4); numbers++;
            double e = exact((uint8_t *)(x + i / 256), i % 256); int bad = p != q, off = g[i] != (float)e;
            differ += bad; wrong += off; inexact += (double)(float)e != e; zeros += e == 0; minus += e == 0 && p >> 31;
            if (e != 0 && !off) { double r = fabs((g[i] - e) / e); if (r > worst) worst = r; }
            if ((bad || off) && !shown++) printf("first: row %ld, %u blocks, number %u: got %08x (%a), llama.cpp %08x, exact %a\n", rows - 1, nb, i, q, g[i], p, e); }
    }
    if (fgetc(got) != EOF) { puts("FAIL: more answers than numbers"); return 1; }
    printf("%s: %ld rows, %ld blocks, %ld numbers; %ld differ from llama.cpp in a bit, %ld are not the exact value rounded; %ld exact values are no f32; worst relative error %.4f * 2^-24; %ld zeros, %ld of them -0 upstream\n",
        differ || wrong ? "FAIL" : "PASS", rows, blocks, numbers, differ, wrong, inexact, worst * 16777216, zeros, minus);
    return differ || wrong;
}
