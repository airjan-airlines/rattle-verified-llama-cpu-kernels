// fuzz gen SEED CASES > in ; fuzz check in out
// The three loops are the scalar ones of third_party/llama.cpp/ggml/src/ggml-cpu/vec.h (lines 89, 127 and 736).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void ggml_vec_add_f32(const int n, float *z, const float *x, const float *y) { int i = 0; for (; i < n; ++i) { z[i] = x[i] + y[i]; } }
static void ggml_vec_mul_f32(const int n, float *z, const float *x, const float *y) { for (int i = 0; i < n; ++i) z[i]  = x[i]*y[i];   }
static void ggml_vec_scale_f32(const int n, float *y, const float v) { for (int i = 0; i < n; ++i) y[i] *= v;          }

// add, mul, scale, z = z + y, z = z * y, z = x + z, z = x * z
#define OPS 7

static uint64_t s;
static uint32_t rnd(void) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 32); }
static const uint32_t special[] = {
    0x00000000, 0x80000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, // zeros, 1, -1, 0.5, 2
    0x00000001, 0x80000001, 0x007fffff, 0x807fffff, 0x00800000, 0x80800000, // least, largest subnormal, least normal
    0x7f7fffff, 0xff7fffff, 0x7f000000, 0xff000000,                         // largest, 2^127
    0x7f800000, 0xff800000,                                                 // infinities
    0x7fc00000, 0xffc00001, 0x7f800001, 0xffbfffff,                         // quiet and signaling NaN
    0x33800000, 0x33800001, 0x34000000, 0x3f7fffff, 0x3f800001,             // near the ties of 1
    0x73000000, 0x72ffffff, 0xf3000000,                                     // half an ulp of the largest: the edge of overflow
    0x5f800000, 0x1f800000, 0x1f7fffff, 0x20000000, 0x00000003, 0x80000003,
};
#define COUNT (sizeof special / sizeof *special)
static uint32_t pick(void) {
    uint32_t r = rnd();
    switch (r % 4) {
    case 0: return special[rnd() % COUNT];
    case 1: return rnd();                                                // any bits
    default: return (rnd() & 0x807fffff) | ((117 + rnd() % 20) << 23);   // of moderate size
    }
}
static void put(uint32_t w) { fwrite(&w, 4, 1, stdout); }
static uint32_t *load(const char *path, size_t *words) {
    FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    uint32_t *p = malloc(n + 4); *words = fread(p, 4, n / 4, f); fclose(f); return p;
}
static int is_nan(uint32_t w) { return (w & 0x7fffffff) > 0x7f800000; }

int main(int argc, char **argv) {
    if (!strcmp(argv[1], "gen")) {
        s = strtoull(argv[2], 0, 0) | 1;
        // Each pair of special values, for each operation, 36 to a case.
        for (uint32_t op = 0; op < OPS; op++) for (size_t a = 0; a < COUNT; a++) {
            put(op); put(COUNT); put(special[a]);
            for (size_t i = 0; i < COUNT; i++) put(special[a]);
            for (size_t i = 0; i < COUNT; i++) put(op >= 2 ? special[a] : special[i]);
            for (size_t i = 0; i < COUNT; i++) put(op >= 2 ? special[i] : pick());
        }
        // Each length from 0 to 70 for each operation, over and over.
        for (long c = 0; c < atol(argv[3]); c++) {
            uint32_t op = c % OPS, n = (c / OPS) % 71;
            put(op); put(n); put(pick());
            for (uint32_t i = 0; i < 3 * n; i++) put(pick());
        }
        return 0;
    }
    size_t in_words, out_words, at = 0, out = 0;
    uint32_t *in = load(argv[2], &in_words), *got = load(argv[3], &out_words);
    long cases = 0, elements[OPS] = {0}, wrong = 0, nans = 0, infinities = 0, subnormals = 0, payloads = 0;
    while (at < in_words) {
        uint32_t op = in[at], n = in[at + 1]; float v, x[128], y[128], z[128];
        memcpy(&v, in + at + 2, 4); memcpy(x, in + at + 3, 4 * n); memcpy(y, in + at + 3 + n, 4 * n); memcpy(z, in + at + 3 + 2 * n, 4 * n);
        if (op == 0) ggml_vec_add_f32(n, z, x, y); else if (op == 1) ggml_vec_mul_f32(n, z, x, y); else if (op == 2) ggml_vec_scale_f32(n, z, v);
        else if (op == 3) ggml_vec_add_f32(n, z, z, y); else if (op == 4) ggml_vec_mul_f32(n, z, z, y);
        else if (op == 5) ggml_vec_add_f32(n, z, x, z); else ggml_vec_mul_f32(n, z, x, z);
        for (uint32_t i = 0; i < n; i++, out++) {
            uint32_t want; memcpy(&want, z + i, 4);
            uint32_t have = out < out_words ? got[out] : 0xdeadbeef;
            elements[op]++; nans += is_nan(want); infinities += (want & 0x7fffffff) == 0x7f800000;
            subnormals += (want & 0x7f800000) == 0 && (want & 0x7fffffff) != 0;
            if (want != have && is_nan(want) && is_nan(have)) payloads++;
            else if (want != have && wrong++ < 5) printf("case %ld op %u n %u i %u: want %08x have %08x\n", cases, op, n, i, want, have);
        }
        at += 3 + 3 * n; cases++;
    }
    if (out != out_words) { printf("output has %zu words, not %zu\n", out_words, out); wrong++; }
    printf("%ld cases; elements: add %ld, mul %ld, scale %ld, in place: add %ld %ld, mul %ld %ld; NaN %ld, infinite %ld, subnormal %ld; NaN with other bits %ld; wrong %ld\n",
        cases, elements[0], elements[1], elements[2], elements[3], elements[5], elements[4], elements[6], nans, infinities, subnormals, payloads, wrong);
    return wrong != 0;
}
