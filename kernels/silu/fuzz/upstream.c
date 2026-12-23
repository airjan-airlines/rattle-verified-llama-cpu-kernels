// Upstream's scalar SiLU at all 2^32 arguments, against an f64 reference, and beside a C transcription of the kernel
// (f64 inside, one rounding). upstream IN OUT also checks that transcription against the real kernel's outputs.
// clang -O2 -ffp-contract=off. expf and exp are this machine's libm.
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
// third_party/llama.cpp/ggml/src/ggml-cpu/vec.h, line 1097, verbatim
inline static float ggml_silu_f32(float x) {
    return x/(1.0f + expf(-x));
}
static float ours(float x) { double w = x; return (float)(w / (1.0 + exp(-w))); }
static float of(uint32_t b) { float x; memcpy(&x, &b, 4); return x; }
static uint32_t to(float x) { uint32_t b; memcpy(&b, &x, 4); return b; }
static double truth(double x) { return x < -700 ? x * exp(x) : x / (1.0 + exp(-x)); }
typedef struct { double rel, abs, lost, orel, oabs, gap; float rx, ax, lx, gx; uint64_t n, differ, flushed; } Sum;
#define N 10
static void *part(void *p) {
    Sum *s = p; uint64_t k = s->n; s->n = 0;
    for (uint64_t b = k; b < (1ull << 32); b += N) {
        float x = of((uint32_t)b); if (!isfinite(x)) continue;
        double t = truth(x), u = ggml_silu_f32(x), o = ours(x), e = fabs(u - t), f = fabs(o - t);
        s->n++; s->differ += to((float)u) != to((float)o);
        if (fabs(t) >= 0x1p-126) {
            if (u == 0) { s->flushed++; if (e > s->lost) s->lost = e, s->lx = x; }
            else { if (e / fabs(t) > s->rel) s->rel = e / fabs(t), s->rx = x; }
            if (f / fabs(t) > s->orel) s->orel = f / fabs(t);
        } else { if (e > s->abs) s->abs = e, s->ax = x; if (f > s->oabs) s->oabs = f; }
        if (u != 0 && fabs(t) >= 0x1p-126 && fabs(u - o) / fabs(t) > s->gap) s->gap = fabs(u - o) / fabs(t), s->gx = x;
    }
    return 0;
}
int main(int c, char **v) {
    if (c == 3) {
        FILE *a = fopen(v[1], "rb"), *o = fopen(v[2], "rb"); uint32_t n; uint64_t all = 0, bad = 0;
        while (fread(&n, 4, 1, a) == 1) {
            float *x = malloc(8 * n + 8), *y = malloc(8 * n + 8);
            if (fread(x, 4, 2 * n, a) != 2 * n || fread(y, 4, 2 * n, o) != 2 * n) return 1;
            for (uint32_t i = 0; i < n; i++) if (isfinite(x[i])) { all++; bad += to(ours(x[i])) != to(y[i]); }
            free(x); free(y);
        }
        printf("transcription against the kernel: %llu finite arguments, %llu differ in bits\n", all, bad); return 0;
    }
    Sum s[N] = {0}, w = {0}; pthread_t t[N];
    for (int i = 0; i < N; i++) s[i].n = i, pthread_create(&t[i], 0, part, &s[i]);
    for (int i = 0; i < N; i++) {
        pthread_join(t[i], 0); w.n += s[i].n; w.differ += s[i].differ; w.flushed += s[i].flushed;
#define MAX(f, at) if (s[i].f > w.f) w.f = s[i].f, w.at = s[i].at
        MAX(rel, rx); MAX(abs, ax); MAX(lost, lx); MAX(gap, gx);
        if (s[i].orel > w.orel) w.orel = s[i].orel;
        if (s[i].oabs > w.oabs) w.oabs = s[i].oabs;
    }
    printf("%llu finite arguments, all there are\n", w.n);
    printf("upstream, normal result that it doesn't flush: worst relative error 2^%.3f = %.3g at x = %.9g\n", log2(w.rel), w.rel, w.rx);
    printf("upstream, normal true value flushed to 0:      %llu arguments, worst absolute error %.3g at x = %.9g\n", w.flushed, w.lost, w.lx);
    printf("upstream, subnormal true value:                worst absolute error %.3g at x = %.9g\n", w.abs, w.ax);
    printf("f64 inside: worst relative error 2^%.4f, worst absolute 2^%.4f\n", log2(w.orel), log2(w.oabs));
    printf("the two differ in bits at %llu arguments (%.2f%%), by at most 2^%.3f relative (x = %.9g) where neither is 0\n", w.differ, 100.0 * w.differ / w.n, log2(w.gap), w.gx);
}
