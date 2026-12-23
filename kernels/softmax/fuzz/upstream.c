// upstream IN OUT: llama.cpp's scalar path on the cases of check.py, output laid out as the harness does.
// clang -O2 -ffp-contract=off. expf is this machine's libm. No ALiBi bias (slope 1) and no sinks.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef double ggml_float;
#define MAX(a, b) ((a) > (b) ? (a) : (b))
// vec.h: ggml_vec_max_f32 without Accelerate
static void ggml_vec_max_f32(const int n, float * s, const float * x) {
    float max = -INFINITY;
    for (int i = 0; i < n; ++i) {
        max = MAX(max, x[i]);
    }
    *s = max;
}
// vec.cpp, l.740: the loop after the SIMD ones, verbatim
static ggml_float ggml_vec_soft_max_f32(const int n, float * y, const float * x, float max) {
    int i = 0;
    ggml_float sum = 0;
    for (; i < n; ++i) {
        float val = expf(x[i] - max);
        sum += (ggml_float)val;
        y[i] = val;
    }
    return sum;
}
static void ggml_vec_scale_f32(const int n, float * y, const float v) {
    for (int i = 0; i < n; ++i) {
        y[i] *= v;
    }
}
static void row(int n, float *dp, float *wp) {
    float max = -INFINITY;
    ggml_vec_max_f32(n, &max, wp);
    ggml_float sum = ggml_vec_soft_max_f32(n, dp, wp, max);
    sum = 1.0/sum;
    ggml_vec_scale_f32(n, dp, sum);
}
int main(int c, char **v) {
    if (c != 3) return 2;
    FILE *a = fopen(v[1], "rb"), *o = fopen(v[2], "wb"); uint32_t n; float scale;
    while (fread(&n, 4, 1, a) == 1) {
        float *x = malloc(4 * n + 4), *m = malloc(4 * n + 4), *w = malloc(4 * n + 4), *y = malloc(4 * n + 4);
        if (fread(&scale, 4, 1, a) != 1 || fread(x, 4, n, a) != n || fread(m, 4, n, a) != n) return 1;
        row(n, y, x); fwrite(y, 4, n, o);
        memcpy(w, x, 4 * n); ggml_vec_scale_f32(n, w, scale);
        for (uint32_t i = 0; i < n; ++i) w[i] += 1.0f*m[i];
        row(n, y, w); fwrite(w, 4, n, o); fwrite(y, 4, n, o);
        free(x); free(m); free(w); free(y);
    }
    return fclose(o);
}
