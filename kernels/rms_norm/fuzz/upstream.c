// The scalar loops of ggml_compute_forward_rms_norm_f32 (ggml-cpu/ops.cpp) and ggml_vec_scale_f32 (vec.h), copied.
// upstream IN OUT: the same cases as the harness; writes the plain and then the fused result of each.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef double ggml_float;
static float scale_of(int64_t ne00, const float * x, float eps) {
    ggml_float sum = 0.0;
    for (int64_t i00 = 0; i00 < ne00; i00++) sum += (ggml_float)(x[i00] * x[i00]);
    const float mean  = sum/ne00;
    const float scale = 1.0f/sqrtf(mean + eps);
    return scale;
}
static void plain(int64_t ne00, float * y, const float * x, float eps) {
    const float scale = scale_of(ne00, x, eps);
    memcpy(y, x, ne00 * sizeof(float));
    for (int64_t i = 0; i < ne00; ++i) y[i] *= scale;
}
static void fused(int64_t ne00, float * y, const float * x, const float * w, float eps) {
    const float scale = scale_of(ne00, x, eps);
    for (int64_t i00 = 0; i00 < ne00; i00++) y[i00] = x[i00] * scale * w[i00];
}
int main(int c, char ** v) {
    FILE * in = fopen(v[1], "rb"), * out = fopen(v[2], "wb"); uint32_t n; float eps;
    while (fread(&n, 4, 1, in) == 1) {
        float * x = malloc(4 * n), * w = malloc(4 * n), * y = malloc(4 * n);
        if (fread(&eps, 4, 1, in) != 1 || fread(x, 4, n, in) != n || fread(w, 4, n, in) != n) return 1;
        plain(n, y, x, eps); fwrite(y, 4, n, out);
        fused(n, y, x, w, eps); fwrite(y, 4, n, out);
        free(x); free(w); free(y);
    }
    return fclose(out);
}
