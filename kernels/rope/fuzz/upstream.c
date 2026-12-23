// llama.cpp's scalar loops, copied from ggml/src/ggml-cpu/ops.cpp: `rope_yarn` with ext_factor 0, `ggml_rope_cache_init`
// and `rotate_pairs`. The changes: the template became f32, and names have the prefix `up_`.
#include <math.h>
#include <stdint.h>

static void rope_yarn(float theta_extrap, float freq_scale, float mscale, float * cos_theta, float * sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    *cos_theta = cosf(theta) * mscale;
    *sin_theta = sinf(theta) * mscale;
}

void up_cache_init(float theta_base, float freq_scale, const float * freq_factors, int64_t ne0, float mscale,
     float * cache, float sin_sign, float theta_scale) {
    float theta = theta_base;
    for (int64_t i0 = 0; i0 < ne0; i0 += 2) {
        const float ff = freq_factors ? freq_factors[i0/2] : 1.0f;
        rope_yarn(theta/ff, freq_scale, mscale, &cache[i0 + 0], &cache[i0 + 1]);
        cache[i0 + 1] *= sin_sign;
        theta *= theta_scale;
    }
}

float up_theta_scale(float freq_base, int n_dims) { return powf(freq_base, -2.0f/n_dims); }

void up_rotate_pairs(const int64_t n, const int64_t n_offset, const float * cache, const float * src_data, float * dst_data, const int scale) {
  for (int64_t i0 = 0; i0 < n; i0 += 2) {
    const int64_t ic = i0/scale; // hack for GGML_ROPE_TYPE_NORMAL, where we need ic = i0; for all other cases, ic = i0/2

    const float cos_theta = cache[i0 + 0];
    const float sin_theta = cache[i0 + 1];

    const float * const src = src_data + ic;
    float * dst             = dst_data + ic;

    const float x0 = src[0];
    const float x1 = src[n_offset];

    dst[0]        = x0*cos_theta - x1*sin_theta;
    dst[n_offset] = x0*sin_theta + x1*cos_theta;
  }
}
