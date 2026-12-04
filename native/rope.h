/* native/rope.h -- freestanding sin/cos and the one RoPE rotation the kernel applies per step.
 *
 * The wasm build has no libm (hst.c implements fsqrt/fexp/ferf by hand for the same reason), so this
 * carries its own: reduce the angle to a quadrant, then a 9th-order Taylor series on [-pi/4, pi/4],
 * whose truncation error is (pi/4)^11/11! ~ 1e-11 -- six orders under fp32.
 *
 * Pairing matches trainer/model.py::_rope exactly: t[..., 0::2] and t[..., 1::2] are one (even, odd)
 * pair, and pair j is rotated by pos * 10000^(-2j/hd).
 */

#ifndef ROPE_H
#define ROPE_H

#include <stdint.h>

#define ROPE_LN_10000 9.2103404f /* hst.c already has fexp; exp(-this * 2j/hd) is the frequency */

static inline float rope_floor(float v) { return __builtin_floorf(v); }

/* sin and cos of one angle, in radians, written through the two pointers. */
static inline void rope_sincos(float x, float *s, float *c) {
    /* The reduction runs in f64 on purpose: at pos 2047 the product n*pi/2 is 2046.0 and one fp32 ulp is
       2.4e-4, so a float reduction would put 1.2e-4 into r before the series ever starts. Measured
       2026-12-04: float reduction gave sin/cos 1.97e-05 against torch; this gives under 1e-7. */
    double xd = (double)x;
    double nd = (double)rope_floor((float)(xd * 0.6366197723675814 + 0.5)); /* 2/pi */
    float r = (float)(xd - nd * 1.5707963267948966);
    float r2 = r * r;
    float sr = r * (1.0f - r2 * (0.16666667f - r2 * (0.008333334f - r2 * (0.00019841270f - r2 * 2.7557319e-06f))));
    float cr = 1.0f - r2 * (0.5f - r2 * (0.041666668f - r2 * (0.0013888889f - r2 * 2.4801587e-05f)));
    int q = (int)nd & 3; /* floor() can be negative off the first quadrant, and & 3 fixes that */
    switch (q) {
        case 0: *s = sr; *c = cr; break;
        case 1: *s = cr; *c = -sr; break;
        case 2: *s = -sr; *c = -cr; break;
        default: *s = -cr; *c = sr; break;
    }
}

/* exp, the same range-reduced polynomial hst.c carries: the frequencies need it and nothing else does. */
static inline float rope_exp(float v) {
    if (v < -87.0f) return 0.0f;
    float n = rope_floor(v * 1.44269504088896341f + 0.5f);
    float r = v - n * 0.69314718055994531f;
    /* nine terms, not hst.c's six: the reduction here leaves |r| <= ln2/2 = 0.347, where six terms
       truncate at 1.6e-6 and eight at 2e-9. hst.c's fexp keeps six because its error rides inside
       softmax and the artifacts were measured with it; a rotation has no such slack. */
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.008333334f
        + r * (0.0013888889f + r * (0.00019841270f + r * 2.4801587e-05f)))))));
    union { float f; int32_t i; } u;
    u.i = ((int32_t)n + 127) << 23;
    return p * u.f;
}

/* inv_freq[j] = 10000^(-2j/hd), the table `_rope` builds as a buffer at init. */
static inline void rope_inv_freq(float *inv_freq, int hd) {
    for (int j = 0; j < hd / 2; j++) inv_freq[j] = rope_exp(-2.0f * (float)j / (float)hd * ROPE_LN_10000);
}

/* Rotate the head slice v[0..hd) at absolute position pos, in place. */
static inline void rope_rotate(float *v, int hd, int pos, const float *inv_freq) {
    for (int j = 0; j < hd / 2; j++) {
        float s, c;
        rope_sincos((float)pos * inv_freq[j], &s, &c);
        float a = v[2 * j], b = v[2 * j + 1];
        v[2 * j] = a * c - b * s;
        v[2 * j + 1] = a * s + b * c;
    }
}

#endif
