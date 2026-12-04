/* native stand-in for <wasm_simd128.h>: exactly the operations wasm/hst.c uses, on SSE2.
 *
 * Keeping the kernel in one file means the native decoder and the wasm page run the same arithmetic
 * in the same order; the only difference is the lane type. Compile with -ffp-contract=off so the
 * compiler does not fuse a*b+c into an FMA the wasm build never had.
 */
#ifndef HST_SIMD_H
#define HST_SIMD_H

#include <emmintrin.h>

typedef __m128 v128_t;

#define wasm_v128_load(p) _mm_loadu_ps((const float *)(p))
#define wasm_f32x4_splat(x) _mm_set1_ps(x)
#define wasm_f32x4_add(a, b) _mm_add_ps(a, b)
#define wasm_f32x4_mul(a, b) _mm_mul_ps(a, b)
#define wasm_f32x4_make(a, b, c, d) _mm_set_ps(d, c, b, a)

/* a lane index has to be a compile-time constant for a shuffle, so go through the stack instead */
static inline float hst_lane(v128_t v, int i) {
    float a[4];
    _mm_storeu_ps(a, v);
    return a[i];
}
#define wasm_f32x4_extract_lane(v, i) hst_lane(v, i)

#endif
