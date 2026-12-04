/* halfstep -- ternary TinyStories inference in WebAssembly.
 *
 * The model is 29.6M parameters, but almost all of them are ternary: two bits each, four codes per
 * byte, plus one fp32 scale per output row. One token therefore costs 29.6M multiply-accumulates and
 * almost no memory traffic --- the whole weight file is ~10 MiB and stays in L3 --- so the kernel is
 * written for the CPU rather than for a GPU: a 256-entry lookup table turns one weight byte into four
 * floats, and one f32x4 fused multiply-add consumes them.
 *
 * Everything is fp32 except the weights. That is deliberate: the arithmetic has to agree with the
 * PyTorch reference to within a few 1e-3 on the logits, which the Node harness checks token by token.
 */

#include <stdint.h>
#ifdef HST_NATIVE
#include "hst_simd.h" /* the same six operations, on SSE2, so native/ can compile this file as is */
typedef uint64_t usize;
#else
#include <wasm_simd128.h>
typedef unsigned long usize;
#endif

#define MAX_LAYERS 32

typedef struct {
    const uint8_t *codes;
    const float *gamma;
    int rows;
    int cols;
} tmat;

static const uint8_t *model;
static int n_vocab, n_ctx, n_d, n_layers, n_heads, n_ffn, tied, swiglu;
/* v5: `n_kv` is 0 or `n_heads` when every query head owns a KV head (the v3/v4 model) and smaller under
   grouped-query attention; `n_hd` is the per-head width, `n_kvd` the KV row width, both fixed at init */
static int rope, n_kv, n_kvd, n_hd, n_h;
/* embedding width: 8 = one int8 per entry, 4 = two nibbles per byte, low nibble first */
static int emb_bits = 8, emb_top = 127;
/* 0 = LayerNorm with bias, 1 = RMSNorm: the trainer's `norm="rms"` models store no bias at all */
static int rms;
#define MAX_HEADS_STATIC 16
static tmat wqkv[MAX_LAYERS], wkv[MAX_LAYERS], wproj[MAX_LAYERS], w1[MAX_LAYERS], w2[MAX_LAYERS];
static const uint8_t *emb;   /* rows as the file carries them */
/* shortcut: one decode buffer sized for this model's vocab x d, checked against the header; a bigger
   model needs the buffer computed from the header instead */
#define EMB_DECODE (8192 * 512)
static int8_t emb_decode[EMB_DECODE];
static const int8_t *emb_i8; /* int8 rows: the file itself at 8 bits, the decoded copy at 4 */
static const float *emb_scale;
static const int8_t *pos;      /* NULL for an alibi model: the bias needs no table */
static const float *pos_scale;
static int alibi;              /* 1 = additive per-head distance bias, no table in the file */
static float alibi_slope[MAX_HEADS_STATIC];
/* rope: inv_freq[j] = exp(-(2j/hd) * ln 10000), the trainer's own table, computed once at init.
   n_hd <= MAX_D / 2 because n_heads >= 1, so 512 entries is every head width the scratch buffer allows. */
static float inv_freq[512];
static const float *ln1w[MAX_LAYERS], *ln1b[MAX_LAYERS], *ln2w[MAX_LAYERS], *ln2b[MAX_LAYERS];
static const float *lnfw, *lnfb;

/* scratch, sized for the shipped reference config (d=512, ffn=2048, vocab=8192) */
#define MAX_D 1024
#define MAX_FFN 4096
#define MAX_VOCAB 32768
static float x_buf[MAX_D], xn_buf[MAX_D], qkv_buf[3 * MAX_D], attn_buf[MAX_D], ffn_buf[MAX_FFN];
static float logits_buf[MAX_VOCAB];
/* one KV cache per layer: 2 * layers * ctx * d floats, checked against the arena at init */
#define KV_FLOATS (2 * 8 * 512 * 512)
static float kv_arena[KV_FLOATS];
static float *kptr[MAX_LAYERS], *vptr[MAX_LAYERS];
static int cur_pos;

/* Freestanding wasm has no libm, and pulling one in would cost a kilobyte of imports for three
 * functions. These are the three: sqrtf is a wasm instruction, expf is a range-reduced polynomial, and
 * erff is the Abramowitz-Stegun 7.1.26 approximation (max error 1.5e-7, far inside fp32 on the logits). */
static inline float fsqrt(float v) { return __builtin_sqrtf(v); }

static float fexp(float v) {
    if (v < -87.0f) return 0.0f;
    if (v > 88.0f) return 3.4e38f;
    float n = __builtin_floorf(v * 1.44269504088896341f + 0.5f);
    float r = v - n * 0.69314718055994531f;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * 0.008333334f))));
    union { float f; int32_t i; } u;
    u.i = ((int32_t)n + 127) << 23;
    return p * u.f;
}

static float ferf(float v) {
    float sign = v < 0.0f ? -1.0f : 1.0f;
    float a = v < 0.0f ? -v : v;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float y = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - y * fexp(-a * a));
}

/* exp on doubles, 12 Taylor terms: used once per init for the rope frequencies, where float is not
 * enough. A 6-term float exp leaves 7.75e-07 relative on inv_freq[1], the angle error grows with the
 * position, and the logits do not forgive that. */
static double dexp(double v) {
    double n = __builtin_floor(v * 1.44269504088896341 + 0.5);
    double r = v - n * 0.69314718055994531;
    double p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666666666666666 + r * (0.041666666666666664 +
               r * (0.008333333333333333 + r * (0.001388888888888889 + r * (0.0001984126984126984 +
               r * (2.48015873015873e-05 + r * (2.7557319223985893e-06 + r * (2.755731922398589e-07 +
               r * 2.505210838544172e-08))))))))));
    union { double d; uint64_t u; } b;
    int64_t e = (int64_t)n;
    if (e > 1023) return 1e300;
    if (e < -1022) return 0.0;
    b.u = (uint64_t)(e + 1023) << 52;
    return p * b.d;
}

/* sin with quadrant reduction in double: a float reduction already costs 1.97e-05 by position 2047, and
   cos is the same series a quadrant away */
static float fsin(float v) {
    double d = (double)v;
    double n = __builtin_floor(d * 0.63661977236758134 + 0.5);
    double r = d - n * 1.57079632679489662;
    double r2 = r * r;
    double sn = r * (1.0 + r2 * (-0.16666666666666666 + r2 * (0.008333333333333333 + r2 *
                (-0.0001984126984126984 + r2 * (2.7557319223985893e-06 + r2 * -2.505210838544172e-08)))));
    double cs = 1.0 + r2 * (-0.5 + r2 * (0.041666666666666664 + r2 * (-0.001388888888888889 + r2 *
                (2.48015873015873e-05 + r2 * -2.755731922398589e-07))));
    int q = (int)((int64_t)n & 3);
    if (q == 0) return (float)sn;
    if (q == 1) return (float)cs;
    if (q == 2) return (float)-sn;
    return (float)-cs;
}

static float fcos(float v) { return fsin(v + 1.57079632679f); }

/* one head's (even, odd) pairs, rotated by the absolute position -- trainer/model.py::_rope's pairing */
static void rope_rotate(float *v, int at) {
    for (int j = 0; j < n_hd / 2; j++) {
        float ang = (float)((double)at * (double)inv_freq[j]);
        float c = fcos(ang), s = fsin(ang);
        float a = v[2 * j], b = v[2 * j + 1];
        v[2 * j] = a * c - b * s;
        v[2 * j + 1] = a * s + b * c;
    }
}

/* 256 four-float rows: byte -> the codes it carries, as {-1, 0, +1}. */
static float lut[256][4] __attribute__((aligned(16)));

static uint32_t rd32(const uint8_t **p) {
    uint32_t v;
    __builtin_memcpy(&v, *p, 4);
    *p += 4;
    return v;
}

int hst_init(const uint8_t *p, int len) {
    if (len < 48 || p[0] != 'H' || p[1] != 'S' || p[2] != 'T' || p[3] != '2') return -1;
    const uint8_t *q = p + 4;
    int version = (int)rd32(&q);
    if (version != 3 && version != 4 && version != 5) return -8; /* 3 = pos_enc, 4 = rms, 5 = rope + n_kv */
    n_vocab = (int)rd32(&q);
    n_ctx = (int)rd32(&q);
    n_d = (int)rd32(&q);
    n_layers = (int)rd32(&q);
    n_heads = (int)rd32(&q);
    n_ffn = (int)rd32(&q);
    tied = (int)rd32(&q);
    swiglu = (int)rd32(&q);
    emb_bits = (int)rd32(&q);
    alibi = (int)rd32(&q);
    rms = version >= 4 ? (int)rd32(&q) : 0;
    rope = version >= 5 ? (int)rd32(&q) : 0;
    n_kv = version >= 5 ? (int)rd32(&q) : 0;
    if (emb_bits != 8 && emb_bits != 4) return -5;
    if (n_d % n_heads) return -1; /* the row is split evenly into heads, or nothing below means anything */
    if (n_kv && (n_heads % n_kv || n_d % n_kv)) return -1;
    n_hd = n_d / n_heads;
    n_kvd = n_kv ? n_kv : n_heads;
    /* the hidden width: torch keeps 2/3 of `ffn` for swiglu (trainer/model.py:127), and the kernel's
       w1 is the gate and up rows fused, so ffn_buf holds 2*n_h entries, not n_ffn */
    n_h = swiglu ? (n_ffn * 2 / 3) / 32 * 32 : n_ffn;
    if (rope && (n_hd & 1)) return -10; /* the (even, odd) pairing needs an even head width */
    if (rope && alibi) return -11;      /* a model is one positional encoding or the other, never both */
    if (alibi && n_heads > MAX_HEADS_STATIC) return -9;
    emb_top = (1 << (emb_bits - 1)) - 1;
    if (emb_bits == 4 && (n_d % 8)) return -6;
    if (emb_bits == 4 && (long)n_vocab * n_d > EMB_DECODE) return -7;
    if (n_d > MAX_D || n_ffn > MAX_FFN || n_vocab > MAX_VOCAB || n_layers > MAX_LAYERS) return -2;
    if (n_h <= 0 || 2 * n_h > MAX_FFN) return -2;
    if (n_ctx > 512) return -3;
    /* under GQA the cached row is n_kvd * n_hd wide, not n_d; a 30x512x576 flagship needs 70.8 MB here
       and must raise KV_FLOATS at build time rather than silently shrink the cache */
    if ((usize)2 * n_layers * n_ctx * n_kvd * n_hd > KV_FLOATS) return -4;
    for (int l = 0; l < n_layers; l++) {
        kptr[l] = kv_arena + (usize)l * n_ctx * n_kvd * n_hd;
        vptr[l] = kv_arena + (usize)(n_layers + l) * n_ctx * n_kvd * n_hd;
    }
    for (int b = 0; b < 256; b++) {
        for (int i = 0; i < 4; i++) {
            int c = (b >> (2 * i)) & 3;
            lut[b][i] = (c == 0) ? -1.0f : (c == 2 ? 1.0f : 0.0f);
        }
    }
    /* explicit, ordered read: the same order the exporter writes */
    /* five matrices under grouped-query attention (q, kv, proj, w1, w2), four otherwise: the exporter
       writes the same order, and n_kvd != n_heads is what tells the two apart */
    for (int l = 0; l < n_layers; l++) {
        tmat *ms[5];
        int n_m = 0;
        if (n_kvd != n_heads) {
            wqkv[l].rows = n_d;
            wqkv[l].cols = n_d;
            wkv[l].rows = 2 * n_kvd * n_hd;
            wkv[l].cols = n_d;
            ms[n_m++] = &wqkv[l];
            ms[n_m++] = &wkv[l];
        } else {
            wqkv[l].rows = 3 * n_d;
            wqkv[l].cols = n_d;
            ms[n_m++] = &wqkv[l];
        }
        wproj[l].rows = n_d;
        wproj[l].cols = n_d;
        w1[l].rows = swiglu ? 2 * n_h : n_h; /* gate rows then up rows, fused by the exporter */
        w1[l].cols = n_d;
        w2[l].rows = n_d;
        w2[l].cols = n_h;
        ms[n_m++] = &wproj[l];
        ms[n_m++] = &w1[l];
        ms[n_m++] = &w2[l];
        for (int k = 0; k < n_m; k++) {
            ms[k]->codes = q;
            q += (usize)ms[k]->rows * (ms[k]->cols / 4);
            ms[k]->gamma = (const float *)q;
            q += (usize)ms[k]->rows * 4;
        }
    }
    emb = q;
    q += (usize)n_vocab * n_d * emb_bits / 8;
    if (emb_bits == 8) {
        emb_i8 = (const int8_t *)emb;
    } else { /* widen the nibbles once: every token then reads plain int8 rows */
        for (int r = 0; r < n_vocab; r++) {
            const uint8_t *src = emb + (usize)r * (n_d / 2);
            int8_t *dst = emb_decode + (usize)r * n_d;
            for (int c = 0; c < n_d; c += 2) {
                dst[c] = (int8_t)((src[c >> 1] & 15) - emb_top);
                dst[c + 1] = (int8_t)((src[c >> 1] >> 4) - emb_top);
            }
        }
        emb_i8 = emb_decode;
    }
    emb_scale = (const float *)q;
    q += (usize)n_vocab * 4;
    if (rope) {
        for (int j = 0; j < n_hd / 2; j++)
            inv_freq[j] = (float)dexp(-(double)(2 * j) / (double)n_hd * 9.210340371976184);
        pos = 0;
        pos_scale = 0;
    } else if (alibi) {
        /* ALiBi's own slopes, 2^(-8h/H) for head h = 1..H, the same sequence trainer/model.py builds */
        for (int h = 0; h < n_heads; h++) alibi_slope[h] = fexp(-8.0f * (float)(h + 1) / (float)n_heads * 0.6931472f);
        pos = 0;
        pos_scale = 0;
    } else {
        pos = (const int8_t *)q;
        q += (usize)n_ctx * n_d;
        pos_scale = (const float *)q;
        q += (usize)n_ctx * 4;
    }
    for (int l = 0; l < n_layers; l++) {
        ln1w[l] = (const float *)q;
        q += (usize)n_d * 4;
        ln1b[l] = (const float *)q;
        q += (usize)n_d * 4;
        ln2w[l] = (const float *)q;
        q += (usize)n_d * 4;
        ln2b[l] = (const float *)q;
        q += (usize)n_d * 4;
    }
    lnfw = (const float *)q;
    q += (usize)n_d * 4;
    lnfb = (const float *)q;
    q += (usize)n_d * 4;
    model = p;
    cur_pos = 0;
    return (int)(q - p);
}

int hst_reset(void) {
    cur_pos = 0;
    return 0;
}

int hst_pos(void) { return cur_pos; }
float *hst_logits(void) { return logits_buf; }
int hst_vocab(void) { return n_vocab; }
int hst_ctx(void) { return n_ctx; }

/* one embedding coefficient, whichever width the file carries */
static inline int emb_code(int row, int col) { return (int)emb_i8[(usize)row * n_d + col]; }

static inline float hsum(v128_t a) {
    return wasm_f32x4_extract_lane(a, 0) + wasm_f32x4_extract_lane(a, 1) + wasm_f32x4_extract_lane(a, 2) +
           wasm_f32x4_extract_lane(a, 3);
}

/* one output row: sum over the row's codes times the input vector */
static inline float row_dot(const tmat *m, int row, const float *v) {
    const uint8_t *c = m->codes + (usize)row * (m->cols / 4);
    int nb = m->cols / 4;
    v128_t acc = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 4 <= nb; i += 4) {
        v128_t a0 = wasm_f32x4_mul(wasm_v128_load(&lut[c[i]][0]), wasm_v128_load(&v[4 * i]));
        v128_t a1 = wasm_f32x4_mul(wasm_v128_load(&lut[c[i + 1]][0]), wasm_v128_load(&v[4 * i + 4]));
        v128_t a2 = wasm_f32x4_mul(wasm_v128_load(&lut[c[i + 2]][0]), wasm_v128_load(&v[4 * i + 8]));
        v128_t a3 = wasm_f32x4_mul(wasm_v128_load(&lut[c[i + 3]][0]), wasm_v128_load(&v[4 * i + 12]));
        acc = wasm_f32x4_add(acc, wasm_f32x4_add(wasm_f32x4_add(a0, a1), wasm_f32x4_add(a2, a3)));
    }
    for (; i < nb; i++) acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(&lut[c[i]][0]), wasm_v128_load(&v[4 * i])));
    return hsum(acc);
}

static void matvec(const tmat *m, const float *v, float *out) {
    for (int r = 0; r < m->rows; r++) out[r] = row_dot(m, r, v) * m->gamma[r];
}

static void layer_norm(const float *v, const float *w, const float *b, float *out, int d) {
    v128_t acc = wasm_f32x4_splat(0.0f), acc2 = wasm_f32x4_splat(0.0f);
    int i = 0;
    for (; i + 4 <= d; i += 4) {
        v128_t t = wasm_v128_load(&v[i]);
        acc = wasm_f32x4_add(acc, t);
        acc2 = wasm_f32x4_add(acc2, wasm_f32x4_mul(t, t));
    }
    float n = (float)d;
    if (rms) { /* no mean, no bias, and the epsilon sits inside the sqrt of the mean square */
        float inv = 1.0f / fsqrt(hsum(acc2) / n + 1e-5f);
        for (i = 0; i < d; i++) out[i] = v[i] * inv * w[i];
        return;
    }
    float mean = hsum(acc) / n;
    float var = hsum(acc2) / n - mean * mean;
    float inv = 1.0f / fsqrt(var + 1e-5f);
    for (i = 0; i < d; i++) out[i] = (v[i] - mean) * inv * w[i] + b[i];
}

static void gelu_ip(float *v, int n) {
    for (int i = 0; i < n; i++) v[i] = 0.5f * v[i] * (1.0f + ferf(v[i] * 0.70710678118654752f));
}

static void silu_ip(float *v, int n) {
    for (int i = 0; i < n; i++) v[i] = v[i] / (1.0f + fexp(-v[i]));
}

static void attention(int layer, int head, float *out) {
    const int hd = n_hd;
    const int kh = head * n_kvd / n_heads; /* grouped-query: several query heads share one KV head */
    const usize stride = (usize)n_kvd * hd;
    float *q = qkv_buf + head * hd;
    const float *k = kptr[layer], *vv = vptr[layer];
    float sc[512];
    float best = -1e30f;
    for (int t = 0; t <= cur_pos; t++) {
        v128_t acc = wasm_f32x4_splat(0.0f);
        for (int i = 0; i + 4 <= hd; i += 4)
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_v128_load(&q[i]), wasm_v128_load(&k[(usize)t * stride + kh * hd + i])));
        float s = hsum(acc) / fsqrt((float)hd);
        if (alibi) s -= alibi_slope[head] * (float)(cur_pos - t);
        sc[t] = s;
        if (s > best) best = s;
    }
    float sum = 0.0f;
    for (int t = 0; t <= cur_pos; t++) {
        sc[t] = fexp(sc[t] - best);
        sum += sc[t];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < hd; i++) out[head * hd + i] = 0.0f;
    for (int t = 0; t <= cur_pos; t++) {
        float wgt = sc[t] * inv;
        for (int i = 0; i < hd; i++) out[head * hd + i] += wgt * vv[(usize)t * stride + kh * hd + i];
    }
}

/* debug hooks: the check harness needs to see one stage at a time when a diff appears */
static int layer_limit = 0; /* 0 = all */

void hst_layers(int n) { layer_limit = n; cur_pos = 0; }
int hst_buf(int which) {
    static float *bufs[5];
    bufs[0] = x_buf;
    bufs[1] = xn_buf;
    bufs[2] = qkv_buf;
    bufs[3] = attn_buf;
    bufs[4] = ffn_buf;
    return (int)(usize)bufs[which & 7] + (which == 5 ? 0 : 0);
}
float hst_probe(int what, int a, int b) {
    if (what == 0) return (float)emb_code(a, b);
    if (what == 1) return emb_scale[a];
    if (what == 2) return x_buf[b];
    if (what == 3) return row_dot(&wqkv[0], a, x_buf);
    return 0.0f;
}

int hst_dim(int which) { return which == 0 ? n_d : (which == 1 ? n_ffn : (which == 2 ? 3 * n_d : n_d)); }

int hst_step(int token) {
    if (cur_pos >= n_ctx) return -1;
    for (int i = 0; i < n_d; i++) x_buf[i] = (float)emb_code(token, i) * emb_scale[token];
    if (pos) {
        for (int i = 0; i < n_d; i++) x_buf[i] += (float)pos[(usize)cur_pos * n_d + i] * pos_scale[cur_pos];
    }
    int n_lay = layer_limit < 0 ? 0 : (layer_limit > 0 && layer_limit < n_layers ? layer_limit : n_layers);
    for (int l = 0; l < n_lay; l++) {
        layer_norm(x_buf, ln1w[l], ln1b[l], xn_buf, n_d);
        matvec(&wqkv[l], xn_buf, qkv_buf);
        const int kvd = n_kvd * n_hd;
        if (n_kvd != n_heads) matvec(&wkv[l], xn_buf, qkv_buf + n_d);
        if (rope) {
            /* the current position only: q after the projection, k before it is stored, so the cached
               keys are already rotated and attention stays a plain dot product */
            for (int h = 0; h < n_heads; h++) rope_rotate(qkv_buf + h * n_hd, cur_pos);
            for (int h = 0; h < n_kvd; h++) rope_rotate(qkv_buf + n_d + h * n_hd, cur_pos);
        }
        for (int i = 0; i < kvd; i++) {
            kptr[l][(usize)cur_pos * kvd + i] = qkv_buf[n_d + i];
            vptr[l][(usize)cur_pos * kvd + i] = qkv_buf[n_d + kvd + i];
        }
        for (int h = 0; h < n_heads; h++) attention(l, h, attn_buf);
        matvec(&wproj[l], attn_buf, xn_buf);
        for (int i = 0; i < n_d; i++) x_buf[i] += xn_buf[i];
        layer_norm(x_buf, ln2w[l], ln2b[l], xn_buf, n_d);
        matvec(&w1[l], xn_buf, ffn_buf);
        if (swiglu) {
            /* silu(gate) * up, in place: w2 reads the first n_h entries and the up half sits above
               them, so the multiply lands where the matvec will look */
            silu_ip(ffn_buf, n_h);
            for (int i = 0; i < n_h; i++) ffn_buf[i] *= ffn_buf[n_h + i];
            matvec(&w2[l], ffn_buf, xn_buf);
        } else {
            gelu_ip(ffn_buf, w1[l].rows);
            matvec(&w2[l], ffn_buf, xn_buf);
        }
        for (int i = 0; i < n_d; i++) x_buf[i] += xn_buf[i];
    }
    layer_norm(x_buf, lnfw, lnfb, xn_buf, n_d);
    for (int v = 0; v < n_vocab; v++) {
        v128_t acc = wasm_f32x4_splat(0.0f);
        const int8_t *row = emb_i8 + (usize)v * n_d;
        for (int i = 0; i + 4 <= n_d; i += 4) {
            v128_t e = wasm_f32x4_make((float)row[i], (float)row[i + 1], (float)row[i + 2], (float)row[i + 3]);
            acc = wasm_f32x4_add(acc, wasm_f32x4_mul(e, wasm_v128_load(&xn_buf[i])));
        }
        logits_buf[v] = hsum(acc) * emb_scale[v];
    }
    cur_pos++;
    return 0;
}
