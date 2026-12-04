/* Can a ternary net decompress enwik9 inside the Hutter Prize budget? One core, no GPU, 1 GB in 50 h = 5,556
 * bytes/s. A token is one byte, so the budget means: MACs per byte <= achieved_MACs_per_s / 5556.
 *
 * Weights are ternary, so no multiply is needed. The activation vector is biased by +128 once per token and
 * then vpmaddubsw(u8 x', s8 w) + vpmaddwd does 32 MACs in two instructions; the bias is corrected with a
 * precomputed row sum. This file measures the achieved rate on the shapes this repo actually uses and prints
 * the largest model (in MACs/byte, ~= params) that fits the prize clock.
 *
 *   gcc -O3 -mavx2 ternary_matvec.c -o _tmp/mv.exe && ./_tmp/mv.exe
 */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now(void) {
    struct timespec t;
    timespec_get(&t, TIME_UTC);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

/* y[o] = sum_i w[o][i] * x[i], w in {-1,0,1} as int8, x biased to u8 (x+128).
 * Four accumulators, because one accumulator makes the adds a serial dependency chain and measures
 * 4-12% slower on every shape here (_tmp/mv_ab.c, best-of-40 alternating rounds). */
static void matvec(int32_t *restrict y, const uint8_t *restrict xb, const int8_t *restrict w,
                   const int32_t *restrict wsum, int n_out, int n_in) {
    const __m256i ones = _mm256_set1_epi16(1);
    for (int o = 0; o < n_out; o++) {
        const int8_t *row = w + (size_t)o * n_in;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        int i = 0;
#define STEP(A, OFF) \
        A = _mm256_add_epi32(A, _mm256_madd_epi16( \
                 _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i *)(xb + i + (OFF))), \
                                      _mm256_loadu_si256((const __m256i *)(row + i + (OFF)))), ones))
        for (; i + 128 <= n_in; i += 128) {
            STEP(a0, 0); STEP(a1, 32); STEP(a2, 64); STEP(a3, 96);
        }
        for (; i + 32 <= n_in; i += 32) STEP(a0, 0);
#undef STEP
        __m256i acc = _mm256_add_epi32(_mm256_add_epi32(a0, a1), _mm256_add_epi32(a2, a3));
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s = _mm_hadd_epi32(s, s);
        s = _mm_hadd_epi32(s, s);
        int32_t total = _mm_cvtsi128_si32(s);
        for (; i < n_in; i++) total += (int32_t)row[i] * (int32_t)xb[i];
        y[o] = total - 128 * wsum[o]; /* undo the +128 bias on the activations */
    }
}

static int8_t *rand_w(int n_out, int n_in, int32_t *wsum) {
    int8_t *w = malloc((size_t)n_out * n_in);
    for (int o = 0; o < n_out; o++) {
        int32_t s = 0;
        for (int i = 0; i < n_in; i++) {
            int v = rand() % 3 - 1;
            w[(size_t)o * n_in + i] = (int8_t)v;
            s += v;
        }
        wsum[o] = s;
    }
    return w;
}

static int check(void) {
    const int no = 96, ni = 137; /* not a multiple of 32: exercises the scalar tail */
    int32_t wsum[96];
    int8_t *w = rand_w(no, ni, wsum);
    uint8_t xb[137];
    int32_t y[96];
    for (int i = 0; i < ni; i++) xb[i] = (uint8_t)((i * 37) % 251 + 3);
    matvec(y, xb, w, wsum, no, ni);
    for (int o = 0; o < no; o++) {
        int32_t ref = 0;
        for (int i = 0; i < ni; i++) ref += (int32_t)w[o * ni + i] * ((int32_t)xb[i] - 128);
        if (y[o] != ref) {
            printf("MISMATCH row %d: simd %d ref %d\n", o, y[o], ref);
            return 1;
        }
    }
    printf("correctness: %d rows exact\n", no);
    free(w);
    return 0;
}

typedef struct { int d, ffn, layers, vocab; const char *name; } Model;

static double run_model(const Model *m, int reps) {
    /* one block = 4 attention projections (d x d) + 3 ffn projections (ffn x d); head is vocab x d */
    int32_t *wsum_a = malloc(sizeof(int32_t) * (size_t)m->d);
    int32_t *wsum_f = malloc(sizeof(int32_t) * (size_t)m->ffn);
    int8_t *attn = rand_w(m->d, m->d, wsum_a);
    int8_t *proj = rand_w(m->ffn, m->d, wsum_f);
    int32_t *wsum_v = malloc(sizeof(int32_t) * (size_t)m->vocab);
    int8_t *head = rand_w(m->vocab, m->d, wsum_v);
    uint8_t *xb = malloc((size_t)m->d);
    for (int i = 0; i < m->d; i++) xb[i] = (uint8_t)(128 + (i % 9) - 4);
    int32_t *y = malloc(sizeof(int32_t) * (size_t)(m->ffn > m->vocab ? m->ffn : m->vocab));

    double t0 = now();
    for (int r = 0; r < reps; r++) {
        for (int L = 0; L < m->layers; L++) {
            for (int p = 0; p < 4; p++) matvec(y, xb, attn, wsum_a, m->d, m->d);
            for (int p = 0; p < 3; p++) matvec(y, xb, proj, wsum_f, m->ffn, m->d);
        }
        matvec(y, xb, head, wsum_v, m->vocab, m->d);
    }
    double el = now() - t0;
    free(wsum_a); free(wsum_f); free(wsum_v); free(attn); free(proj); free(head); free(xb); free(y);
    return el;
}

/* fp32 dot, AVX2 + FMA, scalar tail so odd head dims still work. */
static float dot_f32(const float *restrict a, const float *restrict b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float total = _mm_cvtss_f32(s);
    for (; i < n; i++) total += a[i] * b[i];
    return total;
}

/* One head of single-token attention over `ctx` cached positions: q.K, softmax, weight V. The matvec
 * table above does not pay for this, and it is fp32, so one of its MACs costs about four int8 ones.
 * KT is K transposed to [hd][ctx], which lets the scores of eight positions share one reduction
 * instead of paying a horizontal sum per position; that is 4-13% of the whole step (_tmp/step_ab.c). */
static void attn_step(float *restrict y, const float *restrict q, const float *restrict K,
                      const float *restrict KT, const float *restrict V, float *restrict score,
                      int ctx, int hd) {
    float mx = -1e30f;
    int t = 0;
    for (; t + 8 <= ctx; t += 8) {
        __m256 acc = _mm256_setzero_ps();
        for (int j = 0; j < hd; j++)
            acc = _mm256_fmadd_ps(_mm256_set1_ps(q[j]), _mm256_loadu_ps(KT + (size_t)j * ctx + t), acc);
        _mm256_storeu_ps(score + t, acc);
        for (int u = 0; u < 8; u++)
            if (score[t + u] > mx) mx = score[t + u];
    }
    for (; t < ctx; t++) {
        score[t] = dot_f32(q, K + (size_t)t * hd, hd);
        if (score[t] > mx) mx = score[t];
    }
    float sum = 0.0f;
    for (int t = 0; t < ctx; t++) { score[t] = expf(score[t] - mx); sum += score[t]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < hd; i++) y[i] = 0.0f;
    for (int t = 0; t < ctx; t++) {
        float w = score[t] * inv;
        for (int i = 0; i < hd; i++) y[i] += w * V[(size_t)t * hd + i];
    }
}

/* The whole decode step, so the ceiling is the shipped architecture's and not the matvec's: per layer
 * rmsnorm, qkv, attention over ctx, proj, rmsnorm, ffn up (gelu), ffn down, plus the head. */
static double run_step_full(const Model *m, int ctx, int reps) {
    const int d = m->d, hd = 16, heads = d / hd, big = 3 * d > m->ffn ? 3 * d : m->ffn;
    int32_t *wq = malloc(sizeof(int32_t) * (size_t)big), *wp = malloc(sizeof(int32_t) * (size_t)big);
    int32_t *wu = malloc(sizeof(int32_t) * (size_t)big), *wh = malloc(sizeof(int32_t) * (size_t)m->vocab);
    int8_t *qkv = rand_w(3 * d, d, wq), *proj = rand_w(d, d, wp);
    int8_t *up = rand_w(m->ffn, d, wu), *down = rand_w(d, m->ffn, wp), *head = rand_w(m->vocab, d, wh);
    float *x = calloc((size_t)d, sizeof(float)), *qkvf = calloc((size_t)3 * d, sizeof(float));
    float *mlp = calloc((size_t)m->ffn, sizeof(float));
    float *K = calloc((size_t)ctx * hd, sizeof(float)), *V = calloc((size_t)ctx * hd, sizeof(float));
    float *KT = calloc((size_t)ctx * hd, sizeof(float));
    float *score = calloc((size_t)ctx, sizeof(float)), *yh = calloc((size_t)hd, sizeof(float));
    int32_t *yi = malloc(sizeof(int32_t) * (size_t)big);
    uint8_t *xb = malloc((size_t)big);
    for (int i = 0; i < d; i++) x[i] = (float)((i % 7) - 3) * 0.25f;
    for (int t = 0; t < ctx; t++)
        for (int i = 0; i < hd; i++) {
            K[(size_t)t * hd + i] = 0.001f * (float)((t + i) % 5);
            V[(size_t)t * hd + i] = 0.001f * (float)((t * 3 + i) % 7);
        }
    for (int j = 0; j < hd; j++)
        for (int t = 0; t < ctx; t++) KT[(size_t)j * ctx + t] = K[(size_t)t * hd + j];

    double t0 = now();
    for (int r = 0; r < reps; r++) {
        for (int L = 0; L < m->layers; L++) {
            float ms = 0.0f;
            for (int i = 0; i < d; i++) ms += x[i] * x[i];
            ms = 1.0f / sqrtf(ms / d + 1e-5f);
            for (int i = 0; i < d; i++) xb[i] = (uint8_t)((int)(x[i] * ms) + 128);
            matvec(yi, xb, qkv, wq, 3 * d, d);
            for (int i = 0; i < 3 * d; i++) qkvf[i] = (float)yi[i];
            for (int hh = 0; hh < heads; hh++) {
                attn_step(yh, qkvf + hh * hd, K, KT, V, score, ctx, hd);
                for (int i = 0; i < hd; i++) qkvf[d + hh * hd + i] = yh[i];
            }
            ms = 0.0f;
            for (int i = 0; i < d; i++) ms += qkvf[d + i] * qkvf[d + i];
            ms = 1.0f / sqrtf(ms / d + 1e-5f);
            for (int i = 0; i < d; i++) xb[i] = (uint8_t)((int)(qkvf[d + i] * ms) + 128);
            matvec(yi, xb, proj, wp, d, d);
            for (int i = 0; i < d; i++) x[i] += (float)yi[i] * 0.001f;
            ms = 0.0f;
            for (int i = 0; i < d; i++) ms += x[i] * x[i];
            ms = 1.0f / sqrtf(ms / d + 1e-5f);
            for (int i = 0; i < d; i++) xb[i] = (uint8_t)((int)(x[i] * ms) + 128);
            matvec(yi, xb, up, wu, m->ffn, d);
            for (int i = 0; i < m->ffn; i++) {
                float g = (float)yi[i] * 0.001f;
                mlp[i] = 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)));
            }
            for (int i = 0; i < m->ffn; i++) xb[i] = (uint8_t)((int)mlp[i] + 128);
            matvec(yi, xb, down, wp, d, m->ffn);
            for (int i = 0; i < d; i++) x[i] += (float)yi[i] * 0.001f;
        }
        for (int i = 0; i < d; i++) xb[i] = (uint8_t)((int)x[i] + 128);
        matvec(yi, xb, head, wh, m->vocab, d);
    }
    double el = now() - t0;
    free(wq); free(wp); free(wu); free(wh);
    free(qkv); free(proj); free(up); free(down); free(head);
    free(x); free(qkvf); free(mlp); free(K); free(V); free(KT); free(score); free(yh); free(yi); free(xb);
    return el;
}

int main(void) {
    srand(12345);
    if (check()) return 1;

    /* the shapes in this repo: 6.3M params (byte LM now training), 1.5M (fits the clock), 29.6M (shipped hero) */
    Model models[] = {
        {384, 576, 6, 256, "byte LM zootrain d384/6 6.3M"},
        {192, 288, 4, 256, "small byte LM d192/4 1.3M"},
        {256, 384, 4, 256, "byte LM d256/4 2.4M"},
        {512, 2048, 8, 256, "reference shape 29.6M (vocab 256)"},
    };
    printf("\n%-34s %10s %10s %10s %10s\n", "model", "MACs/byte", "G-MAC/s", "bytes/s", "fits 5,556?");
    for (size_t k = 0; k < sizeof(models) / sizeof(models[0]); k++) {
        const Model *m = &models[k];
        double macs = (double)m->layers * (4.0 * m->d * m->d + 3.0 * m->ffn * m->d) + (double)m->vocab * m->d;
        int reps = macs > 2e7 ? 20 : (macs > 4e6 ? 100 : 400);
        double el = run_model(m, reps);
        double rate = macs * reps / el;
        printf("%-34s %10.3f %10.2f %10.0f %10s\n", m->name, macs / 1e6, rate / 1e9, rate / macs,
               rate / macs >= 5556 ? "YES" : "no");
    }
    printf("\nwhole decode step (rmsnorm + attention over ctx 512 + ffn):\n");
    printf("%-34s %10s %10s %10s %10s\n", "model", "M-MAC/byte", "G-MAC/s", "bytes/s", "fits 5,556?");
    for (size_t k = 0; k < sizeof(models) / sizeof(models[0]); k++) {
        const Model *m = &models[k];
        double macs = (double)m->layers * (4.0 * m->d * m->d + 3.0 * m->ffn * m->d + 4.0 * 512 * m->d)
                    + (double)m->vocab * m->d;
        int reps = macs > 2e7 ? 5 : (macs > 4e6 ? 30 : 100);
        double el = run_step_full(m, 512, reps);
        double rate = macs * reps / el;
        printf("%-34s %10.3f %10.2f %10.0f %10s\n", m->name, macs / 1e6, rate / 1e9, rate / macs,
               rate / macs >= 5556 ? "YES" : "no");
    }

    printf("\nprize clock: 1e9 bytes in 50 h single core = 5,556 bytes/s. no GPU, <=10 GB RAM.\n");
    return 0;
}
