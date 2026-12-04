#include "order1.h"

#include <stdlib.h>
#include <string.h>

o1_model *o1_new(void) {
    o1_model *m = calloc(1, sizeof(o1_model));
    if (m) m->ctx = O1_START;
    return m;
}

void o1_free(o1_model *m) { free(m); }

void o1_probs(const o1_model *m, int ctx, double *p) {
    const uint32_t *row = m->c[ctx];
    double s1 = 0.0;
    for (int j = 0; j < O1_ALPHA; j++) {
        double v = (double)row[j] + 0.5;
        p[j] = v;
        s1 += v;
    }
    double s2 = 0.0;
    for (int j = 0; j < O1_ALPHA; j++) {
        p[j] /= s1;
        s2 += p[j];
    }
    for (int j = 0; j < O1_ALPHA; j++) p[j] /= s2;
}

void o1_learn(o1_model *m, int ctx, int sym) { m->c[ctx][sym]++; }

void o1_quantise(const double *p, int n, int64_t *cum, int64_t *total) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += p[i];
    cum[0] = 0;
    for (int i = 0; i < n; i++) {
        int64_t f = (int64_t)(p[i] / s * (double)RC_TOTAL);
        if (f < RC_MIN_FREQ) f = RC_MIN_FREQ;
        cum[i + 1] = cum[i] + f;
    }
    *total = cum[n];
}

static int pick(const int64_t *cum, int n, int64_t target) {
    int lo = 0, hi = n;
    while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (cum[mid] <= target) lo = mid;
        else hi = mid;
    }
    return lo;
}

void o1_encode(o1_model *m, const uint8_t *data, size_t n, rc_enc *e) {
    double p[O1_ALPHA];
    int64_t cum[O1_ALPHA + 1];
    for (size_t i = 0; i < n; i++) {
        o1_probs(m, m->ctx, p);
        int64_t tot;
        o1_quantise(p, O1_ALPHA, cum, &tot);
        int sym = data[i];
        rc_enc_write(e, cum[sym], cum[sym + 1], tot);
        o1_learn(m, m->ctx, sym);
        m->ctx = sym;
    }
}

void o1_decode(o1_model *m, rc_dec *d, uint8_t *out, size_t n) {
    double p[O1_ALPHA];
    int64_t cum[O1_ALPHA + 1];
    for (size_t i = 0; i < n; i++) {
        o1_probs(m, m->ctx, p);
        int64_t tot;
        o1_quantise(p, O1_ALPHA, cum, &tot);
        int sym = pick(cum, O1_ALPHA, rc_dec_target(d, tot));
        rc_dec_update(d, cum[sym], cum[sym + 1], tot);
        out[i] = (uint8_t)sym;
        o1_learn(m, m->ctx, sym);
        m->ctx = sym;
    }
}
