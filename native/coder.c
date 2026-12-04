#include "coder.h"

#include <stdlib.h>
#include <string.h>

#define MASK 0xFFFFFFFFull
#define HALF 0x80000000ull
#define QUARTER 0x40000000ull
#define THREE_Q 0xC0000000ull

void rc_quantise(const float *probs, int n, int64_t *cum, int64_t *total) {
    double s = 0.0;
    for (int i = 0; i < n; i++) s += (double)probs[i];
    cum[0] = 0;
    for (int i = 0; i < n; i++) {
        int64_t f = (int64_t)((double)probs[i] / s * (double)RC_TOTAL);
        if (f < RC_MIN_FREQ) f = RC_MIN_FREQ;
        cum[i + 1] = cum[i] + f;
    }
    *total = cum[n];
}

static void e_bit(rc_enc *e, int b) {
    e->cur = (e->cur << 1) | b;
    e->nbits++;
    if (++e->ncur == 8) {
        fputc(e->cur, e->out);
        e->cur = 0;
        e->ncur = 0;
    }
}

static void e_emit(rc_enc *e, int b) {
    e_bit(e, b);
    for (uint64_t i = 0; i < e->pending; i++) e_bit(e, 1 - b);
    e->pending = 0;
}

rc_enc *rc_enc_new(FILE *out) {
    rc_enc *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    e->high = MASK;
    e->out = out;
    return e;
}

void rc_enc_write(rc_enc *e, int64_t cum_lo, int64_t cum_hi, int64_t total) {
    uint64_t rng = e->high - e->low + 1;
    e->high = e->low + rng * (uint64_t)cum_hi / (uint64_t)total - 1;
    e->low = e->low + rng * (uint64_t)cum_lo / (uint64_t)total;
    for (;;) {
        if (e->high < HALF) {
            e_emit(e, 0);
        } else if (e->low >= HALF) {
            e_emit(e, 1);
            e->low -= HALF;
            e->high -= HALF;
        } else if (e->low >= QUARTER && e->high < THREE_Q) {
            e->pending++;
            e->low -= QUARTER;
            e->high -= QUARTER;
        } else {
            break;
        }
        e->low = (e->low << 1) & MASK;
        e->high = ((e->high << 1) | 1) & MASK;
    }
}

uint64_t rc_enc_finish(rc_enc *e) {
    e->pending++;
    e_emit(e, e->low < QUARTER ? 0 : 1);
    if (e->ncur) fputc(e->cur << (8 - e->ncur), e->out); /* zero-padded last byte, as Python packs it */
    uint64_t nbits = e->nbits;
    free(e);
    return nbits;
}

static int d_byte(rc_dec *d, uint64_t idx) {
    /* one stream byte, or -1 at end of file. The buffer slides forward as `pos` consumes it, so peak
     * memory is the window rather than the archive: an enwik8 archive is 19 MB and the budget is 32. */
    for (;;) {
        if (idx < d->base + d->have) return d->buf[idx - d->base];
        if (d->have == d->cap) { /* full and still behind: drop everything before the halfway point */
            uint64_t keep = idx > d->cap / 2 ? idx - d->cap / 2 : 0;
            if (keep < d->base) keep = d->base;
            size_t drop = (size_t)(keep - d->base);
            if (drop > d->have) drop = d->have;
            memmove(d->buf, d->buf + drop, d->have - drop);
            d->base += drop;
            d->have -= drop;
        }
        size_t got = fread(d->buf + d->have, 1, d->cap - d->have, d->src);
        if (!got) return -1;
        d->have += got;
    }
}

static int d_bit(rc_dec *d) {
    uint64_t i = d->pos++;
    if (d->src) {
        int b = d_byte(d, i >> 3);
        if (b < 0) return 0; /* past the stream: the coder's own padding rule */
        return (b >> (7 - (i & 7))) & 1;
    }
    if (i >= d->nbits) return 0;
    return (d->data[i >> 3] >> (7 - (i & 7))) & 1;
}

static void d_prime(rc_dec *d) {
    d->high = MASK;
    for (int i = 0; i < 32; i++) d->code = ((d->code << 1) | (uint64_t)d_bit(d)) & MASK;
}

rc_dec *rc_dec_new(const uint8_t *data, size_t len) {
    rc_dec *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->data = data;
    d->nbits = (uint64_t)len * 8; /* trailing zero bits read the same either way */
    d_prime(d);
    return d;
}

rc_dec *rc_dec_new_file(FILE *f) {
    rc_dec *d = calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->cap = 1u << 20;
    d->buf = malloc(d->cap);
    if (!d->buf) return NULL;
    d->src = f;
    d->data = d->buf;
    d->nbits = UINT64_MAX; /* the file decides where the stream ends */
    d_prime(d);
    return d;
}

int64_t rc_dec_target(rc_dec *d, int64_t total) {
    uint64_t rng = d->high - d->low + 1;
    return (int64_t)(((d->code - d->low + 1) * (uint64_t)total - 1) / rng);
}

void rc_dec_update(rc_dec *d, int64_t cum_lo, int64_t cum_hi, int64_t total) {
    uint64_t rng = d->high - d->low + 1;
    d->high = d->low + rng * (uint64_t)cum_hi / (uint64_t)total - 1;
    d->low = d->low + rng * (uint64_t)cum_lo / (uint64_t)total;
    for (;;) {
        if (d->high < HALF) {
            /* nothing to subtract */
        } else if (d->low >= HALF) {
            d->low -= HALF;
            d->high -= HALF;
            d->code -= HALF;
        } else if (d->low >= QUARTER && d->high < THREE_Q) {
            d->low -= QUARTER;
            d->high -= QUARTER;
            d->code -= QUARTER;
        } else {
            break;
        }
        d->low = (d->low << 1) & MASK;
        d->high = ((d->high << 1) | 1) & MASK;
        d->code = ((d->code << 1) | (uint64_t)d_bit(d)) & MASK;
    }
}
