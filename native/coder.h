/* the arithmetic coder of zoo/ac.py, in C: 32-bit state, 16-bit probability resolution, E1/E2/E3.
 *
 * Byte-for-byte the same scheme the wasm page runs (web/coder.js), so an archive is only ever read
 * back by the code that wrote it. encode_symbols/decode_symbols keep Python's invariant: identical
 * cumulative frequencies on both sides, or nothing decodes at all.
 */
#ifndef HST_CODER_H
#define HST_CODER_H

#include <stdint.h>
#include <stdio.h>

#define RC_TOTAL (1L << 16)
#define RC_MIN_FREQ 2

typedef struct {
    uint64_t low, high, pending;
    int cur, ncur;
    uint64_t nbits;
    FILE *out;
} rc_enc;

typedef struct {
    const uint8_t *data;
    uint64_t nbits, pos;
    uint64_t low, high, code;
    FILE *src;   /* set by rc_dec_new_file: `buf` is refilled from here, `data` points at `buf` */
    uint8_t *buf;
    size_t cap, have;
    uint64_t base; /* stream byte index of buf[0] */
} rc_dec;

/* positive probabilities -> integer cumulative frequencies summing to total (zoo/ac.py::quantise) */
void rc_quantise(const float *probs, int n, int64_t *cum, int64_t *total);

rc_enc *rc_enc_new(FILE *out);
void rc_enc_write(rc_enc *e, int64_t cum_lo, int64_t cum_hi, int64_t total);
uint64_t rc_enc_finish(rc_enc *e); /* returns nbits; free() the encoder afterwards */

rc_dec *rc_dec_new(const uint8_t *data, size_t len);
rc_dec *rc_dec_new_file(FILE *f); /* streams the archive, so peak memory is the model */
int64_t rc_dec_target(rc_dec *d, int64_t total);
void rc_dec_update(rc_dec *d, int64_t cum_lo, int64_t cum_hi, int64_t total);

#endif
