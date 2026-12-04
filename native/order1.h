/* adaptive order-1 byte counter: the floor the language model must not lose to.
 *
 * The LM is trained on enwik8 prose and is confidently wrong elsewhere -- 4,000 bytes of the MIDI
 * pieces expanded to 4,311 (8.62 bits/byte). `zoo/order1.py` is the same model in Python and this is
 * the C that a decoder can run, so `hstcodec encode --fallback` codes both and keeps the smaller.
 *
 * Counts are integers and the 0.5 prior is added at read time, so a row sum is exact in float64 and
 * the quantisation matches Python's bit for bit (see o1_quantise).
 */
#ifndef HST_ORDER1_H
#define HST_ORDER1_H

#include <stddef.h>
#include <stdint.h>

#include "coder.h"

#define O1_ALPHA 256
#define O1_START O1_ALPHA /* the context before the first byte, as zoo/order1.py::START */

typedef struct {
    uint32_t c[O1_ALPHA + 1][O1_ALPHA];
    int ctx; /* the context lives in the model: a caller may code one symbol per call */
} o1_model;

o1_model *o1_new(void);
void o1_free(o1_model *m);

/* p[j] = (c[ctx][j] + 0.5) / sum, the same two divisions zoo/ac.py::quantise applies */
void o1_probs(const o1_model *m, int ctx, double *p);
void o1_learn(o1_model *m, int ctx, int sym);
void o1_quantise(const double *p, int n, int64_t *cum, int64_t *total);

/* codes n symbols from the model's own context; the caller keeps the encoder so input can stream */
void o1_encode(o1_model *m, const uint8_t *data, size_t n, rc_enc *e);
void o1_decode(o1_model *m, rc_dec *d, uint8_t *out, size_t n);

#endif
