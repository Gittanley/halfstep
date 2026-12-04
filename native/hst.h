/* the surface native/hstcodec.c needs from wasm/hst.c (compiled with -DHST_NATIVE) */
#ifndef HST_H
#define HST_H
#include <stdint.h>

int hst_init(const uint8_t *p, int len);
int hst_reset(void);
int hst_step(int token);
float *hst_logits(void);
int hst_vocab(void);
int hst_ctx(void);
int hst_dim(int which);
#endif
