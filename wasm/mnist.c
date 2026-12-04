/* Zoo item 1 runtime: a 239 KiB ternary MLP over 28x28 pixels, in the browser.
 *
 * Format (little endian, written by zoo/export_mnist.py):
 *   "HSM1" <5i: version, n_in, hid, n_test, n_out>
 *   layer 1: hid*n_in/4 packed bytes (2-bit codes), hid fp32 scales, hid fp32 biases
 *   layer 2: same, hid*hid/4 bytes
 *   head: n_out*hid fp32 weights, n_out fp32 biases
 *   n_test * n_in uint8 pixels, n_test uint8 labels
 *
 * Two hidden layers of 512, ReLU, hidden weights ternary with a per-row scale. The whole forward pass is
 * 663,552 multiply-accumulates, so this is not a speed demonstration - it is a size demonstration.

 * Codes are decoded inside the inner loop rather than into a shadow array: a 166 KiB decode buffer would
 * double the footprint for a kernel nobody is timing.
 */

#include <stdint.h>

#define MAX_HID 1024

static const uint8_t *g_blob;
static int g_n_in, g_hid, g_n_test, g_n_out;
static const uint8_t *g_pack[2];
static const float *g_scale[2];
static const float *g_bias[2];
static const float *g_head_w;
static const float *g_head_b;
static float g_h1[MAX_HID], g_h2[MAX_HID], g_out[MAX_HID];

static inline int code_at(const uint8_t *pack, int idx) {
    int c = (pack[idx >> 2] >> (2 * (idx & 3))) & 3;
    return c == 2 ? -1 : c; /* 0, +1, -1 */
}

int hstm_init(const uint8_t *blob) {
    const uint32_t *hdr = (const uint32_t *)blob;
    if (blob[0] != 'H' || blob[1] != 'S' || blob[2] != 'M' || blob[3] != '1') return -1;
    if (hdr[1] != 3) return -2; /* version */
    g_n_in = (int)hdr[2];
    g_hid = (int)hdr[3];
    g_n_test = (int)hdr[4];
    g_n_out = (int)hdr[5];
    if (g_hid > MAX_HID || g_n_out > MAX_HID) return -3;
    g_blob = blob;
    long at = 24;
    for (int l = 0; l < 2; ++l) {
        long n_codes = (l == 0) ? (long)g_hid * g_n_in : (long)g_hid * g_hid;
        g_pack[l] = blob + at;
        at += n_codes / 4;
        g_scale[l] = (const float *)(blob + at);
        at += (long)g_hid * 4;
        g_bias[l] = (const float *)(blob + at);
        at += (long)g_hid * 4;
    }
    g_head_w = (const float *)(blob + at);
    at += (long)g_n_out * g_hid * 4;
    g_head_b = (const float *)(blob + at);
    return 0;
}

int hstm_n_test(void) { return g_n_test; }
int hstm_n_in(void) { return g_n_in; }

/* x: g_n_in pixels in 0..255. Returns the argmax over g_out logits; hstm_logits() has the rest. */
int hstm_forward(const uint8_t *x) {
    const int d0 = g_n_in, d1 = g_hid;
    for (int i = 0; i < d1; ++i) {
        const uint8_t *row = g_pack[0] + (long)i * d0 / 4;
        float acc = g_bias[0][i];
        for (int j = 0; j < d0; ++j) acc += (float)code_at(row, j) * g_scale[0][i] * (float)x[j] * (1.0f / 255.0f);
        g_h1[i] = acc > 0.0f ? acc : 0.0f;
    }
    for (int i = 0; i < d1; ++i) {
        const uint8_t *row = g_pack[1] + (long)i * d1 / 4;
        float acc = g_bias[1][i];
        for (int j = 0; j < d1; ++j) acc += (float)code_at(row, j) * g_scale[1][i] * g_h1[j];
        g_h2[i] = acc > 0.0f ? acc : 0.0f;
    }
    int best = 0;
    float best_v = -1e30f;
    for (int i = 0; i < g_n_out; ++i) {
        const float *row = g_head_w + (long)i * d1;
        float acc = g_head_b[i];
        for (int j = 0; j < d1; ++j) acc += row[j] * g_h2[j];
        g_out[i] = acc;
        if (acc > best_v) { best_v = acc; best = i; }
    }
    return best;
}

float hstm_logit(int i) { return g_out[i]; }

/* The embedded test images, so a page can prove parity without shipping MNIST separately. */
const uint8_t *hstm_test_pixels(int i) {
    long head = 24;
    head += (long)g_hid * g_n_in / 4 + (long)g_hid * 8;
    head += (long)g_hid * g_hid / 4 + (long)g_hid * 8;
    head += (long)g_n_out * g_hid * 4 + (long)g_n_out * 4;
    return g_blob + head + (long)i * g_n_in;
}

int hstm_test_label(int i) {
    long head = 24;
    head += (long)g_hid * g_n_in / 4 + (long)g_hid * 8;
    head += (long)g_hid * g_hid / 4 + (long)g_hid * 8;
    head += (long)g_n_out * g_hid * 4 + (long)g_n_out * 4;
    head += (long)g_n_test * g_n_in;
    return g_blob[head + i];
}
