/* hstcodec -- the native decoder: one forward (wasm/hst.c compiled for SSE2), one range coder, one
 * flat model file. Decodes an archive byte-exactly in under 32 MiB of resident memory, streaming the
 * decoded bytes back into the window that produced them.
 *
 *   gcc -O3 -mavx2 -ffp-contract=off -DHST_NATIVE -I native native/hstcodec.c native/coder.c wasm/hst.c -o native/hstcodec
 *
 *   native/hstcodec encode --model _tmp/enwik8_model.bin --in raw.bin --n 100000 --out a.hsz
 *   native/hstcodec decode --model _tmp/enwik8_model.bin --in a.hsz --out back.bin
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <math.h>
#include <windows.h>
#include <psapi.h>

#include "coder.h"
#include "hst.h"
#include "order1.h"

#define SEQ_MAX 512

static uint32_t crc32_put(uint32_t c, const uint8_t *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1)));
    }
    return c;
}

static uint32_t crc32_of(const uint8_t *p, size_t n) { return ~crc32_put(0xFFFFFFFFu, p, n); }

static uint8_t *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc((size_t)sz + 1);
    if (!b || fread(b, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    fclose(f);
    *len = (size_t)sz;
    return b;
}

static void mem_report(const char *what, double secs, size_t bytes) {
    PROCESS_MEMORY_COUNTERS pmc;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        fprintf(stderr, "GetProcessMemoryInfo failed\n");
        exit(2);
    }
    printf(
        "%s: %zu bytes, %.1f s, %.1f B/s, peak working set %llu KiB, private %llu KiB\n", what, bytes, secs,
        secs > 0 ? (double)bytes / secs : 0.0, (unsigned long long)(pmc.PeakWorkingSetSize >> 10),
        (unsigned long long)(pmc.PagefileUsage >> 10));
}

static void softmax(const float *logits, int n, float *out) {
    float mx = logits[0];
    for (int i = 1; i < n; i++)
        if (logits[i] > mx) mx = logits[i];
    double s = 0.0;
    for (int i = 0; i < n; i++) {
        out[i] = expf(logits[i] - mx);
        s += (double)out[i];
    }
    float inv = (float)(1.0 / s);
    for (int i = 0; i < n; i++) out[i] *= inv;
}

static double now(void) {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart;
}

static void put32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static uint32_t get32(const uint8_t **p) {
    uint32_t v;
    memcpy(&v, *p, 4);
    *p += 4;
    return v;
}

static long file_size(FILE *f) { /* bits sit in the FILE buffer until fflush, so measure after it */
    fflush(f);
    long cur = ftell(f);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, cur, SEEK_SET);
    return sz;
}

static int copy_file(FILE *src, FILE *dst) {
    uint8_t *b = malloc(1u << 20);
    if (!b) return -1;
    rewind(src);
    size_t got;
    while ((got = fread(b, 1, 1u << 20, src)) > 0)
        if (fwrite(b, 1, got, dst) != got) {
            free(b);
            return -1;
        }
    free(b);
    return 0;
}

static int load_model(const char *path) {
    size_t len;
    uint8_t *blob = slurp(path, &len);
    if (hst_init(blob, (int)len) < 0) {
        fprintf(stderr, "hst_init refused %s\n", path);
        exit(2);
    }
    printf("model: %d vocab, ctx %d, d %d\n", hst_vocab(), hst_ctx(), hst_dim(0));
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s encode|decode --model M --in I [--n N] --out O\n", argv[0]);
        return 2;
    }
    const char *verb = argv[1], *model = NULL, *in = NULL, *out = NULL;
    long n = -1;
    int fallback = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--model")) model = argv[++i];
        else if (!strcmp(argv[i], "--in")) in = argv[++i];
        else if (!strcmp(argv[i], "--out")) out = argv[++i];
        else if (!strcmp(argv[i], "--n")) n = atol(argv[++i]);
        else if (!strcmp(argv[i], "--fallback")) fallback = 1;
        else {
            fprintf(stderr, "unknown arg %s\n", argv[i]);
            return 2;
        }
    }
    if (!model || !in) return 2;
    load_model(model);
    const int vocab = hst_vocab(), seq = hst_ctx() > SEQ_MAX ? SEQ_MAX : hst_ctx();
    static float probs[32768];
    static int64_t cum[32769];

    if (!strcmp(verb, "encode")) {
        if (!out) return 2;
        FILE *fi = fopen(in, "rb");
        if (!fi) {
            fprintf(stderr, "cannot open %s", in);
            fputc(10, stderr);
            return 2;
        }
        /* pass one: length and crc, streamed, so the header needs no patching and nothing whole is held */
        long len = 0;
        uint32_t crc = 0xFFFFFFFFu;
        const size_t CHUNK = 1u << 20;
        uint8_t *buf = malloc(CHUNK);
        size_t got;
        while ((got = fread(buf, 1, CHUNK, fi)) > 0) {
            crc = crc32_put(crc, buf, got);
            len += (long)got;
        }
        long total = n >= 0 && n < len ? n : len;
        if (total < 2) return 2;
        crc = ~crc;
        if (total < len) { /* the crc must cover exactly the coded prefix */
            rewind(fi);
            crc = 0xFFFFFFFFu;
            long left = total;
            while (left > 0) {
                size_t want = (size_t)left < CHUNK ? (size_t)left : CHUNK;
                got = fread(buf, 1, want, fi);
                if (!got) break;
                crc = crc32_put(crc, buf, got);
                left -= (long)got;
            }
            crc = ~crc;
        }
        rewind(fi);
        /* --fallback codes both models and keeps the smaller, so a file the LM was never trained on
         * cannot expand past a trivial counter; both candidates go to temp files because the choice
         * needs both sizes, and one flag byte in front says which follows. */
        FILE *fh = fallback ? tmpfile() : fopen(out, "wb");
        if (!fh) return 2;
        fwrite("HSZ2", 1, 4, fh);
        put32(fh, 1);
        put32(fh, (uint32_t)total);
        put32(fh, crc);
        int first = fgetc(fi);
        fputc(first, fh);
        rewind(fi); /* the coding loop wants byte 0 first: hst_step(raw[0]) predicts byte 1 */
        const size_t RBUF = 1u << 20;
        uint8_t *raw = malloc(RBUF);
        size_t have = 0, at = 0;
        rc_enc *e = rc_enc_new(fh);
        hst_reset();
        double t0 = now();
        for (long p = 1; p < total; p++) {
            if (at == have) {
                have = fread(raw, 1, RBUF, fi);
                at = 0;
                if (!have) break;
            }
            if (p % seq == 1) hst_reset();
            hst_step(raw[at++]);
            softmax(hst_logits(), vocab, probs);
            int64_t tot;
            rc_quantise(probs, vocab, cum, &tot);
            int sym = raw[at];
            rc_enc_write(e, cum[sym], cum[sym + 1], tot);
        }
        uint64_t nbits = rc_enc_finish(e);
        double dt = now() - t0;
        long alen = 0;
        if (!fallback) {
            fclose(fh);
            fclose(fi);
            FILE *fa = fopen(out, "rb");
            if (fa) {
                fseek(fa, 0, SEEK_END);
                alen = ftell(fa);
                fclose(fa);
            }
        } else {
            long lm_size = file_size(fh);
            if (fseek(fi, 1, SEEK_SET) != 0) return 2;
            FILE *fo1 = tmpfile();
            if (!fo1) return 2;
            fwrite("HSZ2", 1, 4, fo1);
            put32(fo1, 1);
            put32(fo1, (uint32_t)total);
            put32(fo1, crc);
            fputc(first, fo1);
            o1_model *m1 = o1_new();
            rc_enc *e1 = rc_enc_new(fo1);
            long left = total - 1;
            while (left > 0) {
                size_t want = (size_t)left < RBUF ? (size_t)left : RBUF;
                size_t got1 = fread(raw, 1, want, fi);
                if (!got1) break;
                o1_encode(m1, raw, got1, e1);
                left -= (long)got1;
            }
            uint64_t nbits1 = rc_enc_finish(e1);
            long o1_size = file_size(fo1);
            int use_o1 = o1_size < lm_size;
            FILE *fo = fopen(out, "wb");
            if (!fo) return 2;
            fputc(use_o1 ? 1 : 0, fo);
            if (copy_file(use_o1 ? fo1 : fh, fo) < 0) return 2;
            fclose(fo);
            printf("fallback: byte lm %ld bytes, order-1 %ld bytes, keeping %s", lm_size, o1_size,
                   use_o1 ? "order-1" : "byte lm");
            putchar(10);
            alen = (use_o1 ? o1_size : lm_size) + 1;
            nbits = use_o1 ? nbits1 : nbits;
            o1_free(m1);
            fclose(fo1);
            fclose(fh);
            fclose(fi);
        }
        printf("coded %ld bytes -> %ld archive bytes = %.4f bits/byte", total, alen, (double)nbits / total);
        putchar(10);
        mem_report(fallback ? "encode (fallback)" : "encode", dt, (size_t)total);
        free(raw);
        free(buf);
        return 0;
    }

    if (!strcmp(verb, "decode")) {
        if (!out) return 2;
        FILE *fi = fopen(in, "rb");
        if (!fi) {
            fprintf(stderr, "cannot open %s", in);
            fputc(10, stderr);
            return 2;
        }
        uint8_t hdr[17];
        int order1 = 0;
        int head = fgetc(fi);
        if (head < 0) return 2;
        if (head <= 1) { /* a flag byte, then the same header: 0 = byte lm, 1 = order-1 */
            order1 = head;
            if (fread(hdr, 1, 4, fi) != 4 || memcmp(hdr, "HSZ2", 4) || fread(hdr + 4, 1, 13, fi) != 13) {
                fprintf(stderr, "not a HSZ2 archive");
                fputc(10, stderr);
                return 2;
            }
        } else {
            hdr[0] = (uint8_t)head;
            if (fread(hdr + 1, 1, 16, fi) != 16 || memcmp(hdr, "HSZ2", 4)) {
                fprintf(stderr, "not a HSZ2 archive");
                fputc(10, stderr);
                return 2;
            }
        }
        uint32_t ver = (uint32_t)hdr[4] | (uint32_t)hdr[5] << 8 | (uint32_t)hdr[6] << 16 |
                       (uint32_t)hdr[7] << 24;
        uint32_t total = (uint32_t)hdr[8] | (uint32_t)hdr[9] << 8 | (uint32_t)hdr[10] << 16 |
                         (uint32_t)hdr[11] << 24;
        uint32_t crc = (uint32_t)hdr[12] | (uint32_t)hdr[13] << 8 | (uint32_t)hdr[14] << 16 |
                       (uint32_t)hdr[15] << 24;
        if (ver != 1 || total < 2) {
            fprintf(stderr, "archive version %u, %u bytes", ver, total);
            fputc(10, stderr);
            return 2;
        }
        FILE *fo = fopen(out, "wb");
        if (!fo) return 2;
        const size_t WBUF = 1u << 20;
        uint8_t *back = malloc(WBUF);
        size_t have = 0;
        uint32_t got_crc = 0xFFFFFFFFu;
        int prev = hdr[16];
        got_crc = crc32_put(got_crc, (const uint8_t *)&prev, 1);
        back[have++] = (uint8_t)prev;
        if (order1) {
            o1_model *m1 = o1_new();
            rc_dec *d1 = rc_dec_new_file(fi);
            double t1 = now();
            for (uint32_t p = 1; p < total; p++) {
                uint8_t sym;
                o1_decode(m1, d1, &sym, 1);
                prev = sym;
                got_crc = crc32_put(got_crc, (const uint8_t *)&prev, 1);
                back[have++] = (uint8_t)prev;
                if (have == WBUF) {
                    fwrite(back, 1, have, fo);
                    have = 0;
                }
            }
            if (have) fwrite(back, 1, have, fo);
            fclose(fo);
            fclose(fi);
            int ok1 = ~got_crc == crc;
            mem_report("decode (order-1)", now() - t1, (size_t)total);
            printf("round trip: %u bytes, crc match %s", total, ok1 ? "True" : "False");
            putchar(10);
            o1_free(m1);
            return ok1 ? 0 : 1;
        }
        rc_dec *d = rc_dec_new_file(fi);
        hst_reset();
        double t0 = now();
        for (uint32_t p = 1; p < total; p++) {
            if (p % seq == 1) hst_reset();
            hst_step(prev);
            softmax(hst_logits(), vocab, probs);
            int64_t tot;
            rc_quantise(probs, vocab, cum, &tot);
            int64_t t = rc_dec_target(d, tot);
            int sym = 0;
            while (cum[sym + 1] <= t) sym++;
            prev = sym;
            rc_dec_update(d, cum[sym], cum[sym + 1], tot);
            got_crc = crc32_put(got_crc, (const uint8_t *)&prev, 1);
            back[have++] = (uint8_t)prev;
            if (have == WBUF) {
                fwrite(back, 1, have, fo);
                have = 0;
            }
        }
        if (have) fwrite(back, 1, have, fo);
        fclose(fo);
        fclose(fi);
        double dt = now() - t0;
        int ok = ~got_crc == crc;
        mem_report("decode", dt, (size_t)total);
        printf("round trip: %u bytes, crc match %s", total, ok ? "True" : "False");
        putchar(10);
        return ok ? 0 : 1;
    }

    if (!strcmp(verb, "probe")) { /* the same logits the coder sees, for the torch parity check */
        size_t len;
        uint8_t *raw = slurp(in, &len);
        long total = n >= 0 && (size_t)n < len ? n : (long)len;
        hst_reset();
        for (long p = 1; p < total; p++) {
            if (p % seq == 1) hst_reset();
            hst_step(raw[p - 1]);
            float *lg = hst_logits();
            int top = 0;
            for (int i = 1; i < vocab; i++)
                if (lg[i] > lg[top]) top = i;
            printf("p=%ld top=%d logit=%.6f l0=%.6f l1=%.6f l2=%.6f l3=%.6f", p, top, lg[top], lg[0], lg[1],
                   lg[2], lg[3]);
            for (int i = 0; i < vocab; i++) printf(" %.6f", lg[i]);
            printf("\n");
        }
        free(raw);
        return 0;
    }

    fprintf(stderr, "unknown verb %s\n", verb);
    return 2;
}
