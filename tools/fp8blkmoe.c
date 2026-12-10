/* Block-scaled FP8 GEMM leaf against a scalar reference.
 *
 * The routed-expert grouped path has two halves that can both be wrong: the
 * kernel (tile mapping, stage geometry and the folded scale) and the plumbing
 * that gathers rows per expert and hands them over with offsets. This probe
 * calls only the kernel, through the same bridge the model calls, with the
 * real shapes of one Qwen4 expert (k=2048, n=512, and m from 1 to 64), so a
 * disagreement here is the kernel and nowhere else.
 *
 *   ./tools/fp8blkmoe [cols] [k] [rows] [reps]
 *
 * Defaults are the gate/up wave: cols 512, k 2048, rows 16.
 */
#include "cwick.h"

int cwick_metal_init(void);

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static unsigned g_seed = 99991u;
static float frand(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)((g_seed >> 8) & 0xffffu) / 32768.0f - 1.0f;
}

/* E4M3 decode, identical to the shader's helper so the reference differs only
 * in accumulation (double here) and in not rounding anything to half. */
static float fp8(unsigned char b) {
    const int sign = (int)(b >> 7) & 1;
    const int exp = (int)(b >> 3) & 0xF;
    const int man = (int)(b & 7);
    float v;
    if (exp == 0) v = (float)man * 0x1p-9f;
    else v = (1.0f + (float)man / 8.0f) * ldexpf(1.0f, exp - 7);
    return sign ? -v : v;
}

int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 512;
    const int k = argc > 2 ? atoi(argv[2]) : 2048;
    int rows = argc > 3 ? atoi(argv[3]) : 16;
    const int reps = argc > 4 ? atoi(argv[4]) : 3;
    if (n <= 0 || k <= 0 || rows <= 0 || (k % 128) || (n % 64)) {
        fprintf(stderr, "usage: %s [cols] [k] [rows] [reps]  (k%%128==0, cols%%64==0)\n",
                argv[0]);
        return 1;
    }
    cwick_metal_force(1);   /* the model runs --backend metal; autotune is off that path */
    if (!cwick_metal_init()) { fprintf(stderr, "metal init failed\n"); return 1; }

    const int ncb = k / 128;
    const int srows = (n + 127) / 128;
    /* Weights: bytes drawn uniformly over the E4M3 range, scales drawn around
     * 1e-3 the way a per-128x128 inverse scale looks after quantisation. */
    unsigned char *w = malloc((size_t)n * k);
    float *sc = malloc((size_t)srows * ncb * sizeof(float));
    if (!w || !sc) return 1;
    for (size_t i = 0; i < (size_t)n * k; i++) {
        g_seed = g_seed * 1664525u + 1013904223u;
        unsigned char b = (unsigned char)((g_seed >> 16) & 0x7fu);
        /* 0x7f is the E4M3 NaN encoding; a checkpoint never contains one and
         * the shader maps it to NaN by design, so keep the probe finite. */
        if (b == 0x7fu) b = 0x7eu;
        w[i] = b;
    }
    for (int i = 0; i < srows * ncb; i++) sc[i] = 0.5e-3f + 1e-3f * (frand() * 0.5f + 0.5f);

    float *x = malloc((size_t)rows * k * sizeof(float));
    float *og = malloc((size_t)rows * n * sizeof(float));
    float *oc = malloc((size_t)rows * n * sizeof(float));
    if (!x || !og || !oc) return 1;
    for (size_t i = 0; i < (size_t)rows * k; i++) x[i] = frand() * 1.5f;
    memset(og, 0, (size_t)rows * n * sizeof(float));

    void *b = cwick_metal_batch_begin();
    if (!b) { fprintf(stderr, "batch begin failed\n"); return 1; }
    if (!cwick_metal_batch_gemm_blk(b, w, sc, x, og, k, n, ncb, rows, k)) {
        fprintf(stderr, "kernel refused the shape (k=%%d cols=%%d)\n", k, n);
        cwick_metal_batch_abort(b);
        return 1;
    }
    if (!cwick_metal_batch_end(b)) { fprintf(stderr, "batch end failed\n"); return 1; }

    /* The model puts every active expert of a layer into one command buffer
     * (256 of them), so timing a single dispatch would measure launch latency.
     * GROUP entries per batch is the closest this probe gets to that shape. */
    const int GROUP = 16;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        void *bb = cwick_metal_batch_begin();
        for (int g = 0; g < GROUP; g++)
            cwick_metal_batch_gemm_blk(bb, w, sc, x, og, k, n, ncb, rows, k);
        cwick_metal_batch_end(bb);
    }
    const double ms = (now_ms() - t0) / (double)reps / (double)GROUP;

    for (int r = 0; r < rows; r++) {
        for (int c = 0; c < n; c++) {
            double acc = 0.0;
            const float s = sc[(size_t)(c / 128) * ncb];
            const unsigned char *wr = w + (size_t)c * k;
            const float *xr = x + (size_t)r * k;
            /* Per-128-k block: accumulate unscaled, then apply that block's
             * factor, which is what the checkpoint's geometry means. */
            for (int blk = 0; blk < ncb; blk++) {
                double part = 0.0;
                for (int j = 0; j < 128; j++) part += (double)fp8(wr[blk * 128 + j]) * (double)xr[blk * 128 + j];
                acc += part * (double)sc[(size_t)(c / 128) * ncb + blk];
            }
            oc[(size_t)r * n + c] = (float)acc;
            (void)s;
        }
    }

    double dot = 0, sa = 0, sb = 0, mx = 0, peak = 0, sd = 0;
    for (size_t i = 0; i < (size_t)rows * n; i++) {
        const double a = og[i], c = oc[i], d = fabs(a - c);
        dot += a * c; sa += a * a; sb += c * c; sd += d * d;
        if (d > mx) mx = d;
        if (fabs(c) > peak) peak = fabs(c);
    }
    printf("cols %d k %d rows %d ncb %d\n", n, k, rows, ncb);
    printf("  %.3f ms   %.1f GFLOP/s (%.1f useful)\n", ms,
           2.0 * (double)rows * n * k / (ms * 1e6),
           2.0 * (double)rows * n * k / (ms * 1e6));
    printf("  vs scalar: cos %.6f  max|d| %.3e  rms(d) %.3e  peak %.4f\n",
           dot / sqrt(sa * sb), mx, sqrt(sd / (double)((size_t)rows * n)), peak);
    if (rows <= 2) {
        for (int c = 0; c < n && c < 8; c++)
            printf("    c%-3d gpu %.6e  ref %.6e\n", c, og[c], oc[c]);
    }
    free(w); free(sc); free(x); free(og); free(oc);
    return 0;
}
