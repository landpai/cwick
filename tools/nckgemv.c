/* nckgemv.c -- check that nc_bf16_matvec_k is bit-identical to k separate
 * scalar nc_bf16_matvec calls (same f32 accumulation order) and report the
 * timing of: k x NEON matvec (default decode), k x scalar matvec, and the
 * scalar k-row GEMV. Pure C probe; read-only.
 *
 *   nckgemv [rows] [cols] [k]
 */
#include "nc_model.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static uint16_t f2bf(float f) {
    uint32_t b; memcpy(&b, &f, 4);
    return (uint16_t)((b + 0x8000u) >> 16);  /* round-to-nearest bf16 */
}

int main(int argc, char **argv) {
    int64_t rows = argc > 1 ? atoll(argv[1]) : 4096;
    int64_t cols = argc > 2 ? atoll(argv[2]) : 3072;
    int64_t k = argc > 3 ? atoll(argv[3]) : 15;
    uint16_t *w = (uint16_t *)malloc((size_t)rows * cols * sizeof(uint16_t));
    float **xs = (float **)malloc((size_t)k * sizeof(float *));
    float **ref = (float **)malloc((size_t)k * sizeof(float *));
    float **got = (float **)malloc((size_t)k * sizeof(float *));
    float **neon = (float **)malloc((size_t)k * sizeof(float *));
    if (!w || !xs || !ref || !got || !neon) return 1;
    for (int64_t i = 0; i < rows * cols; i++)
        w[i] = f2bf(0.02f * (float)((i * 2654435761u) % 1000) - 0.01f);
    for (int64_t j = 0; j < k; j++) {
        xs[j] = (float *)malloc((size_t)cols * sizeof(float));
        ref[j] = (float *)malloc((size_t)rows * sizeof(float));
        got[j] = (float *)malloc((size_t)rows * sizeof(float));
        neon[j] = (float *)malloc((size_t)rows * sizeof(float));
        if (!xs[j] || !ref[j] || !got[j] || !neon[j]) return 1;
        for (int64_t c = 0; c < cols; c++)
            xs[j][c] = 0.5f * sinf(0.001f * (float)(j * cols + c));
    }

    /* default NEON path (env unset) */
    nc_bf16_set_scalar(0);
    double t0 = now_ms();
    for (int64_t j = 0; j < k; j++) nc_bf16_matvec(w, xs[j], neon[j], rows, cols);
    double t_neon = now_ms() - t0;

    /* scalar per-row reference + scalar k-row GEMV */
    nc_bf16_set_scalar(1);
    t0 = now_ms();
    for (int64_t j = 0; j < k; j++) nc_bf16_matvec(w, xs[j], ref[j], rows, cols);
    double t_scalar = now_ms() - t0;
    t0 = now_ms();
    nc_bf16_matvec_k(w, (const float *const *)xs, got, k, rows, cols);
    double t_krow = now_ms() - t0;

    int exact = 1;
    for (int64_t j = 0; j < k && exact; j++)
        if (memcmp(ref[j], got[j], (size_t)rows * sizeof(float)) != 0) exact = 0;

    /* how close is NEON to scalar (informational, not required equal) */
    double maxd = 0;
    for (int64_t j = 0; j < k; j++)
        for (int64_t r = 0; r < rows; r++) {
            double d = fabs((double)neon[j][r] - ref[j][r]);
            if (d > maxd) maxd = d;
        }

    printf("rows=%lld cols=%lld k=%lld\n", (long long)rows, (long long)cols, (long long)k);
    printf("k-row GEMV == k x scalar matvec (bit-exact): %s\n", exact ? "YES" : "NO");
    printf("NEON vs scalar maxabs: %.6g (expected non-zero; different reduction)\n", maxd);
    printf("time: neon(k x)=%.2f ms  scalar(k x)=%.2f ms  krow(scalar)=%.2f ms\n",
           t_neon, t_scalar, t_krow);
    printf("scalar krow vs scalar k x: %.2fx\n", t_scalar / (t_krow > 0 ? t_krow : 1));
    return exact ? 0 : 2;
}
