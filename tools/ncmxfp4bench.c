/* ncmxfp4bench.c -- MXFP4 expert GEMV timing: K single-token passes vs the
 * shared-weight multi-token kernel. Pure C probe. */
#include "cwick.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double now_ms(void) {
    return (double)cwick_prof_ns() / 1e6;
}

static void run_shape(int rows, int cols, int K) {
    size_t pb = (size_t)rows * (size_t)(cols / 2);
    size_t sb = (size_t)rows * (size_t)(cols / 32);
    uint8_t *pack = (uint8_t *)malloc(pb);
    uint8_t *scl = (uint8_t *)malloc(sb);
    float *X = (float *)malloc((size_t)K * (size_t)cols * sizeof(float));
    float *Y1 = (float *)malloc((size_t)K * (size_t)rows * sizeof(float));
    float *Y2 = (float *)malloc((size_t)K * (size_t)rows * sizeof(float));
    if (!pack || !scl || !X || !Y1 || !Y2) exit(1);
    for (size_t i = 0; i < pb; i++) pack[i] = (uint8_t)((i * 73u + 11u) & 0xffu);
    for (size_t i = 0; i < sb; i++) scl[i] = (uint8_t)(124 + (int)(i % 7));
    for (int t = 0; t < K; t++)
        for (int i = 0; i < cols; i++)
            X[(size_t)t * cols + i] = 0.1f * (float)((i % 9) - 4) + 0.01f * (float)t;

    for (int t = 0; t < K; t++)
        mxfp4_gemv_rows(pack, scl, X + (size_t)t * cols,
                        Y1 + (size_t)t * rows, 0, rows, cols);
    mxfp4_gemv_rows_k(pack, scl, X, Y2, 0, rows, cols, K);
    double md = 0.0;
    for (int64_t i = 0; i < (int64_t)K * rows; i++) {
        double d = fabs((double)Y1[i] - Y2[i]);
        if (d > md) md = d;
    }

    const int N = 5;
    double t0 = now_ms();
    for (int it = 0; it < N; it++)
        for (int t = 0; t < K; t++)
            mxfp4_gemv_rows(pack, scl, X + (size_t)t * cols,
                            Y1 + (size_t)t * rows, 0, rows, cols);
    double t_single = (now_ms() - t0) / N;
    t0 = now_ms();
    for (int it = 0; it < N; it++)
        mxfp4_gemv_rows_k(pack, scl, X, Y2, 0, rows, cols, K);
    double t_k = (now_ms() - t0) / N;
    printf("[%dx%d] K=%d: single %.2f ms  krow %.2f ms  ratio %.2fx  maxabs %.3g\n",
           rows, cols, K, t_single, t_k, t_single / (t_k > 0 ? t_k : 1), md);
    free(pack); free(scl); free(X); free(Y1); free(Y2);
}

int main(void) {
    for (int K = 1; K <= 5; K++) run_shape(4096, 768, K);
    for (int K = 1; K <= 5; K++) run_shape(768, 4096, K);
    return 0;
}
