/* gpubench.c -- raw Metal path throughput probes for the NemoChonk sizes. */
#include "cwick.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

int main(void) {
    cwick_metal_force(1);
    const size_t maxw = 128ull << 20;
    void *w = NULL;
    if (posix_memalign(&w, 4096, maxw)) return 1;
    memset(w, 0x3c, maxw);
    cwick_metal_adopt(w, maxw);
    float *x = NULL, *y = NULL;
    if (posix_memalign((void **)&x, 4096, 128 * 4096 * 4)) return 1;
    if (posix_memalign((void **)&y, 4096, 128 * 16384 * 4)) return 1;
    memset(x, 0, 128 * 4096 * 4);
    memset(y, 0, 128 * 16384 * 4);

    struct { const char *name; int k, cols, rows_items; } shapes[] = {
        {"wq 3072x3072", 3072, 3072, 1},
        {"wk 3072x9216", 3072, 9216, 1},
        {"wv 3072x4608", 3072, 4608, 1},
        {"sw1 3072x4096", 3072, 4096, 1},
        {"head 3072x16384", 3072, 16384, 1},
    };
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        int k = shapes[si].k, cols = shapes[si].cols;
        double bytes = (double)k * cols * 2.0;
        int N = 30;
        /* single item */
        double t0 = now_ms();
        for (int it = 0; it < N; it++) {
            void *b = cwick_metal_bf16_batch_begin();
            int ok = b && cwick_metal_bf16_batch_add(b, w, x, y, k, cols);
            ok = ok && cwick_metal_bf16_batch_end(b);
            if (!ok) { printf("bf16_batch %s FAILED\n", shapes[si].name); break; }
        }
        double ms = (now_ms() - t0) / N;
        printf("bf16_batch  %-18s k=%d cols=%d: %.3f ms  %.1f GB/s\n",
               shapes[si].name, k, cols, ms, bytes / (ms * 1e6));
    }
    /* grouped: 4 different matrices in one batch */
    {
        int regs[4][2] = {{3072, 9216}, {3072, 4608}, {3072, 3072}, {3072, 4096}};
        double bytes = 0; for (int i = 0; i < 4; i++) bytes += (double)regs[i][0] * regs[i][1] * 2.0;
        int N = 30; double t0 = now_ms();
        for (int it = 0; it < N; it++) {
            void *b = cwick_metal_bf16_batch_begin();
            int ok = b != NULL;
            for (int i = 0; i < 4 && ok; i++)
                ok = cwick_metal_bf16_batch_add(b, (char *)w + (size_t)i * (16u << 20),
                                                x, y, regs[i][0], regs[i][1]);
            ok = ok && cwick_metal_bf16_batch_end(b);
            if (!ok) { printf("bf16_batch grouped FAILED at %d\n", it); break; }
        }
        double ms = (now_ms() - t0) / N;
        printf("bf16_batch  grouped 4 items: %.3f ms  %.1f GB/s\n", ms, bytes / (ms * 1e6));
    }
    /* MMA batch for m = 1, 18, 64, 128 */
    int ms_list[] = {1, 18, 32, 64, 128};
    for (int mi = 0; mi < 5; mi++) {
        int m = ms_list[mi], k = 3072, cols = 9216;
        double bytes = (double)k * cols * 2.0;
        double flops = 2.0 * m * k * cols;
        int N = 20; double t0 = now_ms();
        for (int it = 0; it < N; it++) {
            void *b = cwick_metal_gemm_bf16_batch_begin();
            int ok = b && cwick_metal_gemm_bf16_batch_add(b, w, x, y, k, cols, m);
            ok = ok && cwick_metal_gemm_bf16_batch_end(b);
            if (!ok) { printf("mma m=%d FAILED\n", m); break; }
        }
        double ms = (now_ms() - t0) / N;
        printf("mma_batch   m=%-3d k=%d cols=%d: %.3f ms  %.1f GB/s %.2f TFLOPS\n",
               m, k, cols, ms, bytes / (ms * 1e6), flops / (ms * 1e9));
    }
    /* MXFP4 packed batch: one expert w1 (k=768, cols=4096) x10 */
    {
        int k = 768, cols = 4096;
        size_t pb = (size_t)cols * (k / 2), sb = (size_t)cols * (k / 32);
        int N = 30; double t0 = now_ms();
        for (int it = 0; it < N; it++) {
            void *b = cwick_metal_ik_packed_batch_begin();
            int ok = b != NULL;
            for (int j = 0; j < 10 && ok; j++) {
                ok = cwick_metal_ik_packed_batch_add(
                    b, (char *)w + (size_t)j * 2u * 1024 * 1024,
                    (char *)w + 64u * 1024 * 1024 + (size_t)j * 65536, 1.0f,
                    x, y + j * cols, (uint32_t)k, (uint32_t)cols, 0, 3);
            }
            ok = ok && cwick_metal_ik_packed_batch_end(b);
            if (!ok) { printf("ik mxfp4 x10 FAILED at %d\n", it); break; }
        }
        double ms = (now_ms() - t0) / N;
        printf("ik_mxfp4    x10 (k=768 cols=4096): %.3f ms  %.1f GB/s\n",
               ms, 10.0 * (pb + sb) / (ms * 1e6));
        t0 = now_ms();
        for (int it = 0; it < N; it++) {
            void *b = cwick_metal_ik_packed_batch_begin();
            int ok = b != NULL;
            for (int j = 0; j < 10 && ok; j++) {
                ok = cwick_metal_ik_packed_batch_add(
                    b, (char *)w + (size_t)j * 2u * 1024 * 1024,
                    (char *)w + 64u * 1024 * 1024 + (size_t)j * 65536, 1.0f,
                    x, y + j * 768, (uint32_t)4096, (uint32_t)768, 0, 3);
            }
            ok = ok && cwick_metal_ik_packed_batch_end(b);
            if (!ok) { printf("ik mxfp4 w2 x10 FAILED at %d\n", it); break; }
        }
        ms = (now_ms() - t0) / N;
        printf("ik_mxfp4    x10 w2 (k=4096 cols=768): %.3f ms\n", ms);
    }
    return 0;
}
