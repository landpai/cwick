/* Measure the single-worker column kernel cost for one Qwen4 routed-expert
 * projection (k=2048, cols=512): FP8 block-scaled vs pre-dequantised BF16.
 * Both run on the calling thread with no pool dispatch, so the difference is
 * purely the kernel. Pure C; shell only builds and runs it. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include "cwick.h"
#include "util.h"

static float rndf(void) { return (float)((rand() % 20001) - 10000) / 10000.0f; }

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    const int64_t k = 2048, cols = 512, ncb = k / 128;
    const int N = 400;
    uint8_t *w8 = (uint8_t *)malloc((size_t)k * cols);
    uint16_t *w16 = (uint16_t *)malloc((size_t)k * cols * 2);
    float *scale = (float *)malloc((size_t)(cols / 128) * (size_t)ncb * sizeof(float));
    float *in = (float *)malloc((size_t)k * sizeof(float));
    float *out = (float *)malloc((size_t)cols * sizeof(float));
    if (!w8 || !w16 || !scale || !in || !out) return 1;
    srand(12345);
    /* Real expert bytes: the block scale keeps weights well inside the normal
     * range, so exponent-field-zero (zero/subnormal) is only ~0.011% of bytes.
     * Random bytes would have ~6% subnormals and trigger the scalar fallback
     * path, inflating the FP8 cost by orders of magnitude. Force a nonzero
     * exponent and a modest mantissa so the fast NEON path is exercised. */
    for (int64_t i = 0; i < k * cols; i++) {
        uint8_t b = (uint8_t)((rand() & 7) | (((rand() % 13) + 2) << 3) | ((rand() & 1) << 7));
        w8[i] = b;
        w16[i] = (uint16_t)(rand() & 65535);
    }
    for (int i = 0; i < (cols / 128) * ncb; i++) scale[i] = 0.015625f;
    for (int i = 0; i < k; i++) in[i] = rndf();

    cwick_gemv_fp8_sub(out, k, cols, 0, cols, in, w8, scale, ncb);
    cwick_gemv_bf16_serial(out, k, cols, in, w16);
    uint64_t t0 = cwick_prof_ns();
    for (int i = 0; i < N; i++) cwick_gemv_fp8_sub(out, k, cols, 0, cols, in, w8, scale, ncb);
    uint64_t t1 = cwick_prof_ns();
    for (int i = 0; i < N; i++) cwick_gemv_bf16_serial(out, k, cols, in, w16);
    uint64_t t2 = cwick_prof_ns();
    double fp8 = (double)(t1 - t0) / 1e3 / N;
    double bf16 = (double)(t2 - t1) / 1e3 / N;
    printf("gemvbench k=%lld cols=%lld: fp8 %.2f us/call, bf16 %.2f us/call, speedup %.2fx\n",
           (long long)k, (long long)cols, fp8, bf16, fp8 / bf16);
    free(w8); free(w16); free(scale); free(in); free(out);
    return 0;
}
