/* BF16 GEMM: GPU (cwick_metal_gemm_bf16) against the CPU pool path.
 *
 * The layer-major prefill walk projects every dense tensor with
 * cwick_gemm_bf16, which dequantises a tile and calls cblas_sgemm on twelve
 * cores. This probe answers one question with numbers: for the shapes that
 * walk actually issues, is the Metal kernel faster, and by how much?
 *
 *   ./tools/bf16gemm [reps]
 *
 * It also reports the GPU result against the CPU one (max abs and max rel),
 * so a speed number can never be read without knowing whether the answer is
 * the same, and it times both row tiles (CWICK_BF16_GEMM is read at init, so
 * the narrow one has to be selected before cwick_metal_init).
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

static uint16_t f32_to_bf16(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* Shapes the prefill walk issues, per layer, times 40 layers. */
typedef struct { const char *name; int64_t n, k; } shape;

static const shape shapes[] = {
    { "lin_qkv   (GDN)",   8192, 2048 },
    { "lin_o     (GDN)",   2048, 4096 },
    { "attn_q    (full)", 12288, 2048 },
    { "attn_o    (full)",  2048, 4096 },
    { "shared_up (MoE)",   1024, 2048 },
    { "router",             256, 2048 },
};

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 5;
    if (reps < 1) reps = 1;
    const int64_t m = argc > 2 ? atoll(argv[2]) : 335;

    if (!cwick_metal_init()) {
        fprintf(stderr, "metal init failed\n");
        return 1;
    }
    printf("m = %lld activation rows, %d reps\n", (long long)m, reps);
    printf("%-16s %8s %8s %10s %10s %8s %8s %9s\n",
           "shape", "n", "k", "cpu ms", "gpu ms", "gflop/s", "speedup", "max|d|");

    double tot_cpu = 0, tot_gpu = 0;
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        const int64_t n = shapes[s].n, k = shapes[s].k;
        uint16_t *w = malloc((size_t)n * k * sizeof(uint16_t));
        float *x = malloc((size_t)m * k * sizeof(float));
        float *oc = malloc((size_t)m * n * sizeof(float));
        float *og = malloc((size_t)m * n * sizeof(float));
        if (!w || !x || !oc || !og) return 1;
        for (size_t i = 0; i < (size_t)n * k; i++)
            w[i] = f32_to_bf16((float)((int)(i * 1103515245u % 1999u) - 999) / 999.0f
                               * 0.05f);
        for (size_t i = 0; i < (size_t)m * k; i++)
            x[i] = (float)((int)(i * 22695477u % 2003u) - 1000) / 1000.0f;

        double t0 = now_ms();
        for (int r = 0; r < reps; r++)
            cwick_gemm_bf16(oc, m, k, n, x, w);
        double cpu_ms = (now_ms() - t0) / reps;

        /* One warm-up call: the first GEMM binds the pipeline and grows the
         * scratch buffers, and that cost is not part of a steady-state run. */
        if (!cwick_metal_gemm_bf16(w, x, og, (uint32_t)k, (uint32_t)n, (uint32_t)m)) {
            printf("%-16s %8lld %8lld %10.2f %10s\n", shapes[s].name,
                   (long long)n, (long long)k, cpu_ms, "reject");
            free(w); free(x); free(oc); free(og);
            continue;
        }
        double g0 = now_ms();
        for (int r = 0; r < reps; r++)
            cwick_metal_gemm_bf16(w, x, og, (uint32_t)k, (uint32_t)n, (uint32_t)m);
        double gpu_ms = (now_ms() - g0) / reps;

        double maxd = 0, maxrel = 0;
        for (size_t i = 0; i < (size_t)m * n; i++) {
            double d = fabs((double)oc[i] - og[i]);
            if (d > maxd) maxd = d;
            double den = fabs((double)oc[i]) + 1e-6;
            if (d / den > maxrel) maxrel = d / den;
        }
        double gflops = 2.0 * (double)m * (double)n * (double)k / (gpu_ms * 1e6);
        printf("%-16s %8lld %8lld %10.2f %10.2f %8.1f %7.2fx %9.2e\n",
               shapes[s].name, (long long)n, (long long)k, cpu_ms, gpu_ms,
               gflops, cpu_ms / gpu_ms, maxd);
        tot_cpu += cpu_ms;
        tot_gpu += gpu_ms;
        free(w); free(x); free(oc); free(og);
    }
    printf("%-16s %8s %8s %10.2f %10.2f %8s %7.2fx\n", "sum (one layer)",
           "", "", tot_cpu, tot_gpu, "", tot_cpu / tot_gpu);
    printf("  x40 layers: cpu %.1f ms/token, gpu %.1f ms/token\n",
           tot_cpu * 40.0 / (double)m, tot_gpu * 40.0 / (double)m);
    return 0;
}
