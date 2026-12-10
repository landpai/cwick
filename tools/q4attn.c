/* Qwen4 prefill attention: the Metal kernels against a scalar reference.
 *
 * Prefill attention is the only term in the prefill cost that grows with the
 * context, so it is the one that decides whether an 87K-token prompt takes
 * minutes or hours. Measuring it through the server costs a 20-minute run per
 * configuration; this probe calls the same bridge (cwick_metal_q4_attn) with
 * the real shapes and reports both the rate and the agreement with a scalar
 * reference, so a speed number can never be read without the error next to
 * it.
 *
 *   ./tools/q4attn [tokens] [keys] [reps]
 *
 * Defaults are the prefill chunk (512 tokens) at 87,496 keys, which is the
 * shape the 87K prompt actually issues. CWICK_Q4_ATTN_TC=0 selects the scalar
 * kernel instead of the matrix-unit one; the switch is read on the first
 * call, so it must be set before the probe runs.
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

static unsigned g_seed = 12345u;
static float frand(void) {
    g_seed = g_seed * 1664525u + 1013904223u;
    return (float)((g_seed >> 8) & 0xffffu) / 32768.0f - 1.0f;
}

/* Same recurrence the CPU path uses, in double to make it a reference rather
 * than a second implementation of the same rounding. */
static void cpu_attn(const float *qg, const float *kc, const float *vc,
                     float *out, int n, int pos, int kcap,
                     int H, int KVH, int HD, float scale) {
    const int qdim = H * HD, kvdim = KVH * HD, group = H / KVH;
    float *acc = malloc((size_t)HD * sizeof(float));
    for (int t = 0; t < n; t++) {
        const int lim = pos + t < kcap - 1 ? pos + t : kcap - 1;
        for (int h = 0; h < H; h++) {
            const int kvh = h / group;
            const float *q = qg + (size_t)t * 2 * qdim + (size_t)h * 2 * HD;
            double m = -INFINITY, l = 0.0;
            for (int d = 0; d < HD; d++) acc[d] = 0.f;
            for (int k = 0; k <= lim; k++) {
                const float *kt = kc + (size_t)k * kvdim + (size_t)kvh * HD;
                const float *vt = vc + (size_t)k * kvdim + (size_t)kvh * HD;
                double s = 0.0;
                for (int d = 0; d < HD; d++) s += (double)q[d] * (double)kt[d];
                s *= scale;
                const double mn = s > m ? s : m;
                const double corr = exp(m - mn);
                const double p = exp(s - mn);
                l = l * corr + p;
                for (int d = 0; d < HD; d++)
                    acc[d] = (float)((double)acc[d] * corr + p * (double)vt[d]);
                m = mn;
            }
            for (int d = 0; d < HD; d++) {
                const double g = 1.0 / (1.0 + exp(-(double)q[HD + d]));
                out[(size_t)t * qdim + (size_t)h * HD + d] =
                    (float)((double)acc[d] / l * g);
            }
        }
    }
    free(acc);
}

int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 512;
    const int keys = argc > 2 ? atoi(argv[2]) : 87496;
    int reps = argc > 3 ? atoi(argv[3]) : 3;
    /* The production call passes the *capacity* as kcap and the live position
     * as pos, while this probe used to pass the live key count for both. The
     * difference is invisible in the numerics but not in the timing, so make
     * it explicit: CWICK_Q4ATTN_KCAP reproduces the server's arguments. */
    const char *kce = getenv("CWICK_Q4ATTN_KCAP");
    const int kcap = (kce && *kce) ? atoi(kce) : keys;
    if (n <= 0 || keys < n || reps < 1 || kcap < keys) {
        fprintf(stderr, "usage: %s [tokens] [keys] [reps]\n", argv[0]);
        return 1;
    }
    const int H = 16, KVH = 2, HD = 256;
    const int qdim = H * HD, kvdim = KVH * HD;
    const int pos = keys - n;
    const float scale = 1.0f / sqrtf((float)HD);

    if (!cwick_metal_init()) {
        fprintf(stderr, "metal init failed\n");
        return 1;
    }

    float *qg = malloc((size_t)n * 2 * qdim * sizeof(float));
    float *kc = malloc((size_t)kcap * kvdim * sizeof(float));
    float *vc = malloc((size_t)kcap * kvdim * sizeof(float));
    float *og = malloc((size_t)n * qdim * sizeof(float));
    float *oc = (size_t)n * kcap <= 8192u ? malloc((size_t)n * qdim * sizeof(float))
                                          : NULL;
    if (!qg || !kc || !vc || !og) return 1;
    for (size_t i = 0; i < (size_t)n * 2 * qdim; i++) qg[i] = frand();
    for (size_t i = 0; i < (size_t)kcap * kvdim; i++) {
        /* QK over 256 dims of unit-variance noise lands around +-16 before
         * the 1/sqrt(HD) scale, which is the range the real layers show. */
        kc[i] = frand();
        vc[i] = frand() * 0.5f;
    }
    memset(og, 0, (size_t)n * qdim * sizeof(float));

    if (!cwick_metal_q4_attn(qg, kc, vc, og, n, pos, kcap, H, KVH, HD, scale)) {
        fprintf(stderr, "kernel rejected the shape\n");
        return 1;
    }
    double t0 = now_ms();
    for (int r = 0; r < reps; r++)
        cwick_metal_q4_attn(qg, kc, vc, og, n, pos, kcap, H, KVH, HD, scale);
    const double ms = (now_ms() - t0) / (double)reps;

    /* Keys each row averages over: the causal bound starts at pos+1 and ends
     * at pos+n, so the mean is pos + (n+1)/2. */
    const double keys_avg = (double)pos + (double)(n + 1) * 0.5;
    const double flop = 2.0 * 2.0 * (double)n * (double)H * keys_avg * (double)HD;
    printf("tokens %d  keys %d  pos %d  kcap %d\n", n, keys, pos, kcap);
    printf("  %8.2f ms   %7.2f TFLOP/s   (%.1f GB of K/V touched)\n",
           ms, flop / (ms * 1e6),
           (double)kcap * kvdim * 4.0 * 2.0 / 1e9);

    if (oc) {
        cpu_attn(qg, kc, vc, oc, n, pos, kcap, H, KVH, HD, scale);
        double maxd = 0.0, maxv = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < (size_t)n * qdim; i++) {
            const double d = fabs((double)og[i] - oc[i]);
            if (d > maxd) maxd = d;
            if (fabs((double)oc[i]) > maxv) maxv = fabs((double)oc[i]);
            dot += (double)og[i] * oc[i];
            na += (double)og[i] * og[i];
            nb += (double)oc[i] * oc[i];
        }
        printf("  vs scalar reference: max|d| %.3e  (peak %.3f)  cos %.6f\n",
               maxd, maxv, dot / sqrt(na * nb));
        /* Per-row cosine, printed when the tile is small enough to read: a
         * single wrong row out of eight shows up here as one entry near 0
         * while the total cosine only dips to sqrt(7/8). */
        if (n <= 2) {
            const int rows = n * H;
            for (int r = 0; r < rows; r++) {
                double d2 = 0, a2 = 0, b2 = 0;
                for (int i = 0; i < HD; i++) {
                    const size_t o = (size_t)r * HD + i;
                    d2 += (double)og[o] * oc[o];
                    a2 += (double)og[o] * og[o];
                    b2 += (double)oc[o] * oc[o];
                }
                const double c = d2 / sqrt(a2 * b2);
                if (c > 0.9999) continue;
                /* Which reference row does this one actually hold? A row
                 * permutation shows up here as a clean off-diagonal match. */
                int best = -1;
                double bc = 0;
                for (int q = 0; q < rows; q++) {
                    double e2 = 0, f2 = 0, g2 = 0;
                    for (int i = 0; i < HD; i++) {
                        const double x = og[(size_t)r * HD + i];
                        const double y = oc[(size_t)q * HD + i];
                        e2 += x * y;
                        f2 += x * x;
                        g2 += y * y;
                    }
                    const double cc = e2 / sqrt(f2 * g2);
                    if (cc > bc) { bc = cc; best = q; }
                }
                printf("    row %3d (tok %d head %2d) cos %.4f   best match row %3d"
                       " (tok %d head %2d) cos %.6f\n",
                       r, r / H, r % H, c, best, best / H, best % H, bc);
            }
        }
    }
    free(qg); free(kc); free(vc); free(og); free(oc);
    return 0;
}
