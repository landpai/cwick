/* mgattnprobe: compare the Muse-Glimmer GPU prefill attention kernel against
 * a scalar reference on the exact cache layout [kvh][cap][hd] (f32), with
 * causal and sliding-window masking.
 *
 *   ./tools/mgattnprobe
 */
#include "cwick.h"
int cwick_metal_init(void);
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static uint32_t rng = 12345u;
static float rndf(void) {
    rng = rng * 1664525u + 1013904223u;
    return ((float)((int)(rng >> 8) - (1 << 23))) / (float)(1 << 23);
}

static void reference(const float *q, const float *kc, const float *vc,
                      float *out, int n, int pos, int cap, int H, int KVH,
                      int HD, int window) {
    const int group = H / KVH;
    const int qdim = H * HD;
    const float scale = 1.0f / sqrtf((float)HD);
    for (int t = 0; t < n; t++) {
        const int p = pos + t;
        for (int h = 0; h < H; h++) {
            const int kvh = h / group;
            const float *K = kc + (size_t)kvh * cap * HD;
            const float *V = vc + (size_t)kvh * cap * HD;
            const float *qrow = q + (size_t)t * qdim + h * HD;
            float *orow = out + (size_t)t * qdim + h * HD;
            int klo = 0;
            if (window > 0) { klo = p - (window - 1); if (klo < 0) klo = 0; }
            int nk = p + 1 - klo;
            float *s = (float *)malloc(sizeof(float) * (size_t)nk);
            float mx = -1e30f;
            for (int j = 0; j < nk; j++) {
                const int kp = klo + j;
                float acc = 0.f;
                const float *kr = K + (size_t)kp * HD;
                for (int d = 0; d < HD; d++) acc += qrow[d] * kr[d];
                s[j] = acc * scale;
                if (s[j] > mx) mx = s[j];
            }
            double sum = 0.0;
            for (int j = 0; j < nk; j++) { s[j] = expf(s[j] - mx); sum += s[j]; }
            float inv = (float)(1.0 / sum);
            for (int d = 0; d < HD; d++) orow[d] = 0.f;
            for (int j = 0; j < nk; j++) {
                float pr = s[j] * inv;
                const float *vr = V + (size_t)(klo + j) * HD;
                for (int d = 0; d < HD; d++) orow[d] += pr * vr[d];
            }
            free(s);
        }
    }
}

static int run_case(int n, int pos, int cap, int H, int KVH, int HD,
                    int window, int verbose) {
    const size_t qbytes = (size_t)n * H * HD * sizeof(float);
    const size_t kvbytes = (size_t)KVH * cap * HD * sizeof(float);
    size_t qmap = (qbytes + 4095u) & ~(size_t)4095u;
    size_t kvmap = (kvbytes + 4095u) & ~(size_t)4095u;
    float *q = mmap(NULL, qmap, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    float *kc = mmap(NULL, kvmap, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    float *vc = mmap(NULL, kvmap, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    float *og = mmap(NULL, qmap, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    float *or = mmap(NULL, qmap, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (q == MAP_FAILED || kc == MAP_FAILED || vc == MAP_FAILED ||
        og == MAP_FAILED || or == MAP_FAILED) return 1;
    for (size_t i = 0; i < (size_t)n * H * HD; i++) q[i] = rndf() * 0.5f;
    /* Only populate the rows a real KV cache would have at this position. */
    for (int kvh = 0; kvh < KVH; kvh++) {
        for (int p = 0; p < pos + n; p++) {
            for (int d = 0; d < HD; d++) {
                kc[(size_t)kvh * cap * HD + (size_t)p * HD + d] = rndf() * 0.5f;
                vc[(size_t)kvh * cap * HD + (size_t)p * HD + d] = rndf() * 0.5f;
            }
        }
    }
    reference(q, kc, vc, or, n, pos, cap, H, KVH, HD, window);
    int ok = cwick_metal_mg_attn(q, kc, vc, og, n, pos, cap, H, KVH, HD,
                                 window, 1.0f / sqrtf((float)HD));
    if (!ok) {
        printf("n=%d pos=%d H=%d KVH=%d win=%d: GPU bridge returned 0\n",
               n, pos, H, KVH, window);
        return 1;
    }
    double dmax = 0.0, dsum = 0.0, rmax = 0.0;
    for (size_t i = 0; i < (size_t)n * H * HD; i++) {
        double d = fabs((double)og[i] - (double)or[i]);
        if (d > dmax) dmax = d;
        dsum += d;
        double den = fabs((double)or[i]) + 1e-6;
        if (d / den > rmax) rmax = d / den;
    }
    printf("n=%3d pos=%3d cap=%3d H=%2d KVH=%d win=%4d: max|d|=%.3e mean|d|=%.3e maxrel=%.3e\n",
           n, pos, cap, H, KVH, window, dmax, dsum / ((double)n * H * HD), rmax);
    if (verbose) {
        for (int i = 0; i < 4; i++)
            printf("   [%d] gpu=%.6f ref=%.6f\n", i, og[i], or[i]);
    }
    /* The bridge caches a Metal no-copy buffer per mapping address, so a
     * case's pages must stay mapped until the whole run ends: munmap + mmap
     * can hand the next case the same virtual address and the cache would
     * then reuse a buffer bound to the old pages. */
    static struct { void *p; size_t n; } kept[64];
    static int nk = 0;
    kept[nk].p = q; kept[nk++].n = qmap;
    kept[nk].p = kc; kept[nk++].n = kvmap;
    kept[nk].p = vc; kept[nk++].n = kvmap;
    kept[nk].p = og; kept[nk++].n = qmap;
    kept[nk].p = or; kept[nk++].n = qmap;
    (void)kept;
    return 0;
}

int main(void) {
    if (!cwick_metal_init()) {
        fprintf(stderr, "metal init failed\n");
        return 1;
    }
    int bad = 0;
    bad |= run_case(32, 0, 64, 4, 2, 128, 0, 0);
    bad |= run_case(32, 0, 64, 4, 2, 128, 16, 0);
    bad |= run_case(24, 20, 128, 4, 2, 128, 16, 0);
    bad |= run_case(16, 0, 64, 32, 2, 128, 2048, 0);
    bad |= run_case(8, 5, 64, 32, 2, 128, 0, 0);
    return bad;
}
