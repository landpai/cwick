/* h3vattnbench — time the production video-DiT attention kernel at the real
 * sequence shape. Pure C driver; the kernel itself is the MSL used by h3v.c.
 *
 * Usage: H3VATTN_SEQ=32126 H3VATTN_HEADS=56 H3VATTN_LD=7168 \
 *        H3VATTN_REPS=3 ./tools/h3vattnbench
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cwick.h"
#include "h3v_gpu.h"
#include "util.h"

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec / 1e6;
}

static int env_int(const char *name, int dflt) {
    const char *s = getenv(name);
    return (s && *s) ? atoi(s) : dflt;
}

int main(void) {
    if (!cwick_metal_backend_active()) { printf("no metal backend\n"); return 2; }
    if (!h3v_gpu_ready()) { printf("gpu init failed\n"); return 1; }
    int seq = env_int("H3VATTN_SEQ", 32126);
    int heads = env_int("H3VATTN_HEADS", 56);
    int hd = env_int("H3VATTN_HD", 128);
    int ld = env_int("H3VATTN_LD", 7168);
    int reps = env_int("H3VATTN_REPS", 3);
    if (seq <= 0 || heads <= 0 || hd <= 0 || ld < heads * hd || reps <= 0) {
        printf("bad arguments\n"); return 2;
    }
    size_t n = (size_t)seq * ld;
    float *q = (float *)cwick_xmalloc(n * sizeof(float));
    float *k = (float *)cwick_xmalloc(n * sizeof(float));
    float *v = (float *)cwick_xmalloc(n * sizeof(float));
    float *o = (float *)cwick_xmalloc(n * sizeof(float));
    if (!q || !k || !v || !o) { printf("allocation failed\n"); return 1; }
    for (size_t i = 0; i < n; i++) {
        q[i] = sinf((float)(i % 4096) * 0.011f) * 0.1f;
        k[i] = cosf((float)(i % 4096) * 0.013f) * 0.1f;
        v[i] = sinf((float)(i % 4096) * 0.007f) * 0.5f;
    }
    memset(o, 0, n * sizeof(float));
    if (!h3v_gpu_attention(q, k, v, o, seq, ld, heads, hd)) {
        printf("attention dispatch failed\n"); return 1;
    }
    double t0 = now_ms();
    for (int r = 0; r < reps; r++)
        h3v_gpu_attention(q, k, v, o, seq, ld, heads, hd);
    double ms = (now_ms() - t0) / reps;
    /* QK^T and PV, both counted as multiply-add pairs. */
    double flop = 4.0 * (double)seq * seq * heads * hd;
    printf("attn seq=%d heads=%d hd=%d ld=%d reps=%d %.1fms %.1fGFLOP/s\n",
           seq, heads, hd, ld, reps, ms, flop / (ms * 1e6));
    free(q); free(k); free(v); free(o);
    return 0;
}
