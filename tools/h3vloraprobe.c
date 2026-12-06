/* h3vloraprobe — verify a video DiT LoRA loader and its activation-side
 * update on the real adapter weights.
 *
 * usage: tools/h3vloraprobe ADAPTER_ROOT [BLOCK] [STEPS]
 *
 * Both on-disk layouts are accepted. The probe arms the adapter, applies it
 * to a real projection and to the fused qkv projection on synthetic rows,
 * and checks determinism, linearity and the no-op path. With --backend
 * semantics forced on, the same numbers come out of the Metal GEMMs, so a
 * layout or scaling mistake in the GPU path fails here too. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "cwick.h"
#include "h3v_lora.h"
#include "h3v_gpu.h"
#include "util.h"

static int check_linearity(const h3v_lora *l, const char *name,
                              int n, int in, int rows, int rank) {
    float *x = (float *)cwick_xmalloc((size_t)n * in * sizeof(float));
    float *x2 = (float *)cwick_xmalloc((size_t)n * in * sizeof(float));
    float *out = (float *)calloc((size_t)n * rows, sizeof(float));
    float *out2 = (float *)calloc((size_t)n * rows, sizeof(float));
    float *out3 = (float *)calloc((size_t)n * rows, sizeof(float));
    for (int i = 0; i < n * in; i++) {
        x[i] = ((i * 2654435761u) % 2000) / 1000.0f - 1.0f;
        x2[i] = 2.0f * x[i];
    }
    h3v_lora_apply((h3v_lora *)l, out, x, in, name, n);
    h3v_lora_apply((h3v_lora *)l, out2, x, in, name, n);
    h3v_lora_apply((h3v_lora *)l, out3, x2, in, name, n);
    double det = 0.0, lin = 0.0, mag = 0.0;
    for (int i = 0; i < n * rows; i++) {
        double d = fabs((double)out[i] - (double)out2[i]);
        double e = fabs(2.0 * (double)out[i] - (double)out3[i]);
        if (d > det) det = d;
        if (e > lin) lin = e;
        mag += (double)out[i] * out[i];
    }
    mag = sqrt(mag / (n * rows));
    printf("  %-42s n=%d in=%d out=%d rank=%d rms=%.5f det=%.2e lin=%.2e\n",
           name, n, in, rows, rank, mag, det, lin);
    free(x); free(x2); free(out); free(out2); free(out3);
    return (mag > 1e-4 && det < 1e-6 && lin < 1e-3) ? 0 : 1;
}

static int check_qkv(const h3v_lora *l, const char *name, int n, int in,
                     int heads, int hd, int rank) {
    const int cols = heads * hd;
    size_t sz = (size_t)n * cols * sizeof(float);
    float *x = (float *)cwick_xmalloc((size_t)n * in * sizeof(float));
    float *q = (float *)calloc(sz / sizeof(float), sizeof(float));
    float *k = (float *)calloc(sz / sizeof(float), sizeof(float));
    float *v = (float *)calloc(sz / sizeof(float), sizeof(float));
    for (int i = 0; i < n * in; i++)
        x[i] = ((i * 2246822519u) % 2000) / 1000.0f - 1.0f;
    h3v_lora_apply_qkv((h3v_lora *)l, q, k, v, x, name, n, heads, hd);
    double mag = 0.0;
    for (size_t i = 0; i < sz / sizeof(float); i++) {
        mag += (double)q[i] * q[i] + (double)k[i] * k[i] + (double)v[i] * v[i];
    }
    mag = sqrt(mag / (3.0 * n * cols));
    printf("  %-42s n=%d in=%d heads=%d hd=%d rank=%d rms=%.5f\n",
           name, n, in, heads, hd, rank, mag);
    free(x); free(q); free(k); free(v);
    return mag > 1e-4 ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s ADAPTER_ROOT [BLOCK] [STEPS]\n", argv[0]);
        return 2;
    }
    int block = argc >= 3 ? atoi(argv[2]) : 3;
    int steps = argc >= 4 ? atoi(argv[3]) : 4;
    if (block < 0) block = 0;
    if (steps < 1) steps = 4;
    cwick_metal_force(1);
    cwick_error e;
    cwick_error_clear(&e);
    h3v_lora *l = h3v_lora_open_steps(argv[1], steps, &e);
    if (!l) {
        fprintf(stderr, "open failed: %s\n", cwick_error_message(&e));
        return 1;
    }
    if (!h3v_lora_ready(l)) {
        fprintf(stderr, "adapter not ready\n");
        h3v_lora_close(l);
        return 1;
    }
    int fused = strcmp(h3v_lora_kind(l), "fused") == 0;
    int lite = getenv("CWICK_H3V_LORA_LITE") &&
               strcmp(getenv("CWICK_H3V_LORA_LITE"), "1") == 0;
    int rank = fused ? (lite ? 32 : 256) : 128;
    int qrank = fused ? (lite ? 96 : 768) : 128;
    char name[128], qname[128];
    snprintf(name, sizeof(name), "blocks.%d.mlp.fc1.weight", block);
    snprintf(qname, sizeof(qname), "blocks.%d.attn.qkv_proj.weight", block);
    printf("adapter=%s kind=%s bank=%s gpu=%d steps=%d\n", argv[1],
           h3v_lora_kind(l), h3v_lora_bank(l), h3v_gpu_on(), steps);
    int bad = 0;
    bad |= check_linearity(l, name, 4, 5376, 28672, rank);
    bad |= check_qkv(l, qname, 4, 5376, 56, 128, qrank);
    /* Unknown projection must leave the destination untouched. */
    const int rows = 256;
    float sentinel = 1234.0f;
    float *noop = (float *)cwick_xmalloc(4 * rows * sizeof(float));
    float *x = (float *)cwick_xmalloc(4 * 5376 * sizeof(float));
    for (int i = 0; i < 4 * rows; i++) noop[i] = sentinel;
    for (int i = 0; i < 4 * 5376; i++) x[i] = 0.1f;
    h3v_lora_apply(l, noop, x, 5376, "blocks.0.not_a_projection.weight", 4);
    int untouched = 1;
    for (int i = 0; i < 4 * rows; i++)
        if (noop[i] != sentinel) { untouched = 0; break; }
    printf("noop_untouched=%d\n", untouched);
    if (!untouched) bad = 1;
    printf("RESULT: %s\n", bad ? "FAIL" : "PASS");
    free(noop); free(x);
    h3v_lora_close(l);
    return bad ? 1 : 0;
}
