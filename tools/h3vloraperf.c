/* h3vloraperf — time the activation-side LoRA delta at the row count used by
 * a real 1024x1024 / 102-frame video DiT. Pure C; no model weights beyond the
 * adapter are needed.
 *
 * usage: tools/h3vloraperf ADAPTER_ROOT [ROWS] [REPS]
 *
 * Prints wall ms per call for fc1 and the fused qkv projection. Compare with
 * CWICK_H3V_GPU=0 to see whether the Metal path is really engaged. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "cwick.h"
#include "h3v_lora.h"
#include "h3v_gpu.h"
#include "util.h"

static double now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1e3 + (double)tv.tv_usec / 1e3;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s ADAPTER_ROOT [ROWS] [REPS]\n", argv[0]);
        return 2;
    }
    int rows = argc >= 3 ? atoi(argv[2]) : 30720;
    int reps = argc >= 4 ? atoi(argv[3]) : 2;
    if (rows < 1) rows = 30720;
    if (reps < 1) reps = 1;
    cwick_metal_force(1);
    cwick_error e;
    cwick_error_clear(&e);
    h3v_lora *l = h3v_lora_open_steps(argv[1], 4, &e);
    if (!l || !h3v_lora_ready(l)) {
        fprintf(stderr, "adapter not ready: %s\n", cwick_error_message(&e));
        h3v_lora_close(l);
        return 1;
    }
    const int in = 5376, fcout = 28672;
    size_t nb = (size_t)rows * in * sizeof(float);
    size_t ob = (size_t)rows * fcout * sizeof(float);
    float *x = (float *)cwick_xmalloc(nb);
    float *out = (float *)cwick_xmalloc(ob);
    for (size_t i = 0; i < nb / sizeof(float); i++) x[i] = 0.01f;
    memset(out, 0, ob);
    char name[128];
    snprintf(name, sizeof(name), "blocks.3.mlp.fc1.weight");
    double t0 = now_ms();
    for (int r = 0; r < reps; r++)
        h3v_lora_apply(l, out, x, in, name, rows);
    double fc1 = (now_ms() - t0) / reps;

    size_t qb = (size_t)rows * 7168 * sizeof(float);
    float *q = (float *)cwick_xmalloc(qb), *k = (float *)cwick_xmalloc(qb);
    float *v = (float *)cwick_xmalloc(qb);
    memset(q, 0, qb); memset(k, 0, qb); memset(v, 0, qb);
    snprintf(name, sizeof(name), "blocks.3.attn.qkv_proj.weight");
    t0 = now_ms();
    for (int r = 0; r < reps; r++)
        h3v_lora_apply_qkv(l, q, k, v, x, name, rows, 56, 128);
    double qkv = (now_ms() - t0) / reps;

    printf("rows=%d reps=%d gpu=%d fc1=%.1fms qkv=%.1fms per=%.1fms\n",
           rows, reps, h3v_gpu_on(), fc1, qkv, (fc1 + qkv) / 2.0);
    free(x); free(out); free(q); free(k); free(v);
    h3v_lora_close(l);
    return 0;
}
