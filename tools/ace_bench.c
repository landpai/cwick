#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "ace_dit.h"
#include "cwick.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *dit = argc > 1 ? argv[1] : "models/ACE-Music/ACE-Music-V1-Flash/dit";
    int F = argc > 2 ? atoi(argv[2]) : 768;
    int Np = argc > 3 ? atoi(argv[3]) : 24;
    int Nl = argc > 4 ? atoi(argv[4]) : 8;
    int reps = argc > 5 ? atoi(argv[5]) : 1;
    cwick_error err = {0};
    if (getenv("ACE_METAL")) cwick_metal_force(1);
    ace_dit *d = ace_dit_open(dit, &err);
    if (!d) { printf("open FAILED: %s\n", err.message); return 1; }
    float *val = malloc((size_t)F * 128 * 4), *src = malloc((size_t)F * 128 * 4);
    float *pr = malloc((size_t)Np * 1024 * 4), *ly = malloc((size_t)Nl * 1024 * 4);
    float *out = malloc((size_t)F * 128 * 4);
    int32_t *mask = malloc((size_t)F * 4), *codes = malloc((size_t)F * 4);
    for (int i = 0; i < F * 128; i++) { val[i] = 0.01f * (float)((i % 7) - 3); src[i] = 0.01f * (float)((i % 5) - 2); }
    for (int i = 0; i < Np * 1024; i++) pr[i] = 0.01f * (float)((i % 11) - 5);
    for (int i = 0; i < Nl * 1024; i++) ly[i] = 0.01f * (float)((i % 13) - 6);
    for (int i = 0; i < F; i++) { mask[i] = 1; codes[i] = (i * 37) % 32768; }
    for (int r = 0; r < reps; r++) {
        double t0 = now_s();
        if (ace_dit_velocity(d, val, src, mask, codes, F, 0.3f, pr, Np, ly, Nl, out) != 0) {
            printf("vel FAILED\n"); return 1;
        }
        double t1 = now_s();
        printf("rep %d: F=%d N=%d velocity %.3f s\n", r, F, Np + Nl + 2 + F, t1 - t0);
    }
    printf("vel[0][0..3]=%.6f %.6f %.6f %.6f\n", out[0], out[1], out[2], out[3]);
    { const char *op = getenv("ACE_OUT");
      if (op) { FILE *fp = fopen(op, "wb"); if (fp) { fwrite(out, 4, (size_t)F * 128, fp); fclose(fp); } } }
    free(val); free(src); free(pr); free(ly); free(out); free(mask); free(codes);
    ace_dit_close(d);
    return 0;
}
