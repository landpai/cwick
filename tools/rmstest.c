/* rmstest -- compute grouped RMS norm on the host the way the CPU path does,
 * so a CPU/GPU disagreement can be attributed instead of guessed at.
 *
 * Usage: rmstest <R.bin> <W.bin> <out.bin> <rows> <n> <eps> [off_r] [off_w]
 *
 * Writes one row per group: out[g*n+i] = x[g*n+i] * rstd * (1 + w[g*n+i]).
 * Pure C; it only reads floats and writes floats.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

static float *slurp(const char *path, size_t off, size_t n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    if (fseek(fp, (long)(off * sizeof(float)), SEEK_SET) != 0) { perror("seek"); exit(1); }
    float *b = malloc(n * sizeof(float));
    if (!b) { fprintf(stderr, "oom\n"); exit(1); }
    if (fread(b, sizeof(float), n, fp) != n) { perror("fread"); exit(1); }
    fclose(fp);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 7) {
        fprintf(stderr, "usage: rmstest <R.bin> <W.bin> <out.bin> <rows> <n> "
                        "<eps> [off_r] [off_w]\n");
        return 2;
    }
    size_t rows = (size_t)atol(argv[4]), n = (size_t)atol(argv[5]);
    float eps = (float)atof(argv[6]);
    size_t offr = argc > 7 ? (size_t)atol(argv[7]) : 0;
    size_t offw = argc > 8 ? (size_t)atol(argv[8]) : 0;
    float *x = slurp(argv[1], offr, rows * n);
    float *w = slurp(argv[2], offw, rows * n);
    FILE *fp = fopen(argv[3], "wb");
    if (!fp) { perror(argv[3]); return 1; }
    for (size_t g = 0; g < rows; g++) {
        const float *xg = x + g * n, *wg = w + g * n;
        float ss = 0.0f;
        for (size_t i = 0; i < n; i++) ss += xg[i] * xg[i];
        float r = 1.0f / sqrtf(ss / (float)n + eps);
        for (size_t i = 0; i < n; i++) {
            float v = xg[i] * r * (1.0f + wg[i]);
            fwrite(&v, sizeof(float), 1, fp);
        }
    }
    fclose(fp);
    free(x); free(w);
    return 0;
}
