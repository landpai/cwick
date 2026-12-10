/* rdiff — compare two streams of float blocks produced by the CPU and the GPU
 * forward path, block by block.
 *
 * A layer's residual is HD floats (dim * hyper-connection count). Both paths
 * append one block per layer, so the k-th block of each file is the same
 * quantity and the first block that diverges is the layer that broke.
 *
 * Usage: rdiff <a.bin> <b.bin> [block_floats] [skip_a] [skip_b]
 *
 * Pure C on purpose: it reads numbers and prints numbers.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

static float *slurp(const char *path, size_t *n) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { perror(path); exit(1); }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fprintf(stderr, "%s: empty\n", path); exit(1); }
    float *b = malloc((size_t)sz);
    if (!b) { fprintf(stderr, "oom\n"); exit(1); }
    if (fread(b, 1, (size_t)sz, fp) != (size_t)sz) { perror("fread"); exit(1); }
    fclose(fp);
    *n = (size_t)sz / sizeof(float);
    return b;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: rdiff <a.bin> <b.bin> [block] [skip_a] "
                        "[skip_b]\n");
        return 2;
    }
    size_t na = 0, nb = 0;
    float *a = slurp(argv[1], &na);
    float *b = slurp(argv[2], &nb);
    size_t blk = argc > 3 ? (size_t)atol(argv[3]) : 8192u;
    size_t sa = argc > 4 ? (size_t)atol(argv[4]) : 0;
    size_t sb = argc > 5 ? (size_t)atol(argv[5]) : 0;
    if (!blk) { fprintf(stderr, "block must be > 0\n"); return 2; }
    /* A skip past the end used to underflow into a huge block count and read
     * whatever followed the buffer, which looks like "no output at all" once
     * the loop walks off the end. Reject it loudly instead. */
    if (sa >= na || sb >= nb) {
        fprintf(stderr, "rdiff: skip %zu/%zu out of range (%s %zu floats, "
                        "%s %zu floats)\n", sa, sb, argv[1], na, argv[2], nb);
        return 2;
    }
    size_t ba = (na - sa) / blk, bb = (nb - sb) / blk;
    size_t n = ba < bb ? ba : bb;
    if (!n) {
        fprintf(stderr, "rdiff: no complete block of %zu floats to compare "
                        "(%zu vs %zu available)\n", blk, na - sa, nb - sb);
        return 2;
    }
    printf("%s: %zu blocks (%zu floats), %s: %zu blocks (%zu floats), "
           "comparing %zu of %zu floats each\n",
           argv[1], ba, na, argv[2], bb, nb, n, blk);
    int head = getenv("RDIFF_HEAD") ? atoi(getenv("RDIFF_HEAD")) : 0;
    double worst = 0.0;
    size_t worst_at = 0;
    for (size_t k = 0; k < n; k++) {
        const float *x = a + sa + k * blk, *y = b + sb + k * blk;
        double md = 0.0, mag = 0.0, rms = 0.0;
        size_t nbad = 0;
        for (size_t i = 0; i < blk; i++) {
            double d = fabs((double)x[i] - (double)y[i]);
            if (d > md) md = d;
            if (d > 1e-2) nbad++;
            if (fabs((double)x[i]) > mag) mag = fabs((double)x[i]);
            rms += (double)x[i] * (double)x[i];
        }
        rms = sqrt(rms / (double)blk);
        if (head && k == 0) {
            printf("first %d pairs:\n", head);
            for (int i = 0; i < head && (size_t)i < blk; i++)
                printf("  [%3d] a %12.6f  b %12.6f  a/b %8.4f\n", i,
                       (double)x[i], (double)y[i],
                       y[i] != 0.0f ? (double)x[i] / (double)y[i] : 0.0);
        }
        printf("block %3zu  max|a-b| %10.5f  max|a| %10.4f  rms(a) %9.4f  "
               "bad %zu%s\n", k, md, mag, rms, nbad,
               md > 0.02 * (mag > 1.0 ? mag : 1.0) ? "   <-- diverged" : "");
        if (md > worst) { worst = md; worst_at = k; }
    }
    printf("worst block %zu: %.5f\n", worst_at, worst);
    return 0;
}
