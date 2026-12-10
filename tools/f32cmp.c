/* Compare two raw f32 dumps of the same tensor: max|d|, cosine and the RMS
 * ratio. Written for the MoE leaf A/B (CWICK_Q4_DUMP_MOE), where the question
 * is not "do the bits match" -- a matrix-unit leaf rounds weights and
 * activations to half by construction -- but "is the difference the rounding
 * it claims to be, or something structural".
 *
 *   ./tools/f32cmp a.bin b.bin
 *
 * Prints the first index where the two disagree by more than 1e-3 relative and
 * how many elements are past that, because a wrong row or column mapping shows
 * up as a handful of large elements, not as a uniform small error.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <a.bin> <b.bin>\n", argv[0]);
        return 1;
    }
    FILE *fa = fopen(argv[1], "rb"), *fb = fopen(argv[2], "rb");
    if (!fa || !fb) { fprintf(stderr, "open failed\n"); return 1; }
    fseek(fa, 0, SEEK_END); long na = ftell(fa) / 4; fseek(fa, 0, SEEK_SET);
    fseek(fb, 0, SEEK_END); long nb = ftell(fb) / 4; fseek(fb, 0, SEEK_SET);
    if (na != nb) { fprintf(stderr, "size mismatch %ld vs %ld\n", na, nb); return 1; }
    float *a = malloc((size_t)na * sizeof(float));
    float *b = malloc((size_t)nb * sizeof(float));
    if (fread(a, sizeof(float), (size_t)na, fa) != (size_t)na ||
        fread(b, sizeof(float), (size_t)nb, fb) != (size_t)nb) return 1;
    fclose(fa); fclose(fb);

    double dot = 0, sa = 0, sb = 0, sd = 0, mx = 0, peak = 0;
    long big = 0, first = -1;
    for (long i = 0; i < na; i++) {
        const double x = a[i], y = b[i], d = fabs(x - y);
        dot += x * y; sa += x * x; sb += y * y; sd += d * d;
        if (d > mx) mx = d;
        if (fabs(x) > peak) peak = fabs(x);
        if (d > 1e-3 * (fabs(x) > 1e-9 ? fabs(x) : 1e-9)) {
            if (first < 0) first = i;
            big++;
        }
    }
    printf("n %ld  cos %.9f  max|d| %.3e  rms(d) %.3e  rms(a) %.3e\n",
           na, dot / sqrt(sa * sb), mx, sqrt(sd / (double)na),
           sqrt(sa / (double)na));
    printf("peak %.4f  max|d|/peak %.2e  elements past 1e-3 relative: %ld\n",
           peak, mx / peak, big);
    if (first >= 0) {
        printf("first at %ld: a %.6e b %.6e\n", first, a[first], b[first]);
        long shown = 0;
        for (long i = first; i < na && shown < 6; i++) {
            const double d = fabs(a[i] - b[i]);
            if (d <= 1e-3 * (fabs(a[i]) > 1e-9 ? fabs(a[i]) : 1e-9)) continue;
            printf("  [%ld] a %.6e b %.6e d %.3e\n", i, a[i], b[i], d);
            shown++;
        }
    }
    free(a); free(b);
    return 0;
}
