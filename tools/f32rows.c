/* Row structure of a float blob.
 *
 * A grouped MoE dump is a stack of per-expert row blocks, and a leaf that only
 * computed some of them shows up as leading, trailing or interleaved all-zero
 * rows rather than as a diffuse difference. Printing where the exact zeros sit
 * is what separates "the buffer was never written" from "the values are wrong".
 *
 *   ./tools/f32rows file.bin rowlen [head]
 *
 * Prints the zero-row runs, then per-row zero counts for the first `head`
 * rows (default 24).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s file.bin rowlen [head]\n", argv[0]);
        return 1;
    }
    const int rowlen = atoi(argv[2]);
    const int head = argc > 3 ? atoi(argv[3]) : 24;
    if (rowlen <= 0) return 1;
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) { perror(argv[1]); return 1; }
    fseek(fp, 0, SEEK_END);
    const long bytes = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    const long n = bytes / 4;
    float *v = malloc((size_t)n * sizeof(float));
    if (!v || fread(v, sizeof(float), (size_t)n, fp) != (size_t)n) return 1;
    fclose(fp);
    const long rows = n / rowlen;

    long zero_rows = 0;
    long run = -1;
    for (long r = 0; r <= rows; r++) {
        int allz = 0;
        if (r < rows) {
            allz = 1;
            for (int c = 0; c < rowlen; c++)
                if (v[r * rowlen + c] != 0.0f) { allz = 0; break; }
        }
        if (allz && run < 0) run = r;
        if (!allz && run >= 0) {
            printf("  zero rows %ld..%ld (%ld)\n", run, r - 1, r - run);
            zero_rows += r - run;
            run = -1;
        }
    }
    printf("%ld rows of %d, %ld all-zero (%.1f%%)\n", rows, rowlen, zero_rows,
           100.0 * (double)zero_rows / (double)(rows ? rows : 1));
    for (long r = 0; r < rows && r < head; r++) {
        long z = 0;
        double mx = 0.0;
        for (int c = 0; c < rowlen; c++) {
            const float f = v[r * rowlen + c];
            if (f == 0.0f) z++;
            else if (fabs((double)f) > mx) mx = fabs((double)f);
        }
        printf("  r%-5ld zeros %-6ld max %.4e\n", r, z, mx);
    }
    free(v);
    return 0;
}
