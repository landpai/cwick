/* ncvisionprobe.c -- run the NemoChonk image tower on one image and report
 * the merged token grid and embedding statistics.
 *
 *   ncvisionprobe <model-root> <image.png>
 */
#include "cwick.h"
#include "models.h"
#include "nc_model.h"
#include "nc_vision.h"
#include "util.h"
#include "log.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ncvisionprobe <model-root> <image.png>\n");
        return 2;
    }
    const char *root = argv[1], *image = argv[2];
    cwick_error err; cwick_error_clear(&err);

    char cfg[1152];
    cwick_model_config_path(root, cfg, sizeof(cfg));
    cwick_model_spec spec;
    if (cwick_model_spec_load(cfg, &spec, &err) != CWICK_OK) {
        fprintf(stderr, "spec: %s\n", cwick_error_message(&err)); return 1;
    }
    nc_model m;
    if (nc_model_open(&m, root, &spec, &err) != 0) {
        fprintf(stderr, "load: %s\n", cwick_error_message(&err)); return 1;
    }
    nc_vision v;
    if (nc_vision_open(&v, &m, &err) != 0) {
        fprintf(stderr, "vision: %s\n", cwick_error_message(&err));
        nc_model_close(&m);
        return 1;
    }
    char *bytes = NULL; size_t blen = 0;
    if (cwick_read_file(image, &bytes, &blen) != 0 || !bytes) {
        fprintf(stderr, "cannot read %s\n", image);
        nc_vision_close(&v); nc_model_close(&m);
        return 1;
    }
    float *embeds = NULL;
    int64_t n = 0, rows = 0, cols = 0;
    double t0 = (double)cwick_prof_ns() / 1e6;
    int rc = nc_vision_embed(&v, (const uint8_t *)bytes, blen,
                             &embeds, &n, &rows, &cols, &err);
    printf("vision: rc=%d tokens=%lld grid=%lldx%lld hidden=%lld in %.0f ms\n",
           rc, (long long)n, (long long)rows, (long long)cols,
           (long long)v.text_hidden, (double)cwick_prof_ns() / 1e6 - t0);
    if (rc == 0 && n > 0) {
        double mn = 1e30, mx = -1e30, sum = 0.0, ss = 0.0;
        for (int64_t i = 0; i < n * v.text_hidden; i++) {
            float x = embeds[i];
            if (x < mn) mn = x;
            if (x > mx) mx = x;
            sum += x; ss += (double)x * x;
        }
        int64_t d = n * v.text_hidden;
        printf("embeds: min=%.4f max=%.4f mean=%.6f rms=%.6f finite=%d\n",
               mn, mx, sum / d, sqrt(ss / d),
               isfinite((float)(sum / d)) ? 1 : 0);
        printf("row0[0..7]:");
        for (int i = 0; i < 8 && i < v.text_hidden; i++) printf(" %.5f", embeds[i]);
        printf("\n");
        printf("rowN[0..7]:");
        for (int i = 0; i < 8 && i < v.text_hidden; i++)
            printf(" %.5f", embeds[(n - 1) * v.text_hidden + i]);
        printf("\n");
    } else if (rc != 0) {
        fprintf(stderr, "embed: %s\n", cwick_error_message(&err));
    }
    free(embeds); free(bytes);
    nc_vision_close(&v); nc_model_close(&m);
    return rc == 0 ? 0 : 1;
}
