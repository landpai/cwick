/* ncprobe.c — verify the NemoChonk weight layout loads and the loader sees
 * the geometry the checkpoint actually ships. Print-only; never mutates.
 *
 *   ncprobe <model-root>
 */
#include "cwick.h"
#include "nc_model.h"
#include "models.h"
#include "util.h"

#include <stdio.h>
#include <stdlib.h>

static void show(nc_model *m, const char *name) {
    const cwick_st_tensor *t = nc_weight(m, name);
    if (!t) { printf("  MISSING  %s\n", name); return; }
    const char *dt = t->dtype == CWICK_ST_BF16 ? "BF16" :
                     t->dtype == CWICK_ST_F32 ? "F32" :
                     t->dtype == CWICK_ST_F8_E4M3 ? "F8_E4M3" :
                     t->dtype == CWICK_ST_U8 ? "U8" :
                     t->dtype == CWICK_ST_I8 ? "I8" : "OTHER";
    printf("  %-52s %-8s [%lld, %lld]\n", name, dt,
           (long long)t->rows, (long long)t->cols);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: ncprobe <model-root>\n");
        return 2;
    }
    const char *root = argv[1];
    char cfg[1152];
    if (!cwick_model_config_path(root, cfg, sizeof(cfg))) {
        fprintf(stderr, "ncprobe: no params.json under %s\n", root);
        return 1;
    }
    cwick_error err; cwick_error_clear(&err);
    cwick_model_spec spec;
    if (cwick_model_spec_load(cfg, &spec, &err) != CWICK_OK) {
        fprintf(stderr, "ncprobe: spec: %s\n", cwick_error_message(&err));
        return 1;
    }
    printf("spec: %s  H=%lld L=%lld experts=%lld topk=%lld "
           "KDA=%lld DSA=%lld residuals=%lld\n",
           spec.model_type, (long long)spec.hidden_size,
           (long long)spec.num_hidden_layers, (long long)spec.num_experts,
           (long long)spec.num_experts_per_token, (long long)spec.kda_layers,
           (long long)spec.dsa_layers, (long long)spec.num_residuals);

    nc_model m;
    if (nc_model_open(&m, root, &spec, &err) != 0) {
        fprintf(stderr, "ncprobe: load: %s\n", cwick_error_message(&err));
        cwick_model_spec_free(&spec);
        return 1;
    }
    printf("shards=%lld tensors=%zu resident=%.2f GiB\n",
           (long long)cwick_safetensors_count_shards(&m.saf),
           m.saf.tensor_count, m.resident_bytes / (1024.0 * 1024 * 1024));

    printf("key tensors:\n");
    show(&m, "tok_embeddings.weight");
    show(&m, "output.weight");
    show(&m, "norm.weight");
    show(&m, "layers.0.attention.wq.weight");
    show(&m, "layers.0.attention.decay.A_log");
    show(&m, "layers.5.attention.wq.weight");
    show(&m, "layers.5.attention.wq.qscale_weight");
    show(&m, "layers.7.experts.0.w1.weight");
    show(&m, "layers.7.experts.0.w1.weight_scale");
    show(&m, "vision_encoder.patch_conv.weight");
    show(&m, "patch_merger.merging_layer.weight");

    /* MXFP4 dequant sanity: one expert w1 row -> value range. */
    const cwick_st_tensor *w = nc_weight(&m, "layers.7.experts.0.w1.weight");
    const cwick_st_tensor *s = nc_weight(&m, "layers.7.experts.0.w1.weight_scale");
    if (w && s) {
        int64_t n = w->cols * 2;  /* packed nibbles */
        float *row = (float *)malloc((size_t)n * sizeof(float));
        nc_mxfp4_row((const uint8_t *)w->data, (const uint8_t *)s->data, row, n);
        float lo = row[0], hi = row[0];
        for (int64_t i = 1; i < n; i++) { if (row[i] < lo) lo = row[i]; if (row[i] > hi) hi = row[i]; }
        printf("mxfp4 w1 row0: n=%lld range=[%.3f, %.3f] first8=", (long long)n, lo, hi);
        for (int i = 0; i < 8; i++) printf("%.2f ", row[i]);
        printf("\n");
        free(row);
    }

    nc_model_close(&m);
    cwick_model_spec_free(&spec);
    return 0;
}
