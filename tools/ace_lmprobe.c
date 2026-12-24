/* ace_lmprobe: open the ACE-Music-V1-Flash looped Qwen3.5-2B via the Qwen3.5
 * backend and run one prefill forward, printing the last position's top-5.
 * Usage: ace_lmprobe <lm-dir> [max_seq] */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "cwick.h"
#include "q35.h"

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : "models/ACE-Music/ACE-Music-V1-Flash/lm";
    int maxseq = argc > 2 ? atoi(argv[2]) : 128;
    q35_model *m = (q35_model *)calloc(1, sizeof(*m));
    if (!m) return 1;
    cwick_error err = {0};
    if (q35_model_open(m, root, maxseq, &err) != 0) {
        printf("open FAILED: %s\n", err.message);
        return 1;
    }
    printf("open OK: dim=%d layers=%d heads=%d kv=%d hd=%d inter=%d vocab=%d "
           "lin=%d full=%d group=%d rotary=%d\n",
           m->cfg.dim, m->cfg.n_layers, m->cfg.n_heads, m->cfg.n_kv_heads,
           m->cfg.head_dim, m->cfg.inter_dim, m->cfg.vocab_size,
           m->cfg.n_lin_layers, m->cfg.n_full_layers, m->cfg.lin_kv_group,
           m->cfg.rotary_dim);
    int32_t ids[] = {9707, 11, 1879, 3098, 374};
    const int n = 5;
    float *logits = (float *)calloc((size_t)m->cfg.vocab_size, sizeof(float));
    if (!logits) return 1;
    if (q35_model_forward(m, ids, n, 0, logits, &err) != 0) {
        printf("forward FAILED: %s\n", err.message);
        return 1;
    }
    int top[5] = {-1, -1, -1, -1, -1};
    float tv[5] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
    int nonfinite = 0;
    for (int i = 0; i < m->cfg.vocab_size; i++) {
        float v = logits[i];
        if (!isfinite(v)) { nonfinite++; continue; }
        for (int k = 0; k < 5; k++)
            if (v > tv[k]) {
                for (int j = 4; j > k; j--) { tv[j] = tv[j - 1]; top[j] = top[j - 1]; }
                tv[k] = v; top[k] = i;
                break;
            }
    }
    printf("nonfinite=%d top5:", nonfinite);
    for (int k = 0; k < 5; k++) printf(" %d(%.4f)", top[k], tv[k]);
    printf("\n");
    free(logits);
    q35_model_close(m);
    free(m);
    return nonfinite ? 2 : 0;
}
