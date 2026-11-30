#include "yue2.h"

#include <stdio.h>
#include <stdlib.h>

#include "util.h"

static int selected_step(int step) {
    static const int steps[] = {0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1536};
    for (size_t i = 0; i < sizeof(steps) / sizeof(steps[0]); i++)
        if (steps[i] == step) return 1;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s MODEL PREFIX.bin TOKENS.bin OUT_DIR\n", argv[0]);
        return 2;
    }
    char *prefix = NULL, *tokens = NULL;
    size_t prefix_len = 0, token_len = 0;
    if (cwick_read_file(argv[2], &prefix, &prefix_len) != 0 || !prefix_len ||
        prefix_len % sizeof(uint32_t) || cwick_read_file(argv[3], &tokens, &token_len) != 0 ||
        !token_len || token_len % sizeof(uint32_t)) return 1;
    size_t count = token_len / sizeof(uint32_t);
    if (count > 2048) count = 2048;
    if (cwick_mkdir_p(argv[4]) != 0) return 1;
    cwick_error err;
    cwick_error_clear(&err);
    yue2_model *model = NULL;
    if (!yue2_model_open(&model, argv[1], &err)) return 1;
    float *logits = malloc(YUE2_VOCAB * sizeof(float));
    if (!logits || !yue2_model_ar_begin(model, (uint32_t *)prefix,
                                        prefix_len / sizeof(uint32_t), logits, &err)) return 1;
    for (size_t step = 0; step <= count; step++) {
        if (selected_step((int)step)) {
            char path[1152];
            snprintf(path, sizeof(path), "%s/logits-%zu.bin", argv[4], step);
            if (cwick_write_file(path, logits, YUE2_VOCAB * sizeof(float)) != 0) return 1;
        }
        if (step == count) break;
        if (!yue2_model_ar_step(model, ((uint32_t *)tokens)[step], logits, NULL, &err)) {
            fprintf(stderr, "step %zu: %s\n", step, cwick_error_message(&err));
            return 1;
        }
    }
    printf("steps=%zu\n", count);
    free(logits); free(tokens); free(prefix); yue2_model_close(model);
    return 0;
}
