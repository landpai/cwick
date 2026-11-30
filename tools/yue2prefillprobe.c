#include "yue2.h"

#include <stdio.h>
#include <stdlib.h>

#include "util.h"

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s MODEL PREFIX.bin LOGITS.bin NEGATIVE_PREFIX.bin\n", argv[0]);
        return 2;
    }
    char *bytes = NULL;
    size_t len = 0;
    if (cwick_read_file(argv[2], &bytes, &len) != 0 || !len || len % sizeof(uint32_t)) {
        fprintf(stderr, "invalid prefix file\n");
        return 1;
    }
    size_t count = len / sizeof(uint32_t);
    uint32_t *ids = (uint32_t *)bytes;
    cwick_error err;
    cwick_error_clear(&err);
    yue2_model *model = NULL;
    if (!yue2_model_open(&model, argv[1], &err)) {
        fprintf(stderr, "open: %s\n", cwick_error_message(&err));
        free(bytes);
        return 1;
    }
    float *logits = malloc(YUE2_VOCAB * sizeof(float));
    if (!logits || !yue2_model_ar_begin(model, ids, count, logits, &err)) {
        fprintf(stderr, "prefill: %s\n", cwick_error_message(&err));
        free(logits); free(bytes); yue2_model_close(model);
        return 1;
    }
    if (cwick_write_file(argv[3], logits, YUE2_VOCAB * sizeof(float)) != 0) {
        fprintf(stderr, "cannot write logits\n");
        free(logits); free(bytes); yue2_model_close(model);
        return 1;
    }
    if (strcmp(argv[4], "-") != 0) {
        char *negative_bytes = NULL;
        size_t negative_len = 0;
        if (cwick_read_file(argv[4], &negative_bytes, &negative_len) != 0 ||
            !negative_len || negative_len % sizeof(uint32_t)) {
            fprintf(stderr, "invalid negative prefix\n");
            free(logits); free(bytes); yue2_model_close(model);
            return 1;
        }
        float *negative = malloc(YUE2_VOCAB * sizeof(float));
        if (!negative || !yue2_model_ar_negative_begin(model,
                (uint32_t *)negative_bytes, negative_len / sizeof(uint32_t),
                negative, &err)) {
            fprintf(stderr, "negative prefill: %s\n", cwick_error_message(&err));
            free(negative); free(negative_bytes); free(logits); free(bytes);
            yue2_model_close(model);
            return 1;
        }
        free(negative);
        free(negative_bytes);
    }
    printf("prefix_tokens=%zu vocab=%d\n", count, YUE2_VOCAB);
    free(logits);
    free(bytes);
    yue2_model_close(model);
    return 0;
}
