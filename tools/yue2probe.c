#include "yue2.h"

#include <errno.h>
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void progress(void *ctx, const char *phase, int64_t done,
                     int64_t total, double frac) {
    (void)ctx;
    fprintf(stderr, "phase=%s %lld/%lld %.1f%%\n", phase,
            (long long)done, (long long)total, frac * 100.0);
}

int main(int argc, char **argv) {
    if (argc < 9) {
        fprintf(stderr, "usage: %s MODEL VAE STYLE LYRICS SECONDS STEPS SEED COT [OUTPUT.wav]\n", argv[0]);
        return 2;
    }
    cwick_error err;
    cwick_error_clear(&err);
    yue2_pipeline *p = NULL;
    if (!yue2_pipeline_open(&p, argv[1], argv[2], &err)) {
        fprintf(stderr, "open: %s\n", cwick_error_message(&err));
        return 1;
    }
    yue2_pipeline_request req;
    memset(&req, 0, sizeof(req));
    req.style = argv[3];
    req.lyrics = argv[4];
    req.seconds = atoi(argv[5]);
    req.steps = atoi(argv[6]);
    req.seed = strtoull(argv[7], NULL, 10);
    req.cot = strcmp(argv[8], "off") == 0 ? YUE2_COT_OFF :
              strcmp(argv[8], "melody") == 0 ? YUE2_COT_MELODY : YUE2_COT_FULL;
    char *abc = NULL;
    const char *abc_file = getenv("CWICK_YUE2_ABC_FILE");
    if (abc_file) {
        size_t abc_len = 0;
        if (cwick_read_file(abc_file, &abc, &abc_len) != 0) {
            fprintf(stderr, "cannot read ABC file\n");
            yue2_pipeline_close(p);
            return 1;
        }
        req.abc = abc;
    }
    req.progress = progress;
    unsigned char *wav = NULL;
    size_t wav_len = 0;
    yue2_timing tim;
    if (!yue2_pipeline_generate(p, &req, &wav, &wav_len, &tim, &err)) {
        fprintf(stderr, "generate: %s\n", cwick_error_message(&err));
        yue2_pipeline_close(p);
        return 1;
    }
    if (getenv("CWICK_YUE2_SEMANTIC_ONLY")) {
        printf("semantic_tokens=%lld semantic_ms=%.3f total_ms=%.3f truncated=%d\n",
               (long long)tim.semantic_tokens, tim.semantic_ms, tim.total_ms,
               tim.semantic_truncated);
        free(wav);
        yue2_pipeline_close(p);
        return 0;
    }
    if (getenv("CWICK_YUE2_PLAN_ONLY")) {
        printf("abc_tokens=%lld abc_truncated=%d abc_ms=%.3f total_ms=%.3f\n",
               (long long)tim.abc_tokens, tim.abc_truncated, tim.abc_ms, tim.total_ms);
        yue2_pipeline_close(p);
        return 0;
    }
    const char *output = argc > 9 ? argv[9] : "output/yue2-probe.wav";
    if (cwick_write_file(output, wav, wav_len) != 0) {
        fprintf(stderr, "write %s: %s\n", output, strerror(errno));
        free(wav);
        yue2_pipeline_close(p);
        return 1;
    }
    printf("model=%s output=%s bytes=%zu samples=%lld rate=%lld frames=%lld\n",
           YUE2_MODEL_ID, output, wav_len, (long long)tim.output_samples,
           (long long)tim.output_rate, (long long)tim.frames);
    printf("total_ms=%.3f load_ms=%.3f tokenize_ms=%.3f abc_ms=%.3f "
           "semantic_ms=%.3f nar_ms=%.3f vae_ms=%.3f wav_ms=%.3f\n",
           tim.total_ms, tim.load_ms, tim.tokenize_ms, tim.abc_ms,
           tim.semantic_ms, tim.nar_ms, tim.vae_ms, tim.wav_ms);
    printf("abc_tokens=%lld semantic_tokens=%lld abc_truncated=%d "
           "semantic_truncated=%d cropped=%d\n",
           (long long)tim.abc_tokens, (long long)tim.semantic_tokens,
           tim.abc_truncated, tim.semantic_truncated, tim.cropped);
    free(wav);
    yue2_pipeline_close(p);
    return 0;
}
