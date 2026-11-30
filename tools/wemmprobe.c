#include "cwick.h"
#include "log.h"
#include "util.h"
#include "wemm.h"
#include "wemm_prompt.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : "models/tencent/WeMM-Video-35BA3B";
    const char *prompt = argc > 2 ? argv[2] :
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nSay hello.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n";
    char *prompt_file_text = NULL;
    if (getenv("WEMM_PROBE_PROMPT_FILE")) {
        size_t prompt_file_len = 0;
        if (cwick_read_file(getenv("WEMM_PROBE_PROMPT_FILE"), &prompt_file_text,
                            &prompt_file_len) != 0) {
            fprintf(stderr, "cannot read prompt file\n");
            return 1;
        }
        prompt = prompt_file_text;
    }
    cwick_error err;
    cwick_error_clear(&err);
    char cfg[1200];
    snprintf(cfg, sizeof(cfg), "%s/config.json", root);
    cwick_model_spec spec;
    if (cwick_model_spec_load(cfg, &spec, &err) != CWICK_OK) {
        fprintf(stderr, "contract: %s\n", cwick_error_message(&err));
        return 1;
    }
    cwick_tokenizer *tok = NULL;
    if (cwick_tokenizer_load(root, &spec, &tok, &err) != CWICK_OK) {
        fprintf(stderr, "tokenizer: %s\n", cwick_error_message(&err));
        return 1;
    }
    uint32_t *ids = NULL;
    int64_t n = 0;
    if (cwick_tokenizer_encode(tok, prompt, &ids, &n, &err) != CWICK_OK) {
        fprintf(stderr, "encode: %s\n", cwick_error_message(&err));
        return 1;
    }
    if (getenv("WEMM_PROBE_TOKENS_ONLY")) {
        for (int64_t i = 0; i < n; i++) printf("%u%s", ids[i], i + 1 == n ? "\n" : " ");
        free(ids);
        free(prompt_file_text);
        cwick_tokenizer_free(tok);
        cwick_model_spec_free(&spec);
        return 0;
    }
    wemm_model model;
    if (wemm_model_open(&model, root, 4096, &err) != 0) {
        fprintf(stderr, "model: %s\n", cwick_error_message(&err));
        return 1;
    }
    if (getenv("WEMM_REPLAY_MEDIA")) {
        FILE *f = fopen(getenv("WEMM_REPLAY_MEDIA"), "rb");
        if (!f) { fprintf(stderr, "cannot open replay prompt\n"); return 1; }
        uint32_t count = 0;
        if (fread(&count, sizeof(count), 1, f) != 1 || count == 0 || count > 1000000) return 1;
        int32_t *rids = malloc((size_t)count * sizeof(int32_t));
        int64_t *rt = malloc((size_t)count * sizeof(int64_t));
        int64_t *rh = malloc((size_t)count * sizeof(int64_t));
        int64_t *rw = malloc((size_t)count * sizeof(int64_t));
        if (!rids || !rt || !rh || !rw || fread(rids, sizeof(int32_t), count, f) != count ||
            fread(rt, sizeof(int64_t), count, f) != count ||
            fread(rh, sizeof(int64_t), count, f) != count ||
            fread(rw, sizeof(int64_t), count, f) != count) return 1;
        fclose(f);
        int start = -1, rows = 0;
        for (uint32_t i = 0; i < count; i++) if (rids[i] == WEMM_TOK_IMAGE_PAD) {
            if (start < 0) start = (int)i;
            rows++;
        }
        const char *item_path = getenv("WEMM_REPLAY_ITEM");
        f = fopen(item_path ? item_path : "/tmp/wemm-c-item-0.bin", "rb");
        if (!f || start < 0 || rows <= 0) return 1;
        float *emb = malloc((size_t)rows * model.cfg.dim * sizeof(float));
        if (!emb || fread(emb, sizeof(float), (size_t)rows * model.cfg.dim, f) !=
                    (size_t)rows * model.cfg.dim) return 1;
        fclose(f);
        wemm_embedding_span span = {start, rows, emb};
        wemm_position_grid grid = {rt, rh, rw};
        double t0 = cwick_prof_ns();
        if (wemm_model_forward_media(&model, rids, (int)count, 0, &grid,
                                     &span, 1, model.logits, &err) != 0) {
            fprintf(stderr, "replay: %s\n", cwick_error_message(&err));
            return 1;
        }
        double ms = (double)(cwick_prof_ns() - t0) / 1e6;
        int top[20];
        for (int k = 0; k < 20; k++) {
            top[k] = -1;
            float value = -INFINITY;
            for (int v = 0; v < model.cfg.vocab_size; v++) {
                int seen = 0;
                for (int j = 0; j < k; j++) if (top[j] == v) seen = 1;
                if (!seen && model.logits[v] > value) {
                    value = model.logits[v];
                    top[k] = v;
                }
            }
            printf("%d %.9g\n", top[k], value);
        }
        fprintf(stderr, "replay_tokens=%u prefill_ms=%.3f prefill_toks=%.3f\n",
                count, ms, (double)count * 1000.0 / ms);
        free(rids); free(rt); free(rh); free(rw); free(emb);
        free(prompt_file_text);
        wemm_model_close(&model);
        cwick_tokenizer_free(tok);
        cwick_model_spec_free(&spec);
        return 0;
    }
    int32_t *signed_ids = malloc((size_t)n * sizeof(int32_t));
    for (int64_t i = 0; i < n; i++) signed_ids[i] = (int32_t)ids[i];
    double t0 = cwick_prof_ns();
    if (wemm_model_forward(&model, signed_ids, (int)n, 0, model.logits, &err) != 0) {
        fprintf(stderr, "forward: %s\n", cwick_error_message(&err));
        return 1;
    }
    double ms = (double)(cwick_prof_ns() - t0) / 1e6;
    int top[20];
    for (int k = 0; k < 20; k++) {
        top[k] = -1;
        float best = -INFINITY;
        for (int v = 0; v < model.cfg.vocab_size; v++) {
            int seen = 0;
            for (int j = 0; j < k; j++) if (top[j] == v) seen = 1;
            if (!seen && model.logits[v] > best) { best = model.logits[v]; top[k] = v; }
        }
        printf("%d %.9g\n", top[k], best);
    }
    fprintf(stderr, "prompt_tokens=%lld prefill_ms=%.3f prefill_toks=%.3f\n",
            (long long)n, ms, (double)n * 1000.0 / ms);
    if (getenv("WEMM_PROBE_DECODE")) {
        int32_t next = top[0];
        double decode_start = cwick_prof_ns();
        int steps = getenv("WEMM_PROBE_DECODE_STEPS")
                         ? atoi(getenv("WEMM_PROBE_DECODE_STEPS")) : 8;
        if (steps < 1) steps = 1;
        if (steps > 1000) steps = 1000;
        for (int k = 0; k < steps; k++) {
            if (wemm_model_forward(&model, &next, 1, n + k, model.logits, &err) != 0) {
                fprintf(stderr, "decode: %s\n", cwick_error_message(&err));
                return 1;
            }
            next = 0;
            for (int v = 1; v < model.cfg.vocab_size; v++)
                if (model.logits[v] > model.logits[next]) next = v;
            printf("decode %d %d %.9g\n", k, next, model.logits[next]);
            if (getenv("WEMM_PROBE_DECODE_TOP10")) {
                int top[10];
                for (int j = 0; j < 10; j++) {
                    top[j] = -1;
                    float best = -INFINITY;
                    for (int v = 0; v < model.cfg.vocab_size; v++) {
                        int seen = 0;
                        for (int q = 0; q < j; q++) if (top[q] == v) seen = 1;
                        if (!seen && model.logits[v] > best) {
                            best = model.logits[v]; top[j] = v;
                        }
                    }
                    printf("decode_top10 %d %d %d %.9g\n", k, j, top[j], best);
                }
            }
        }
        double decode_ms = (double)(cwick_prof_ns() - decode_start) / 1e6;
        fprintf(stderr, "decode_steps=%d decode_ms=%.3f decode_toks=%.3f\n",
                steps, decode_ms, (double)steps * 1000.0 / decode_ms);
    }
    free(signed_ids);
    free(ids);
    free(prompt_file_text);
    wemm_model_close(&model);
    cwick_tokenizer_free(tok);
    cwick_model_spec_free(&spec);
    return 0;
}
