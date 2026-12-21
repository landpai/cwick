/* ncforwardtest.c -- smoke-test the NemoChonk forward numerically:
 * load weights + tokenizer, run a short prompt through prefill and a few
 * decode steps, print top-1 token/string and logits health per step.
 *
 *   ncforwardtest <model-root> <prompt> [steps]
 */
#include "cwick.h"
#include "nc_model.h"
#include "nc_forward.h"
#include "nc_tok.h"
#include "models.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: ncforwardtest <model-root> <prompt> [steps]\n");
        return 2;
    }
    const char *root = argv[1], *prompt = argv[2];
    int steps = argc > 3 ? atoi(argv[3]) : 8;
    cwick_error err; cwick_error_clear(&err);

    char cfg[1152];
    cwick_model_config_path(root, cfg, sizeof(cfg));
    cwick_model_spec spec;
    if (cwick_model_spec_load(cfg, &spec, &err) != CWICK_OK) {
        fprintf(stderr, "spec: %s\n", cwick_error_message(&err)); return 1;
    }
    nc_model m;
    cwick_pool_init();
    if (getenv("NCFT_METAL")) cwick_metal_force(1);
    if (nc_model_open(&m, root, &spec, &err) != 0) {
        fprintf(stderr, "load: %s\n", cwick_error_message(&err)); return 1;
    }
    if (getenv("CWICK_NC_GPU_GEMM")) nc_model_repack_aligned(&m);
    nc_forward f;
    nc_forward_init(&f, &m, 512, &err);
    if (getenv("NCFT_SELFTEST")) nc_gpu_verify_mixer(&f);

    nc_tok *tok = nc_tok_load(root, &err);
    if (!tok) { fprintf(stderr, "tok: %s\n", cwick_error_message(&err)); return 1; }

    /* Encode prompt with specials recognised (Mistral [INST] style from text). */
    uint32_t *ids = NULL; int64_t n = 0;
    nc_tok_encode_ext(tok, prompt, strlen(prompt), &ids, &n, 1);
    printf("prompt tokens: %lld\n", (long long)n);
    if (getenv("NCFT_TOP")) {
        printf("prompt ids:");
        for (int64_t i = 0; i < n; i++) printf(" %u", ids[i]);
        printf("\n");
        /* Tokenizer round-trip sanity: decoding the prompt ids should give the
         * original text (minus specials), not a fixed 'dr'-like string. */
        char *rt = NULL; size_t rtl = 0;
        nc_tok_decode(tok, ids, n, &rt, &rtl);
        printf("prompt roundtrip: [%.*s]\n", (int)rtl, rt ? rt : "");
        free(rt);
    }

    float *logits = (float *)malloc((size_t)spec.vocab_size * sizeof(float));
    int64_t pos = 0;
    const char *chunke = getenv("NCFT_CHUNK");
    if (chunke && *chunke) {
        int64_t chunk = atoll(chunke);
        double t0 = (double)cwick_prof_ns() / 1e6;
        int64_t iu = 0;
        for (int64_t i = 0; i < n; i += chunk) {
            int64_t take = n - i < chunk ? n - i : chunk;
            if (nc_forward_prefill(&f, ids + i, take, pos, NULL, 0, &iu, 10,
                                   logits, &err) != CWICK_OK) {
                fprintf(stderr, "chunk prefill: %s\n", cwick_error_message(&err));
                return 1;
            }
            pos += take;
        }
        double ms = (double)cwick_prof_ns() / 1e6 - t0;
        printf("chunk prefill: %lld tokens in %.1f ms = %.2f tok/s (chunk %lld)\n",
               (long long)n, ms, n / (ms / 1000.0), (long long)chunk);
    } else {
    /* Prefill all but the last token, feeding the last to get first logits. */
    for (int64_t i = 0; i < n; i++) {
        if (nc_forward_step(&f, ids[i], pos++, NULL, logits, &err) != CWICK_OK) {
            fprintf(stderr, "forward step %lld: %s\n", (long long)i, cwick_error_message(&err));
            return 1;
        }
        if (getenv("NCFT_VERBOSE")) {
            int nan = 0; float mx = -1e30f;
            for (int64_t v = 0; v < spec.vocab_size; v++) {
                if (isnan(logits[v]) || isinf(logits[v])) nan++;
                if (logits[v] > mx) mx = logits[v];
            }
            fprintf(stderr, "prefill %lld token=%u nan=%d max=%.3f\n",
                    (long long)i, ids[i], nan, mx);
        }
    }
    }
    if (getenv("NCFT_CMP")) {
        /* Validate the chunked prefill against the per-token path: same last-token
         * logits must come out. */
        float *lt = (float *)malloc((size_t)spec.vocab_size * sizeof(float));
        memcpy(lt, logits, (size_t)spec.vocab_size * sizeof(float));
        nc_forward_reset(&f);
        int64_t iu = 0;
        cwick_error e2; cwick_error_clear(&e2);
        double tw0 = (double)cwick_prof_ns() / 1e6;
        if (nc_forward_prefill(&f, ids, n, 0, NULL, 0, &iu, 10, logits, &e2)
                != CWICK_OK) {
            fprintf(stderr, "prefill: %s\n", cwick_error_message(&e2));
            return 1;
        }
        double twms = (double)cwick_prof_ns() / 1e6 - tw0;
        printf("warm prefill: %lld tokens in %.1f ms = %.2f tok/s\n",
               (long long)n, twms, n / (twms / 1000.0));
        int64_t aA = 0, aB = 0; float bA = -1e30f, bB = -1e30f; double md = 0.0;
        for (int64_t v = 0; v < spec.vocab_size; v++) {
            if (lt[v] > bA) { bA = lt[v]; aA = v; }
            if (logits[v] > bB) { bB = logits[v]; aB = v; }
            double d = fabs((double)lt[v] - (double)logits[v]);
            if (d > md) md = d;
        }
        printf("CMP per-token top=%lld chunk top=%lld  maxabs=%.6f  %s\n",
               (long long)aA, (long long)aB, md, aA == aB ? "MATCH" : "DIFF");
        free(lt);
    }
    if (getenv("NCFT_DUMPH")) {
        /* Dump final logits vector to file for cross-prompt comparison. */
        const char *tag = getenv("NCFT_DUMPH");
        char path[512]; snprintf(path, sizeof(path), "/tmp/nclogits_%s.bin", tag);
        FILE *fp = fopen(path, "wb");
        if (fp) { fwrite(logits, sizeof(float), (size_t)spec.vocab_size, fp); fclose(fp); }
        printf("dumped logits -> %s\n", path);
    }
    /* Choose top-1 from the last prefill step. */
    uint32_t cur = 0; float best = -1e30f;
    for (int64_t v = 0; v < spec.vocab_size; v++) if (logits[v] > best) { best = logits[v]; cur = (uint32_t)v; }

    uint32_t *gen = (uint32_t *)malloc((size_t)(steps + 1) * sizeof(uint32_t));
    gen[0] = cur;
    printf("first token id=%u\n", cur);
    if (getenv("NCFT_TOP")) {
        /* Report the top-5 of the first logits vector with decoded text. */
        float save[5]; uint32_t ids5[5];
        float *work = (float *)malloc((size_t)spec.vocab_size * sizeof(float));
        memcpy(work, logits, (size_t)spec.vocab_size * sizeof(float));
        for (int t = 0; t < 5; t++) {
            float b = -1e30f; uint32_t bi = 0;
            for (int64_t v = 0; v < spec.vocab_size; v++)
                if (work[v] > b) { b = work[v]; bi = (uint32_t)v; }
            save[t] = b; ids5[t] = bi; work[bi] = -1e30f;
            char *txt = NULL; size_t tl = 0;
            nc_tok_decode(tok, &bi, 1, &txt, &tl);
            printf("  top%d id=%u logit=%.3f text=[%s]\n", t, bi, save[t],
                   txt ? txt : "");
            free(txt);
        }
        free(work);
    }
    for (int s = 0; s < steps; s++) {
        /* Health of the logits vector from the step that produced cur. */
        float mn = logits[0], mx = logits[0]; int nan = 0;
        for (int64_t v = 0; v < spec.vocab_size; v++) {
            float x = logits[v]; if (isnan(x) || isinf(x)) nan++;
            if (x < mn) mn = x; if (x > mx) mx = x;
        }
        const char *piece = nc_tok_piece(tok, cur, NULL);
        printf("step %2d: id=%-7u logits[min=%.2f max=%.2f nan=%d] piece=%.40s\n",
               s, cur, mn, mx, nan, piece ? piece : "<?>");

        if (nc_forward_step(&f, cur, pos++, NULL, logits, &err) != CWICK_OK) {
            fprintf(stderr, "decode step %d: %s\n", s, cwick_error_message(&err)); return 1;
        }
        best = -1e30f;
        for (int64_t v = 0; v < spec.vocab_size; v++) if (logits[v] > best) { best = logits[v]; cur = (uint32_t)v; }
        gen[s+1] = cur;
    }
    char *text = NULL; size_t tl = 0;
    nc_tok_decode(tok, gen, steps + 1, &text, &tl);
    printf("generated: %s\n", text ? text : "");

    free(text); free(gen); free(logits); free(ids);
    nc_tok_free(tok);
    nc_forward_free(&f);
    nc_model_close(&m);
    cwick_model_spec_free(&spec);
    return 0;
}
