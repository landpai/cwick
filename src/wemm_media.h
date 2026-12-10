#ifndef CWICK_WEMM_MEDIA_H
#define CWICK_WEMM_MEDIA_H

#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "json.h"
#include "wemm.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WEMM_MAX_MEDIA 16
#define WEMM_MAX_EMBEDDING_SPANS 4096
#define WEMM_MAX_MEDIA_BYTES (64u * 1024u * 1024u)

typedef enum {
    WEMM_MEDIA_IMAGE = 1,
    WEMM_MEDIA_AUDIO = 2,
    WEMM_MEDIA_VIDEO = 3,
} wemm_media_kind;

typedef struct {
    wemm_media_kind kind;
    char mime[96];
    uint8_t *data;
    size_t bytes;
    int token_count;             /* number of media embedding rows */
    float *embeddings;
    int32_t *sequence_ids;       /* full template sequence, including markers */
    int *embedding_rows;         /* per sequence token: row index, or -1 */
    int sequence_count;
    int64_t *rope_t;
    int64_t *rope_h;
    int64_t *rope_w;
} wemm_media_item;

typedef struct wemm_media_batch {
    wemm_media_item items[WEMM_MAX_MEDIA];
    int count;
    int64_t token_count;
} wemm_media_batch;

typedef struct {
    bool thinking;
    /* Qwen4 ships its own chat template. Sharing the other checkpoint's
     * prompt with it changes the tool DSL preamble, the system/tool turn
     * order and the think-block prefix, so the model answers prose instead
     * of emitting a call. WeMM keeps the original layout. */
    bool q4;
    const char *effort;      /* canonical cwick level, for the Qwen4 preamble */
} wemm_prompt_opts;

void wemm_media_batch_init(wemm_media_batch *batch);
void wemm_media_batch_free(wemm_media_batch *batch);
int wemm_media_batch_parse(json_value *messages, wemm_media_batch *batch,
                           cwick_error *err);
int wemm_media_process(void *model, const cwick_tokenizer *tok,
                       wemm_media_batch *batch, cwick_error *err);
char *wemm_prompt_encode(json_value *messages, json_value *tools,
                         const wemm_prompt_opts *opts, size_t *out_len,
                         cwick_error *err);
int wemm_expand_tokens(const cwick_tokenizer *tok, const char *prompt,
                       const wemm_media_batch *batch, int32_t **out_ids,
                       int64_t **out_rope_t, int64_t **out_rope_h,
                       int64_t **out_rope_w, size_t *out_len,
                       cwick_error *err);
int wemm_media_locate_spans(const int32_t *ids, size_t n,
                            const wemm_media_batch *batch,
                            wemm_embedding_span *spans, int *n_spans,
                            cwick_error *err);
bool wemm_prompt_is_toolcall(const char *text);
void wemm_prompt_opts_default(wemm_prompt_opts *opts);

#ifdef __cplusplus
}
#endif

#endif
