/* mg_prompt.h — Muse-Glimmer chat rendering and media extraction.
 *
 * The checkpoint ships a Jinja template, not a config-driven one, so the
 * transport is ported here: <|start|>ROLE<|message|>...<|eot|> records, an
 * always-present system block (identity, cutoff, reasoning strength, valid
 * recipients), `to=self` reasoning records and `to=NAME` tool records carrying
 * <atem:function_calls> blocks. Images and videos become single placeholder
 * tokens here; the engine expands them once the vision tower knows each
 * grid's size.
 */
#ifndef CWICK_MG_PROMPT_H
#define CWICK_MG_PROMPT_H

#include <stddef.h>
#include <stdint.h>

#include "cwick.h"

#define MG_MEDIA_IMAGE 1
#define MG_MEDIA_VIDEO 2

typedef struct mg_media_src {
    int kind;
    char *b64;      /* owned base64 payload (data URL prefix stripped) */
} mg_media_src;

cwick_status mg_prompt_encode(const cwick_tokenizer *tok,
                              const char *messages_json,
                              const char *tools_json,
                              const char *effort_level,
                              mg_media_src **media, size_t *n_media,
                              uint32_t **ids, int64_t *n_out,
                              cwick_error *err);
void mg_prompt_free_media(mg_media_src *media, size_t n);

/* Reasoning strength number the renderer writes into the system block
 * (0 disables the reasoning record; the prompt then opens `to=user`). */
int mg_effort_strength(const char *level);

#endif /* CWICK_MG_PROMPT_H */
