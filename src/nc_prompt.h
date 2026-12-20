/* nc_prompt.h -- NemoChonk chat rendering with [IMG] placeholders.
 *
 * The language side uses the shared Tekken chat renderer; this helper only
 * walks the OpenAI messages array, replaces each image part with the
 * checkpoint's [IMG] control token and returns the base64 payloads in prompt
 * order so the caller can build a cwick_image_batch.
 */
#ifndef CWICK_NC_PROMPT_H
#define CWICK_NC_PROMPT_H

#include <stddef.h>
#include <stdint.h>

#include "cwick.h"

#define NC_MAX_IMAGES 16

cwick_status nc_prompt_encode(const cwick_tokenizer *tok,
                              const char *messages_json,
                              const char *tools_block,
                              const char *effort_level,
                              char ***images, size_t *n_images,
                              uint32_t **ids, int64_t *n_out,
                              cwick_error *err);
void nc_prompt_free_images(char **images, size_t n);

#endif /* CWICK_NC_PROMPT_H */
