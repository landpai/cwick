/* nc_vision.h -- Pixtral-style vision tower for NemoChonk-Nano.
 *
 * The checkpoint keeps the tower in BF16: a 14px patch convolution, RMSNorm,
 * 30 pre-LN transformer layers with 2D RoPE, a 2x2 patch merger and a
 * GELU adapter into the language hidden size.  Everything runs in pure C on
 * the same mapped tensors as the language model; the pixel path uses ImageIO
 * through the existing PNG/ImageIO helper in h3.c.
 */
#ifndef CWICK_NC_VISION_H
#define CWICK_NC_VISION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "nc_model.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const uint16_t *ln_pre;
    const uint16_t *patch_conv;
    const uint16_t *proj_norm;
    const uint16_t *merge_w;
    const uint16_t *w_in;
    const uint16_t *w_out;
    const uint16_t *wq;
    const uint16_t *wk;
    const uint16_t *wv;
    const uint16_t *wo;
    const uint16_t *attn_norm;
    const uint16_t *ffn_norm;
    const uint16_t *w1;
    const uint16_t *w2;
    const uint16_t *w3;
} nc_vision_layer;

typedef struct nc_vision {
    nc_model *m;
    bool opened;
    int64_t hidden;
    int64_t inter;
    int64_t layers;
    int64_t heads;
    int64_t head_dim;
    int64_t patch;
    int64_t merge;
    int64_t image_size;
    int64_t text_hidden;
    int64_t image_token_id;
    int64_t image_break_id;
    int64_t image_end_id;
    float eps;
    float rope_theta;

    const uint16_t *ln_pre;
    const uint16_t *patch_conv;
    const uint16_t *proj_norm;
    const uint16_t *merge_w;
    const uint16_t *w_in;
    const uint16_t *w_out;
    nc_vision_layer *layer;

    /* 2D RoPE tables: [side][side][head_dim/2][2] (cos, sin). */
    float *rope_cos;
    float *rope_sin;
    int64_t rope_side;
} nc_vision;

int nc_vision_open(nc_vision *v, nc_model *m, cwick_error *err);
void nc_vision_close(nc_vision *v);

/* Decode an image and run the tower. `embeds` receives `n_tokens` rows of
 * `text_hidden` floats, ready for the language model's embedding stream.
 * `rows`/`cols` report the merged token grid (image tokens per row/column). */
int nc_vision_embed(nc_vision *v, const uint8_t *data, size_t len,
                    float **embeds, int64_t *n_tokens, int64_t *rows,
                    int64_t *cols, cwick_error *err);

/* Same, from an already-decoded interleaved RGB image in [0,1]. */
int nc_vision_embed_rgb(nc_vision *v, const float *rgb, int64_t height,
                        int64_t width, float **embeds, int64_t *n_tokens,
                        int64_t *rows, int64_t *cols, cwick_error *err);

#ifdef __cplusplus
}
#endif
#endif /* CWICK_NC_VISION_H */
