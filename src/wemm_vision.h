/* wemm_vision.h — WeMM's complete BF16 vision tower.
 *
 * The tower borrows a cwick_safetensors mapping; the mapping must outlive it.
 * RGB input is tightly packed, top-to-bottom, three bytes per pixel. The frame
 * must already have the processor's size (both dimensions multiples of 32).
 * Rescaling, RGB conversion, and EXIF handling belong to the media decoder.
 */
#ifndef CWICK_WEMM_VISION_H
#define CWICK_WEMM_VISION_H

#include <stdint.h>

#include "cwick.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WEMM_VISION_OUTPUT_DIM 2048

typedef struct wemm_vision wemm_vision;

/* Bind and validate every published model.visual.* tensor. No weights are
 * pruned, quantized further, or copied out of BF16/F32 storage. */
wemm_vision *wemm_vision_open(const char *root, const cwick_safetensors *saf,
                              cwick_error *err);
/* Same tower, but accepts a different top-level model_type (Qwen4 ships an
 * identical visual stack under `qwen4_moe`). Geometry stays strictly checked. */
wemm_vision *wemm_vision_open_typed(const char *root,
                                    const cwick_safetensors *saf,
                                    const char *want_type, cwick_error *err);
void wemm_vision_close(wemm_vision *v);

/* Number of merged embeddings for an already-resized frame, or -1 when either
 * dimension is not a positive multiple of 32. */
int wemm_vision_token_count(int width, int height);

/* Encode one RGB frame. On success, *out is a malloc-owned
 * [tokens][WEMM_VISION_OUTPUT_DIM] row-major float array. *grid_w and *grid_h
 * are the source model's UNMERGED patch-grid dimensions (width/16, height/16);
 * tokens == (*grid_w / 2) * (*grid_h / 2). The caller free()s *out. */
cwick_status wemm_vision_embed_rgb(wemm_vision *v, const uint8_t *rgb,
                                   int width, int height, float **out,
                                   int *grid_w, int *grid_h, cwick_error *err);
cwick_status wemm_vision_embed_pair_rgb(wemm_vision *v, const uint8_t *rgb1,
                                        const uint8_t *rgb2, int width, int height,
                                        float **out, int *grid_w, int *grid_h,
                                        cwick_error *err);

#ifdef __cplusplus
}
#endif

#endif
