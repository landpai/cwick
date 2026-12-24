/* ace_dit.h — ACE-Music-V1-Flash DiT: checkpoint loader and, in stages, the
 * three towers, refiner and flow solver that turn music tokens into latents. */
#ifndef CWICK_ACE_DIT_H
#define CWICK_ACE_DIT_H

#include <stdbool.h>
#include <stdint.h>

#include "cwick.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ace_dit ace_dit;

/* Open dit/config.json + dit/weights.safetensors and validate the layout:
 * three 24-layer Qwen3.5 towers, the 18 refiner tensors on layers 18-23, the
 * silence prefix and the flow-head projections. */
ace_dit *ace_dit_open(const char *dit_dir, cwick_error *err);
void ace_dit_close(ace_dit *d);

/* Fault the DiT weights into core and wire them (small enough to hold whole). */
uint64_t ace_dit_make_resident(ace_dit *d);

/* Geometry / structure report, for the loader probe. */
void ace_dit_report(const ace_dit *d);

/* Dit tokenizer (dit/tokenizer) — shared by the prompt and lyric encoders. */
bool ace_dit_tokenize(ace_dit *d, const char *text, uint32_t **ids, int64_t *n, cwick_error *err);
const uint16_t *ace_dit_prompt_embed_row(const ace_dit *d, uint32_t id);
int ace_dit_tower_dim(const ace_dit *d);

/* Audio-branch input for `F` frames: value(noise)[F,128], source[F,128],
 * chunk_mask[F], music codes[F] (raw 0..32767) -> out[F,hidden]. */
int ace_dit_audio_frames(ace_dit *d, const float *value, const float *source,
                         const int32_t *chunk_mask, const int32_t *codes, int F,
                         float *out);

/* Flow velocity at ODE time t: (value,source,codes,prompt,lyric) -> [F,128].
 * prompt/lyric are the text-encoder hidden states [tokens,1024]. */
int ace_dit_velocity(ace_dit *d, const float *value, const float *source,
                     const int32_t *chunk_mask, const int32_t *codes, int F, float t,
                     const float *prompt, int Np, const float *lyric, int Nl, float *out);

/* Euler-integrate the flow from seeded noise to F frames of latents [F,128]. */
int ace_dit_generate_latents(ace_dit *d, const int32_t *codes, int F, float tstart,
                             const float *prompt, int Np, const float *lyric, int Nl,
                             int steps, uint64_t seed, float *latents);
/* Same, reporting each velocity evaluation: (done, total) spans every window
 * and step of the whole latent, so the caller gets live flow progress. */
int ace_dit_generate_latents_ex(ace_dit *d, const int32_t *codes, int F, float tstart,
                                const float *prompt, int Np, const float *lyric, int Nl,
                                int steps, uint64_t seed, float *latents,
                                void (*progress)(void *ctx, int64_t done, int64_t total),
                                void *pctx);

/* Seeded-noise prefix, timeline windows and AB3 quadrature checks. */
bool ace_dit_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* CWICK_ACE_DIT_H */
