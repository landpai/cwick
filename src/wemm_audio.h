/* wemm_audio.h — WeMM's complete BF16 Whisper/Q-Former audio tower.
 *
 * PCM is mono float32 at 16 kHz, normally in [-1, 1]. The shipped processor's
 * standalone-audio route rounds it through PCM16 before feature extraction.
 * The tower borrows a cwick_safetensors mapping; the mapping must outlive it.
 */
#ifndef CWICK_WEMM_AUDIO_H
#define CWICK_WEMM_AUDIO_H

#include <stddef.h>
#include <stdint.h>

#include "cwick.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WEMM_AUDIO_OUTPUT_DIM 2048
#define WEMM_AUDIO_SAMPLE_RATE 16000
#define WEMM_AUDIO_WINDOW_SAMPLES 480000
#define WEMM_AUDIO_TOKENS_PER_WINDOW 300

typedef struct wemm_audio wemm_audio;

/* Bind and validate every published model.audio.* tensor used by the encoder,
 * two-layer query-only BERT, and audio_proj. */
wemm_audio *wemm_audio_open(const char *root, const cwick_safetensors *saf,
                            cwick_error *err);
void wemm_audio_close(wemm_audio *a);

/* Processor token accounting: clips shorter than one second are zero padded,
 * then 30-second windows each produce 300 query tokens. Returns -1 for empty
 * input or an unrepresentable token count. */
int wemm_audio_token_count(size_t samples);

/* Encode PCM into a malloc-owned [tokens][WEMM_AUDIO_OUTPUT_DIM] row-major
 * float array. On success *out_tokens == wemm_audio_token_count(samples).
 * The caller free()s *out. */
cwick_status wemm_audio_embed_pcm(wemm_audio *a, const float *pcm, size_t samples,
                                  float **out, int *out_tokens,
                                  cwick_error *err);
cwick_status wemm_audio_embed_pcm_mode(wemm_audio *a, const float *pcm,
                                       size_t samples, bool pcm16,
                                       float **out, int *out_tokens,
                                       cwick_error *err);

#ifdef __cplusplus
}
#endif

#endif
