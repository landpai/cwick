/*
 * ace_decoder.h — the ACE-Music-V1-Flash audio decoder and its inverse STFT.
 *
 * The music language model and DiT leave 128-channel latents at 25 frames per
 * second. This module turns those latents into 48 kHz stereo PCM with the
 * checkpoint's own decoder: a 1-D bottleneck, a pre-split block, seven
 * upsampling blocks run once per channel, a 7x7 output convolution that
 * predicts a centred STFT (4096/480, periodic Hann), and the inverse STFT.
 *
 * Two design points keep the port faithful:
 *
 *  - The release stores transposed convolutions as [out, kt, kf, in] tensors.
 *    They are folded once at load time into a plain 2x2 or 3x3 convolution with
 *    one output channel per upsampling phase, then the phases are interleaved by
 *    depth_to_space and cropped, as the checkpoint's decoder layout requires. A
 *    folded kernel therefore produces `out * phases_t * phases_f` channels before
 *    the interleave.
 *  - Every 2-D layer is [channels][frequency][time] with frequency the faster
 *    spatial axis. Frequency runs 8 -> 2048 and time doubles at the first two
 *    blocks, so the STFT frame count is 4x the latent frame count.
 */
#ifndef CWICK_ACE_DECODER_H
#define CWICK_ACE_DECODER_H

#include <stdbool.h>
#include <stdint.h>

#include "cwick.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ACE_DEC_LATENT_CHANNELS 128
#define ACE_DEC_SAMPLES_PER_LATENT 1920
#define ACE_DEC_SAMPLE_RATE 48000
#define ACE_DEC_CHANNELS 2
#define ACE_DEC_BLOCKS 7 /* decoder_stream.0 .. .6 */
#define ACE_DEC_STREAMS 2

typedef struct ace_decoder ace_decoder;

/* Open the decoder from a directory holding config.json and weights.safetensors
 * (models/ACE-Music/ACE-Music-V1-Flash/decoder). All weights are float32 in the
 * checkpoint and are referenced through the mmap, not copied; only the folded
 * upsampling kernels are built here. */
bool ace_decoder_open(ace_decoder **out, const char *decoder_dir, cwick_error *err);
void ace_decoder_close(ace_decoder *d);

/* Decode `frames` + 1 latent frames to interleaved stereo float PCM.
 *
 * `latent` is frame-major: latent[frame * 128 + channel]. The output is
 * `frames * samples_per_latent` interleaved samples (2 per frame position),
 * malloc'd and returned through *pcm; free it with free(). Chunks overlap by
 * config.chunk_overlap frames internally, so a whole song is
 * ace_decoder_decode(d, latents, total_frames, &pcm, &samples).
 *
 * `progress`, when non-NULL, is called with (done_chunks, total_chunks) after
 * every decoded chunk. */
bool ace_decoder_decode(ace_decoder *d, const float *latent, int frames,
                        float **pcm, int64_t *samples,
                        void (*progress)(void *ctx, int done, int total), void *ctx,
                        cwick_error *err);

/* The decoder's 48 kHz sample rate and interleaved channel count. */
int ace_decoder_sample_rate(const ace_decoder *d);

/* Self-checks used by `make test`: inverse STFT round-trip and a small full
 * decode that must be finite and non-silent. The full decode needs the real
 * checkpoint; the iSTFT check does not. */
bool ace_istft_selftest(void);
bool ace_decoder_selftest(const char *decoder_dir);

#ifdef __cplusplus
}
#endif

#endif /* CWICK_ACE_DECODER_H */
