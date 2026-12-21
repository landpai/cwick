#ifndef CWICK_WEMM_DECODE_H
#define CWICK_WEMM_DECODE_H

#include <stddef.h>
#include <stdint.h>

#include "cwick.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint8_t *rgb;
    int width;
    int height;
    double time_sec;
} wemm_frame;

typedef struct {
    float *samples;
    int64_t count;
    int sample_rate;
} wemm_pcm;

typedef struct {
    wemm_frame *frames;
    int frame_count;
    int64_t *frame_indices;
    int64_t total_frames;
    double source_fps;
    wemm_pcm audio;
    double duration_sec;
} wemm_decoded_video;

int wemm_decode_image(const uint8_t *data, size_t bytes, wemm_frame *out,
                      cwick_error *err);
int wemm_decode_audio(const uint8_t *data, size_t bytes, wemm_pcm *out,
                      cwick_error *err);
int wemm_decode_video(const uint8_t *data, size_t bytes, wemm_decoded_video *out,
                      cwick_error *err);
/* Same, but asks AVFoundation for frames no larger than max_side and samples
 * at most max_frames (even) of them. */
int wemm_decode_video_scaled(const uint8_t *data, size_t bytes,
                             wemm_decoded_video *out, int max_side,
                             int max_frames, cwick_error *err);
void wemm_decoded_video_free(wemm_decoded_video *video);

#ifdef __cplusplus
}
#endif

#endif
