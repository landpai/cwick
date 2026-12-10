/* q4_gpu.h — the Qwen4 single-command-buffer decode step.
 *
 * Optional and best-effort, exactly like q35_gpu.h: q4_model_forward falls
 * back to the CPU path when q4_gpu_step() declines, and q4_gpu_close() is
 * safe whether or not the backend ever came up.
 */
#ifndef CWICK_Q4_GPU_H
#define CWICK_Q4_GPU_H

#include <stdint.h>
#include <stddef.h>

#include "q4.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Should this process put Qwen4 decode steps on the GPU? Reads
 * CWICK_Q4_GPU_STEP and requires a working Metal device. */
int q4_gpu_step_available(void);

/* Bind weights and caches and allocate the step's arena. 0 on failure, in
 * which case the model keeps the CPU path and nothing else changes. */
int q4_gpu_open(q4_model *m);
void q4_gpu_close(void);

/* One decode step for `id` at absolute position `pos`. Returns 1 when the GPU
 * produced `logits`, 0 when the caller must run the CPU path instead. */
int q4_gpu_step(q4_model *m, int32_t id, int64_t pos, float *logits);

/* Did the last step run on the GPU and match the CPU's readout closely enough
 * to keep? Only meaningful with CWICK_Q4_GPU_CHECK=1; see q4_gpu.c. */
int q4_gpu_last_ok(void);

#ifdef __cplusplus
}
#endif

#endif /* CWICK_Q4_GPU_H */
