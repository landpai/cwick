/* q35_gpu.h — one-position Metal forward for the Qwen3.5 checkpoint.
 *
 * Optional and best-effort: q35_model_forward falls back to the CPU path when
 * q35_gpu_step() declines, and q35_gpu_close() is safe whether or not the
 * backend ever came up. See q35_gpu.c for what it is for and why it is shaped
 * the way it is.
 */
#ifndef CWICK_Q35_GPU_H
#define CWICK_Q35_GPU_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct q35_model;

/* Verified positions per step. A speculative step forwards k consecutive
 * positions through one weight pass, so this is the widest verify batch the
 * scratch buffers are sized for. */
#define Q35_GK 8

/* Copies of the recurrent state the model holds, one per row of a verify plus
 * the live one. A k-row step runs row r into slot r+1 from slot r, so the
 * state that belongs to "the first j rows were kept" is still there afterwards
 * -- rewinding a DeltaNet is not possible, and re-running the rows to rebuild
 * it would cost a whole weight pass. Slot 0 is always the live state: the CPU
 * path, the prefix cache and the k-row step's first row all use it. */
#define Q35_STATE_SLOTS (Q35_GK + 1)

/* Should the GPU take decode steps for this process? Reads CWICK_Q35_GPU and
 * requires a working Metal device. */
int q35_gpu_available(void);

/* Bind weights and caches, allocate device scratch. 0 on failure, in which
 * case the model keeps the CPU path and nothing else changes. */
int q35_gpu_open(struct q35_model *m);
void q35_gpu_close(void);

/* One decode step for `id` at absolute position `pos`. Returns 1 when the GPU
 * produced `logits`, 0 when the caller must run the CPU path instead. */
int q35_gpu_step(struct q35_model *m, int32_t id, int64_t pos, float *logits);

/* `n` consecutive positions from `ids`, one weight pass, logits written to
 * logits[0 .. n * vocab_size). The rows are verified in order, so the KV
 * cache, the DeltaNet state and the convolution window advance exactly as n
 * single steps would -- the only thing shared is the weight read. Returns 1 on
 * success, 0 when the GPU declines the shape, -1 on a device failure. */
int q35_gpu_step_n(struct q35_model *m, const int32_t *ids, int64_t pos,
                   int n, float *logits);

/* Can a k-row step be encoded at all (a pipeline state for this k)? */
int q35_gpu_supports_n(int n);

/* After a k-row step, keep the state as of row `j` (0 <= j < k): row j's copy
 * becomes the live slot 0, and every slot above it is left for the next pass
 * to overwrite. Returns 1 on success, 0 when there was no such slot. */
int q35_gpu_commit_rows(int j);

/* The Metal runtime the step is encoded into. q4_gpu.m appends its own
 * kernels to the same command buffer rather than opening a second one: the
 * whole point of the single-buffer step is that a decode pays one
 * commit+wait, and two encoders would pay two. Both return NULL when the
 * backend is down, and the encoder is NULL whenever no begin() is open. */
void    *q35m_device(void);
void    *q35m_encoder(void);

/* ---- the C-side Metal runtime (q35_gpu.m) -------------------------- *
 * Used by q35_gpu.c's schedule, by q4_gpu.c, and by any backend that wants
 * the single-row BF16 GEMV without its own shader. q35m_init returns 1 when
 * it brought the runtime up, 0 when it was already up or no device exists;
 * q35m_max_buffer()>0 is the cheap "is it usable" test. */
int      q35m_init(void);
void     q35m_shutdown(void);
uint64_t q35m_max_buffer(void);
void    *q35m_alloc(size_t bytes, int shared, void **host);
void     q35m_free(void *h);
int      q35m_resolve(const void *p, size_t len, void **buf, size_t *off);
int      q35m_begin(void);
int      q35m_flush(void);
int      q35m_flush_async(void);
int      q35m_sync(void);
void     q35m_abort(void);
int      q35m_gemv(void *W, size_t woff, uint32_t k, uint32_t cols,
                   void *X, size_t xoff, void *O, size_t ooff);
int q35m_embed(void *E, size_t eoff, void *X, size_t xoff, uint32_t dim,
               uint32_t tok);

/* Diagnostic: a buffer-scope barrier before every dispatch, gated on
 * CWICK_Q4_GPU_BARRIER. The schedule assumes back-to-back dispatches in one
 * encoder are ordered by construction; this turns that assumption into
 * something measurable by making every dependency explicit. It costs a
 * pipeline drain per kernel, so it is a probe, not a setting. */
void q35m_barrier_auto(void);

/* End the encoder and open a new one on the same command buffer: a cheap
 * serialisation point at a true hazard, without a second commit. */
int q35m_reopen(void);

/* How many Metal buffer objects this runtime currently owns. A step that
 * binds its whole weight set needs to keep this well under Metal's
 * per-command-buffer resource budget (a step that crosses it fails at commit
 * with kIOGPUCommandBufferCallbackErrorOutOfMemory), so the count is worth
 * printing when a schedule grows. */
int q35m_keep_count(void);

/* The CPU-visible base of a buffer resolve() handed out. Used by the golden
 * comparison in q4_gpu.c: a kernel argument can be the right buffer at the
 * wrong offset, and only reading the bytes back says which. */
const void *q35m_contents(void *buf);
int q35m_buf_write(void *buf, size_t off, const void *p, size_t len);

/* Adopt a read-only range for a kernel: zero-copy above CWICK_MTL_COPY_KIB
 * (default 64 KiB), a private copy below it. Small no-copy views over the
 * checkpoint mapping lose their pages after the first command buffer that
 * reads them on this macOS, so everything small goes by value. Only ever use
 * this for memory the GPU will not write: a copy does not propagate back. */
int q35m_bind_copy(const void *p, size_t len, void **buf, size_t *off);

/* ---- Muse-Glimmer single-row decode kernels ------------------------ *
 * Compiled lazily from cwick_mg_shader_source() into a second pipeline table
 * on the same q35m runtime. q35m_mg_init() returns 1 when the pipeline states
 * are ready; the encode calls below return 0 when no q35m_begin() is open or
 * the kernels are not initialised. All take buffer handles plus byte offsets,
 * matching the q35m_* family. */
int q35m_mg_init(void);
int q35m_mg_gemv(void *W, size_t woff, uint32_t k, uint32_t cols,
                 void *X, size_t xoff, void *O, size_t ooff);
int q35m_mg_norm(void *X, size_t xoff, void *W, size_t woff,
                 void *O, size_t ooff, uint32_t n, float eps, uint32_t has_w);
int q35m_mg_cnorm_res(void *Src, size_t soff, void *W, size_t woff,
                      void *X, size_t xoff, uint32_t n, float eps);
int q35m_mg_qk(void *Q, size_t qoff, void *K, size_t koff, void *Cos,
               size_t coff, void *Sin, size_t soff, uint32_t nq, uint32_t nkv,
               uint32_t hd, float eps, float qscale, uint32_t rope);
int q35m_mg_kv_store(void *K, size_t koff, void *V, size_t voff,
                     void *Kc, size_t kcoff, void *Vc, size_t vcoff,
                     uint32_t kvrow, uint32_t cap, uint32_t pos, uint32_t hd);
int q35m_mg_scores(void *Q, size_t qoff, void *Kc, size_t kcoff, void *S,
                   size_t soff, uint32_t heads, uint32_t hd, uint32_t cap,
                   uint32_t keys, uint32_t kstart, uint32_t group, float scale);
int q35m_mg_softmax(void *S, size_t soff, uint32_t heads, uint32_t keys);
int q35m_mg_av(void *S, size_t soff, void *Vc, size_t vcoff, void *Part,
               size_t poff, uint32_t heads, uint32_t hd, uint32_t cap,
               uint32_t keys, uint32_t kstart, uint32_t group, uint32_t chunk,
               uint32_t nchunks);
int q35m_mg_combine_gate(void *Part, size_t poff, void *Gate, size_t goff,
                         void *Out, size_t ooff, uint32_t nchunks,
                         uint32_t heads, uint32_t hd);
int q35m_mg_silu_mul(void *G, size_t goff, void *U, size_t uoff, uint32_t n);
int q35m_mg_softcap(void *L, size_t loff, uint32_t n, float mult, float cap);

/* Distinct no-copy wraps handed out so far. A number that keeps growing while
 * the model is loaded means the wrap cache is missing and the same pages are
 * being wrapped more than once, which breaks ordering inside a command
 * buffer -- see the note on the cache. */
int q35m_wrap_count(void);

#ifdef __cplusplus
}
#endif

#endif /* CWICK_Q35_GPU_H */
