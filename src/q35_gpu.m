// q35_gpu.m — ObjC quarantine for the Qwen3.5 full-step Metal forward.
//
// Everything above this file is plain C: q35_gpu.c owns the layer schedule
// (which projection feeds which, what gets normalised, where the recurrence
// sits) and this unit owns only the things that need the Metal runtime —
// device, library, pipeline states, buffer objects, and the encode calls.
//
// The one idea that makes this worth existing: a decode step is encoded into a
// *single* command buffer with a *serial* compute encoder, so the GPU walks the
// whole 32-layer chain without a single round trip to the host. Measured on
// this machine, a round trip costs ~928 us and a step needs ~128 of them if
// each projection is submitted on its own — which is why the per-projection
// GPU path (metal_objc.m's BF16 batch) tops out at 1.27x. Here there is one
// commit and one wait for the entire step.
//
// That is also why the encoder must NOT be the concurrent kind used by the
// expert batch: those dispatches are independent by construction, whereas here
// every kernel reads what the previous one wrote.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>


#include "cwick.h"
#include "log.h"
#include "q35_gpu.h"

extern const char *cwick_q35_shader_source(void);
extern const char *cwick_mg_shader_source(void);
extern const char *cwick_q35_gemv_n_source(int n);
extern int cwick_q35_gemv_n_rows(int n);
extern int cwick_q35_gemv_n_rw(int n);

/* Pipeline states, in the order they are declared in q35_shader.c. */
enum {
    P_GEMV, P_RMSNORM, P_ADD, P_EMBED, P_CONV, P_L2NORM, P_GDN_GATES, P_GDN,
    P_QK, P_KVSTORE, P_SCORES, P_SOFTMAX, P_AV, P_AVC, P_GATE, P_SILUMUL,
    P_GEMV_ROWS, P_EMBED_ID, P_ARGMAX,
    P_RMSNORM_ROWS, P_ADD_ROWS, P_SILUMUL_ROWS, P_L2NORM_ROWS, P_GDNGATES_ROWS,
    P_N
};
static const char *const P_NAME[P_N] = {
    "q35_gemv", "q35_rmsnorm", "q35_add", "q35_embed", "q35_conv_silu",
    "q35_l2norm", "q35_gdn_gates", "q35_gdn", "q35_qk_norm_rope",
    "q35_kv_store", "q35_attn_scores", "q35_attn_softmax", "q35_attn_av",
    "q35_attn_combine", "q35_attn_gate", "q35_silu_mul",
    "q35_gemv_rows", "q35_embed_id", "q35_argmax",
    "q35_rmsnorm_rows", "q35_add_rows", "q35_silu_mul_rows",
    "q35_l2norm_rows", "q35_gdn_gates_rows",
};

/* Argument layouts. These are the structs the shader declares, and the two
 * sides have to agree byte for byte — hence the explicit padding instead of
 * letting each compiler choose. */
typedef struct { uint32_t k, cols, rows_per_tg, pad; } a_gemv;
typedef struct { uint32_t n; float eps; uint32_t add_one, pad; } a_norm;
typedef struct { uint32_t k, cols, n, sx, so, pad0, pad1, pad2; } a_gemvn;
typedef struct { uint32_t dim, id; } a_embed;
typedef struct { uint32_t qkv, taps, pad0, pad1; } a_conv;
typedef struct { uint32_t nheads, qheads; float eps, qscale; } a_l2;
typedef struct { uint32_t nkv, hd, kv, keys, group; float scale; uint32_t pad0, pad1; } a_score;
typedef struct { uint32_t hd, kv, keys, chunk, nchunks, group, heads, pad0; } a_av;
typedef struct { uint32_t nchunks, heads, hd, pad; } a_avc;
typedef struct { uint32_t nh, hd; } a_gate;
typedef struct { uint32_t nq, hd, rotary; float eps; } a_qk;
typedef struct { uint32_t hk, hv, key_dim, val_dim; } a_gdn;
typedef struct { uint32_t n; float eps; uint32_t add_one, sx, so; } a_norm_rows;
typedef struct { uint32_t n, sx, sy, pad; } a_pair;
typedef struct { uint32_t nheads, qheads; float eps, qscale; uint32_t sx; } a_l2_rows;
typedef struct { uint32_t nh, sa, sb, sd, sbe; } a_gate_rows;

static id<MTLDevice>               g_dev;
static id<MTLCommandQueue>         g_queue;
static id<MTLComputePipelineState> g_pso[P_N];
/* Muse-Glimmer's own kernels, compiled on demand into the same runtime. */
enum {
    PM_GEMV, PM_NORM, PM_CNORM_RES, PM_QK, PM_KV_STORE, PM_SCORES,
    PM_SOFTMAX, PM_AV, PM_COMBINE_GATE, PM_SILU_MUL, PM_SOFTCAP, PM_N
};
static const char *const PM_NAME[PM_N] = {
    "mg_gemv", "mg_norm", "mg_cnorm_res", "mg_qk", "mg_kv_store",
    "mg_scores", "mg_softmax", "mg_av", "mg_combine_gate", "mg_silu_mul",
    "mg_softcap",
};
static id<MTLComputePipelineState> g_mgpso[PM_N];
static int g_mg_ready;
/* The k-row GEMV is generated per k (N is a literal in the source), so its
 * pipeline states live in their own lazily-filled table. */
static id<MTLComputePipelineState> g_gemvn[(Q35_GK + 1) * 9];   /* [n][rw] */
/* Buffers handed to C. The array owns the retain; the pointers C holds are
 * unretained, which is safe because this array outlives them. */
static NSMutableArray              *g_keep;
/* Every model buffer, held resident on the queue.
 *
 * Metal decides which resources a command buffer needs when it is committed.
 * For a no-copy buffer over the checkpoint's file mapping that decision costs
 * a page-table walk of the whole range, and the driver only keeps the *current*
 * command buffer's set: land four command buffers per token and each one pays
 * for its own quarter, every token. Measured on Qwen4's 40-layer step that was
 * 1874 ms per token against 40 ms of kernel time. A residency set states the
 * answer once -- all 1100 buffers are resident, forever -- and the same step
 * drops to kernel time. See docs/DECISIONS.md, "residency set".
 *
 * nil when the OS is older than 15 or CWICK_MTL_NO_RESIDENCY is set. */
#if defined(__MAC_15_0)
static id<MTLResidencySet>          g_res
    __attribute__((availability(macos, introduced = 15.0)));
#endif /* __MAC_15_0 */
static int                          g_res_dirty;
static uint64_t                     g_res_min;
static size_t                       g_copy_max;
static int                          g_res_on;
static id<MTLCommandBuffer>         g_cb;
static id<MTLComputeCommandEncoder> g_enc;
static int                          g_ready;
static uint64_t                     g_maxtime;

/* Command buffers that are committed but not yet waited on.
 *
 * The step used to be commit-then-wait at every split boundary, so the CPU
 * encoded nothing while the GPU ran: a 2048-byte-visible measurement of the
 * 40-layer step put 34.8 ms in the GPU and 16.5 ms in encode, and the two were
 * strictly serial. They do not have to be -- a queue runs its command buffers
 * in submission order, so encoding the next one while the previous one is
 * still executing cannot reorder anything the GPU sees. The only thing the
 * early wait bought was completion of the probe dumps, which need the result
 * on the host; those call q35m_flush() (wait) and everything else calls
 * q35m_flush_async().
 *
 * Fixed size on purpose, and never realloc'd: an ARC-managed id inside a
 * realloc'd array is the construct that cost this file a SIGSEGV at -O2 (see
 * the note on q35m_wrap). A static array of 8 is compiled as plain stores. */
#define Q35M_INFLIGHT 8
static id<MTLCommandBuffer>         g_ifl[Q35M_INFLIGHT];
static int                          g_nifl;

/* Page-aligned wraps, keyed by the range they cover.
 *
 * Every resolve used to call newBufferWithBytesNoCopy afresh, so two resolves
 * of the same memory produced two buffer objects over the same pages. A write
 * through one is not visible to a read through the other inside a single
 * command buffer -- a buffer-scope memoryBarrier, an MTLFence and an encoder
 * boundary all left the stale value in place and only a commit+wait cleared
 * it -- because Metal orders accesses to a buffer object, not to bytes. That
 * is what made two layers per command buffer read the residual bank as it was
 * one layer earlier. Caching makes "same bytes" mean "same object".
 *
 * It also removes the per-resolve allocation, which was the bulk of the
 * per-step time: with the kernels themselves measuring 0.1 ms, a 40-layer step
 * spent 33 ms creating and retiring thousands of wraps. */
/* The cached handle is a borrowed (unretained) pointer on purpose.
 *
 * It used to be an `id<MTLBuffer>`, which made ARC emit objc_storeStrong into
 * this array -- and this array is grown with realloc, so every element's
 * ownership moved as a byte copy. That is exactly the construct the compiler
 * is allowed to reason about unsafely, and at -O2 it did: the process died in
 * objc_release inside q35m_resolve, with an object pointer that held ASCII
 * text, on the first decode step. Ownership lives in g_keep (an NSMutableArray
 * that holds every buffer for the life of the process), so the cache only has
 * to remember *which* object, and a void* does that without asking ARC to
 * manage memory inside a realloc'd block. */
typedef struct {
    uintptr_t     base;
    size_t        len;
    void         *b;
} q35m_wrap;
static q35m_wrap *g_wrap;
static int        g_nwrap, g_capwrap;

static void q35m_hold(id<MTLBuffer> b);

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------------ */
/* lifecycle                                                           */
/* ------------------------------------------------------------------ */

static inline double cwick_q35_cb_start(id<MTLCommandBuffer> cb) {
#if defined(__aarch64__)
    return cb.GPUStartTime;
#else
    (void)cb; return 0.0;
#endif
}
static inline double cwick_q35_cb_end(id<MTLCommandBuffer> cb) {
#if defined(__aarch64__)
    return cb.GPUEndTime;
#else
    (void)cb; return 0.0;
#endif
}

int q35m_init(void) {
    if (g_ready) return 0;
    g_dev = MTLCreateSystemDefaultDevice();
    if (!g_dev) {
        CWICK_INFO("q35gpu", "no Metal device; the CPU path stays in charge");
        return 0;
    }
    g_queue = [g_dev newCommandQueue];
    if (!g_queue) return 0;
    g_keep = [NSMutableArray arrayWithCapacity:512];
    /* Opt out with CWICK_MTL_NO_RESIDENCY=1 to re-measure the cost this
     * removes: without it the step still works, just an order of magnitude
     * slower as soon as it is split across command buffers. */
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) {
        if (!getenv("CWICK_MTL_NO_RESIDENCY")) {
            MTLResidencySetDescriptor *rd =
                [[MTLResidencySetDescriptor alloc] init];
            rd.initialCapacity = 2048;
            NSError *rerr = nil;
            g_res = [g_dev newResidencySetWithDescriptor:rd error:&rerr];
            /* Only allocations at least this large go in. The set costs a slot in
             * every command buffer's resource list, and past ~800 of those the
             * driver refuses the commit outright ("Insufficient Memory"), so the
             * set holds the multi-hundred-MiB expert windows that actually cause
             * the churn and leaves the small tensors on the per-commit path.
             *
             * The threshold is not an optimisation, it is a correctness boundary.
             * Listing a 32 KiB no-copy window over heap memory makes the driver
             * take ownership of those pages, and on this macOS a layer-0 GDN
             * dispatch then reads back 32 KiB of zeros where layer 1's attention
             * norm used to be (CWICK_Q4_GPU_WCHECK + CWICK_Q4_GPU_PAGEPROBE pin it
             * to layer 1's hc_attn_norm). Every multi-megabyte allocation is a
             * file mapping or a state buffer, none of which is touched by that. */
            g_res_min = 1u << 20;
            if (getenv("CWICK_MTL_RES_MIN_MIB"))
                g_res_min = (uint64_t)atoll(getenv("CWICK_MTL_RES_MIN_MIB")) << 20;
            /* Tensors below this size are copied into a buffer of our own instead
             * of being adopted with newBufferWithBytesNoCopy. The threshold is a
             * correctness boundary for the same reason the residency floor is: a
             * no-copy view hands the driver the pages behind the view, and a 32 KiB
             * one over the checkpoint mapping reads back as 32 KiB of zeros from
             * the second command buffer that touches it onward. Excluding those
             * views from the resident set was not enough -- the zeros still arrive
             * (CWICK_Q4_GPU_MIXTRACE, "norm host 0.000000"). A copy costs 4 MiB for
             * the whole model and takes the mapping off the GPU's resource list. */
            g_copy_max = 64u << 10;
            if (getenv("CWICK_MTL_COPY_KIB"))
                g_copy_max = (size_t)atoll(getenv("CWICK_MTL_COPY_KIB")) << 10;
            if (!g_res)
                CWICK_INFO("q35gpu", "no residency set: %s",
                           rerr ? rerr.localizedDescription.UTF8String : "?");
        }
    }
#endif /* __MAC_15_0 */

    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:cwick_q35_shader_source()];
    double t0 = now_s();
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        CWICK_INFO("q35gpu", "shader compile failed: %s",
                   err ? err.localizedDescription.UTF8String : "(no error)");
        return 0;
    }
    for (int i = 0; i < P_N; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:
                                  [NSString stringWithUTF8String:P_NAME[i]]];
        if (!fn) {
            CWICK_INFO("q35gpu", "kernel %s is missing from the library",
                       P_NAME[i]);
            return 0;
        }
        g_pso[i] = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_pso[i]) {
            CWICK_INFO("q35gpu", "pipeline %s failed: %s", P_NAME[i],
                       err ? err.localizedDescription.UTF8String : "(no error)");
            return 0;
        }
    }
    g_maxtime = (uint64_t)g_dev.maxBufferLength;
    g_ready = 1;
    int res_on = 0;
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) res_on = g_res != nil;
#endif /* __MAC_15_0 */
    CWICK_INFO("q35gpu", "%s up: %d kernels in %.0f ms, max buffer %.2f GiB, residency set %s",
               g_dev.name.UTF8String, P_N, (now_s() - t0) * 1e3,
               (double)g_maxtime / 1073741824.0, res_on ? "on" : "off");
    return 1;
}

void q35m_shutdown(void) {
    /* The no-copy wraps point into the caller's mapping; once that mapping
     * goes away the cache must not hand them out again. */
    free(g_wrap);
    g_wrap = NULL;
    g_nwrap = 0;
    g_capwrap = 0;
    g_enc = nil; g_cb = nil;
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *))
        if (g_res) { [g_queue removeResidencySet:g_res]; g_res = nil; }
#endif /* __MAC_15_0 */
    g_keep = nil;
    for (int i = 0; i < P_N; i++) g_pso[i] = nil;
    for (int i = 0; i < PM_N; i++) g_mgpso[i] = nil;
    g_mg_ready = 0;
    for (int i = 0; i < (Q35_GK + 1) * 9; i++) g_gemvn[i] = nil;
    g_queue = nil; g_dev = nil;
    g_ready = 0;
}

uint64_t q35m_max_buffer(void) { return g_maxtime; }

/* Bridges for a second kernel family living in another compilation unit:
 * see q35_gpu.h. Unretained on purpose -- the objects are owned by this
 * file's globals, which outlive any step. */
void *q35m_device(void) { return (__bridge void *)g_dev; }
void *q35m_encoder(void) { return (__bridge void *)g_enc; }

/* A device-private or shared buffer for scratch. Returns an unretained handle
 * and, for a shared buffer, the host pointer the caller can write through. */
void *q35m_alloc(size_t bytes, int shared, void **host) {
    if (!g_ready || bytes == 0) return NULL;
    MTLResourceOptions opt = shared ? MTLResourceStorageModeShared
                                    : MTLResourceStorageModePrivate;
    id<MTLBuffer> b = [g_dev newBufferWithLength:bytes options:opt];
    if (!b) return NULL;
    [g_keep addObject:b];
    q35m_hold(b);
    if (host) *host = shared ? b.contents : NULL;
    return (__bridge void *)b;
}

void q35m_free(void *h) {
    if (!h || !g_keep) return;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)h;
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *))
        if (g_res) { [g_res removeAllocation:b]; g_res_dirty = 1; }
#endif /* __MAC_15_0 */
    [g_keep removeObjectIdenticalTo:b];
}

/* Add a buffer to the resident set. The set's own commit is deferred to the
 * next q35m_begin: allocations happen in batches while a checkpoint loads, and
 * one apply for the whole batch is both faster and the only thing the queue
 * needs to see before the first command buffer references them. */
static void q35m_hold(id<MTLBuffer> b) {
    if (!b) return;
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) {
        if (!g_res) return;
        if (g_res_min && (uint64_t)b.length < g_res_min) return;
        [g_res addAllocation:b];
        g_res_dirty = 1;
    }
#endif /* __MAC_15_0 */
}

/* Adopt a range of the mapped checkpoint as a no-copy buffer.
 *
 * The pages are already resident (q35_model_open faults the whole checkpoint
 * in), but a no-copy buffer requires them to be *mapped into the GPU's page
 * table*, which they only are once something touches them. One volatile read
 * per page is the documented way to guarantee that; skipping it showed up as a
 * rare SIGSEGV inside the kernel rather than a clean error.
 *
 * One buffer per tensor, deliberately. A larger view -- one per VM region, so
 * that a 40-layer schedule binds 15 buffers instead of a thousand -- was tried
 * and reverted: the driver's residency for a no-copy buffer over a multi-GiB
 * mapping costs far more than the object it saves. Measured here, that build
 * went from 1300 buffers to 72, and from "the step runs at all" to 340 ms per
 * token, a SIGKILL under memory pressure and a corrupted command buffer at
 * completion. The resource count is dealt with in the schedule instead: see
 * q4_gpu_step, which lands the step every few layers so that no single command
 * buffer holds more than the driver accepts. */
int q35m_keep_count(void) { return g_keep ? (int)g_keep.count : 0; }

/* q35m_resolve hands back the buffer object, not its contents, because that is
 * what the encoders want. A reader that wants to check what a kernel will
 * actually see has to dereference it -- and in C there is no way to do that
 * except here. */
const void *q35m_contents(void *buf) {
    if (!buf) return NULL;
    return [(__bridge id<MTLBuffer>)buf contents];
}

/* Re-write a bound tensor from its host copy. The debug RMS trace showed a
 * layer's attention-norm buffer holding the right weights in step 0 and all
 * zeros from step 1 on, while the host tensor stayed correct -- the GPU view
 * and the model disagree. Refreshing before use is the A/B that separates a
 * lost GPU view from any arithmetic difference between the two paths. */
int q35m_buf_write(void *buf, size_t off, const void *p, size_t len) {
    if (!buf || !p || !len) return 0;
    memcpy((uint8_t *)[(__bridge id<MTLBuffer>)buf contents] + off, p, len);
    return 1;
}

int q35m_wrap_count(void) { return g_nwrap; }

static void *q35m_wrap_find(uintptr_t base, size_t len) {
    for (int i = 0; i < g_nwrap; i++)
        if (g_wrap[i].base == base && g_wrap[i].len == len) return g_wrap[i].b;
    return NULL;
}

static void q35m_wrap_add(uintptr_t base, size_t len, void *b) {
    if (g_nwrap == g_capwrap) {
        int cap = g_capwrap ? g_capwrap * 2 : 512;
        q35m_wrap *n = realloc(g_wrap, (size_t)cap * sizeof(*n));
        if (!n) return;
        g_wrap = n;
        g_capwrap = cap;
    }
    g_wrap[g_nwrap].base = base;
    g_wrap[g_nwrap].len = len;
    g_wrap[g_nwrap].b = b;
    g_nwrap++;
}

int q35m_resolve(const void *p, size_t len, void **buf, size_t *off) {
    if (!g_ready || !p || !len) return 0;
    const uintptr_t page = 4096u;
    uintptr_t raw = (uintptr_t)p;
    uintptr_t base = raw & ~(page - 1u);
    size_t lead = (size_t)(raw - base);
    size_t need = ((len + lead + page - 1u) / page) * page;
    if ((uint64_t)need > g_maxtime) return 0;
    {
        volatile const unsigned char *vp = (volatile const unsigned char *)base;
        unsigned char sink = 0;
        for (size_t o = 0; o < need; o += page) sink |= vp[o];
        (void)sink;
    }
    void *hit = q35m_wrap_find(base, need);
    if (hit) {
        *buf = hit;
        *off = lead;
        return 1;
    }
    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)base
                                 length:need
                                options:MTLResourceStorageModeShared
                            deallocator:nil];
    if (!b) return 0;
    [g_keep addObject:b];
    q35m_hold(b);
    q35m_wrap_add(base, need, (__bridge void *)b);
    *buf = (__bridge void *)b;
    *off = lead;
    return 1;
}

/* Adopt a small read-only tensor by value rather than by reference.
 *
 * The zero-copy path above is the right shape for a weight matrix -- it costs
 * nothing and the pages are already warm -- and the wrong shape for the small
 * tensors that sit at the end of it. See the note where g_copy_max is set: a
 * 32 KiB wrap over the checkpoint mapping is correct for the first command
 * buffer that reads it and reads back as zeros afterwards, and both views (the
 * tensor and the buffer over it) show the same zeros, so the pages really are
 * lost rather than merely stale. 40 layers of norms and conv taps are about
 * 4 MiB; copying them once at open time takes the whole class of failure out
 * of the schedule and costs less than one expert window. */
int q35m_bind_copy(const void *p, size_t len, void **buf, size_t *off) {
    if (!g_ready || !p || !len) return 0;
    if (g_copy_max == 0 || len > g_copy_max) return q35m_resolve(p, len, buf, off);
    id<MTLBuffer> b = [g_dev newBufferWithLength:len
                                        options:MTLResourceStorageModeShared];
    if (!b) return 0;
    memcpy([b contents], p, len);
    [g_keep addObject:b];
    q35m_hold(b);
    *buf = (__bridge void *)b;
    *off = 0;
    return 1;
}

/* ------------------------------------------------------------------ */
/* encoder                                                             */
/* ------------------------------------------------------------------ */

int q35m_begin(void) {
    if (!g_ready || g_enc) return 0;
#if defined(__MAC_15_0)
    if (@available(macOS 15.0, *)) {
        if (g_res_dirty) {
            g_res_dirty = 0;
            [g_res commit];
            if (!getenv("CWICK_MTL_RES_NOREQ")) [g_res requestResidency];
            CWICK_INFO("q35gpu", "residency set: %lu allocations, %.1f GiB",
                       (unsigned long)g_res.allocationCount,
                       (double)g_res.allocatedSize / 1073741824.0);
            /* Attach only after the set has contents: an empty set that later
             * grows is legal, but attaching first and committing residency under
             * an active queue is what the driver refused here. */
            if (!g_res_on) { [g_queue addResidencySet:g_res]; g_res_on = 1; }
        }
    }
#endif /* __MAC_15_0 */
    g_cb = [g_queue commandBuffer];
    if (!g_cb) return 0;
    /* Serial on purpose: see the file header. */
    g_enc = [g_cb computeCommandEncoder];
    return g_enc ? 1 : 0;
}

/* Wait for the oldest committed command buffer and retire it.
 *
 * One queue, submitted in order, completed in order: reaping the head is
 * enough to make room for the next commit, and any buffer still in the ring
 * is guaranteed to be no further along than the one after it. */
static int q35m_reap_one(void) {
    if (g_nifl <= 0) return 1;
    id<MTLCommandBuffer> cb = g_ifl[0];
    for (int i = 1; i < g_nifl; i++) g_ifl[i - 1] = g_ifl[i];
    g_ifl[--g_nifl] = nil;
    int timed = getenv("CWICK_METAL_TIME") != NULL;
    double t1 = timed ? now_s() : 0.0;
    [cb waitUntilCompleted];
    double t2 = timed ? now_s() : 0.0;
    int ok = (cb.status == MTLCommandBufferStatusCompleted && !cb.error);
    if (timed) {
        /* `wait` is the host's block, `gpu` the buffer's own execution span.
         * With several buffers in flight the wait covers whatever was still
         * running, so compare the per-step totals, not a single line.
         * kernelStart/EndTime are *not* printed: this driver reports them
         * outside the buffer's own [GPUStart, GPUEnd] window (negative lead),
         * so any conclusion drawn from their difference is an artifact. */
        fprintf(stderr, "Tq wait=%.1fus gpu=%.1fus nifl=%d %s\n",
                (t2 - t1) * 1e6,
                (cwick_q35_cb_end(cb) - cwick_q35_cb_start(cb)) * 1e6, g_nifl,
                ok ? "" : "FAILED");
    }
    if (!ok && cb.error)
        CWICK_INFO("q35gpu", "step failed: %s",
                   cb.error.localizedDescription.UTF8String);
    return ok;
}

/* End the encoder and submit, without blocking on the GPU. The caller either
 * has no dependency on the result yet (the common case between layers) or
 * calls q35m_flush() instead. */
int q35m_flush_async(void) {
    if (!g_enc) return 0;
    [g_enc endEncoding];
    g_enc = nil;
    if (g_nifl == Q35M_INFLIGHT && !q35m_reap_one()) { g_cb = nil; return 0; }
    [g_cb commit];
    g_ifl[g_nifl++] = g_cb;
    g_cb = nil;
    return 1;
}

/* Block until every committed buffer has completed. */
int q35m_sync(void) {
    int ok = 1;
    while (g_nifl > 0) if (!q35m_reap_one()) ok = 0;
    return ok;
}

/* Submit and wait: what any caller that reads the result on the host wants. */
int q35m_flush(void) {
    if (!g_enc) return g_nifl ? q35m_sync() : 0;
    if (!q35m_flush_async()) return 0;
    return q35m_sync();
}

void q35m_abort(void) {
    if (g_enc) [g_enc endEncoding];
    g_enc = nil;
    if (g_cb) [g_cb commit];   /* no wait: the state is unrecoverable anyway */
    g_cb = nil;
    /* Whatever is in flight stays in flight; the process is on its way out of
     * this request, and waiting here would only add its latency to a failure. */
    g_nifl = 0;
}

/* ------------------------------------------------------------------ */
/* dispatch helpers                                                    */
/* ------------------------------------------------------------------ */

#define ENC(i) id<MTLComputeCommandEncoder> e = g_enc; \
               if (!e) return 0; q35m_barrier_auto(); \
               [e setComputePipelineState:g_pso[i]]

int q35m_gemv(void *W, size_t woff, uint32_t k, uint32_t cols,
              void *X, size_t xoff, void *O, size_t ooff) {
    if (!g_enc || !W || !X || !O) return 0;
    ENC(P_GEMV);
    a_gemv a = { k, cols, 8u, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)W offset:woff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:ooff atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, (cols + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

/* The k-row GEMV. The source is generated per k because N is a literal there,
 * which keeps the accumulator loop straight-line; the pipeline state is built
 * on first use and kept for the life of the process. */
static id<MTLComputePipelineState> gemvn_pso(uint32_t n) {
    if (!g_ready || n < 1u || n > (uint32_t)Q35_GK) return nil;
    const uint32_t rw = (uint32_t)cwick_q35_gemv_n_rw((int)n);
    const unsigned slot = n * 9u + rw;
    if (g_gemvn[slot]) return g_gemvn[slot];
    const char *src = cwick_q35_gemv_n_source((int)n);
    if (!src) return nil;
    NSError *err = nil;
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:[NSString stringWithUTF8String:src]
                                             options:nil error:&err];
    if (!lib) {
        CWICK_INFO("q35gpu", "k=%u GEMV compile failed: %s", n,
                   err ? err.localizedDescription.UTF8String : "(no error)");
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"q35_gemv_n"];
    id<MTLComputePipelineState> pso =
        fn ? [g_dev newComputePipelineStateWithFunction:fn error:&err] : nil;
    if (!pso) {
        CWICK_INFO("q35gpu", "k=%u GEMV pipeline failed: %s", n,
                   err ? err.localizedDescription.UTF8String : "(no error)");
        return nil;
    }
    g_gemvn[slot] = pso;
    return pso;
}

int q35m_gemv_n_prepare(uint32_t n) { return gemvn_pso(n) != nil; }

/* A buffer-scope barrier between two dispatches that touch the same buffer in
 * the same encoder. A serial encoder is supposed to make its dispatches
 * ordered by construction; the k-row path found a case where the second read
 * of a recurrence state saw the first dispatch's *input*, so the ordering is
 * made explicit here rather than assumed. */
int q35m_barrier(void) {
    if (!g_enc) return 0;
    [g_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    return 1;
}

/* End the current encoder and open a new one on the *same* command buffer.
 *
 * This exists because of a measured difference between landing a command
 * buffer and merely reopening the encoder. With every layer in one command
 * buffer, a layer's conv window came out holding a vector that was neither its
 * own projection nor any other layer's -- yet ending the buffer and starting a
 * new one at the same point fixed it, and a buffer-scope memory barrier did
 * not. So the ordering anomaly here is not memory visibility inside an
 * encoder; it is the encoder itself, and an encoder boundary is what clears
 * it without paying a second commit. */
int q35m_reopen(void) {
    if (!g_enc || !g_cb) return 0;
    [g_enc endEncoding];
    g_enc = [g_cb computeCommandEncoder];
    return g_enc ? 1 : 0;
}

/* See q35_gpu.h. Cached so the per-dispatch path does not call getenv. */
void q35m_barrier_auto(void) {
    static int on = -1;
    if (on < 0) {
        on = 0;
        if (getenv("CWICK_Q4_GPU_BARRIER")) on = 1;
        else if (getenv("CWICK_Q4_GPU_FENCE")) on = 2;
    }
    if (!on || !g_enc) return;
    if (on == 1) { [g_enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; return; }
    /* A resource fence is the stronger, explicit form. update-then-wait on the
     * same fence is a full serialisation point for the encoder. */
    static id<MTLFence> f;
    if (!f) f = [g_dev newFence];
    if (!f) return;
    [g_enc updateFence:f];
    [g_enc waitForFence:f];
}

int q35m_gemv_n(void *W, size_t woff, uint32_t k, uint32_t cols,
                void *X, size_t xoff, void *O, size_t ooff, uint32_t n,
                uint32_t sx, uint32_t so) {
    if (!g_enc || !W || !X || !O) return 0;
    id<MTLComputePipelineState> pso = gemvn_pso(n);
    if (!pso) return 0;
    id<MTLComputeCommandEncoder> e = g_enc;
    [e setComputePipelineState:pso];
    /* sx / so are element strides: a scratch buffer is wider than any single
     * projection's output (mix holds both the linear qkv and the attention q),
     * so the row spacing has to travel with the dispatch. */
    a_gemvn a = { k, cols, n, sx, so, 0u, 0u, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)W offset:woff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:ooff atIndex:3];
    /* Output rows per threadgroup come from the same function that generated
     * the body (RW * RP), and so does the thread count: RW simdgroups of 32. */
    const NSUInteger rw = (NSUInteger)cwick_q35_gemv_n_rows((int)n);
    const NSUInteger sgs = (NSUInteger)cwick_q35_gemv_n_rw((int)n);
    [e dispatchThreadgroups:MTLSizeMake(1, (cols + rw - 1) / rw, 1)
        threadsPerThreadgroup:MTLSizeMake(32u * sgs, 1, 1)];
    return 1;
}

/* The vocabulary projection restricted to a candidate list. Same dispatch
 * geometry as q35m_gemv, because the kernel is the same sum over a row -- it
 * only reads the row's index instead of computing it from the group id. */
int q35m_gemv_rows(void *W, size_t woff, uint32_t k, uint32_t cols,
                   void *Idx, size_t ioff, void *X, size_t xoff,
                   void *O, size_t ooff) {
    if (!g_enc || !W || !Idx || !X || !O) return 0;
    ENC(P_GEMV_ROWS);
    a_gemv a = { k, cols, 8u, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)W offset:woff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Idx offset:ioff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:ooff atIndex:4];
    [e dispatchThreadgroups:MTLSizeMake(1, (cols + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

/* Embedding of the token an earlier dispatch chose. */
int q35m_embed_id(void *E, size_t eoff, void *X, size_t xoff,
                  void *Id, size_t idoff, uint32_t dim) {
    if (!g_enc || !E || !X || !Id) return 0;
    ENC(P_EMBED_ID);
    [e setBuffer:(__bridge id<MTLBuffer>)E offset:eoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Id offset:idoff atIndex:2];
    [e setBytes:&dim length:sizeof(dim) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

/* out[0] = the candidate index whose score is highest. `idx` may be NULL, in
 * which case the score row is already position-major and the index is the
 * position. */
int q35m_argmax(void *S, size_t soff, void *Idx, size_t ioff,
                void *Out, size_t ooff, uint32_t n) {
    if (!g_enc || !S || !Out) return 0;
    ENC(P_ARGMAX);
    [e setBuffer:(__bridge id<MTLBuffer>)S offset:soff atIndex:0];
    if (Idx) [e setBuffer:(__bridge id<MTLBuffer>)Idx offset:ioff atIndex:1];
    else     [e setBuffer:nil offset:0 atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Out offset:ooff atIndex:2];
    [e setBytes:&n length:sizeof(n) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    return 1;
}

int q35m_rmsnorm(void *X, size_t xoff, void *W, size_t woff,
                 void *O, size_t ooff, uint32_t n, float eps, int add_one) {    if (!g_enc || !X || !W || !O) return 0;
    ENC(P_RMSNORM);
    a_norm a = { n, eps, add_one ? 1u : 0u, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)W offset:woff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:ooff atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_add(void *X, size_t xoff, void *Y, size_t yoff, uint32_t n) {
    if (!g_enc || !X || !Y) return 0;
    ENC(P_ADD);
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Y offset:yoff atIndex:1];
    [e setBytes:&n length:sizeof(n) atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_embed(void *E, size_t eoff, void *X, size_t xoff, uint32_t dim,
               uint32_t tok) {
    if (!g_enc || !E || !X) return 0;
    ENC(P_EMBED);
    a_embed a = { dim, tok };
    [e setBytes:&a length:sizeof(a) atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)E offset:eoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_conv_silu(void *Mix, size_t moff, void *Conv, size_t coff,
                   void *St, size_t soff, void *Stp, size_t stpoff, void *Y,
                   size_t yoff, uint32_t qkv, uint32_t taps) {
    if (!g_enc || !Mix || !Conv || !St || !Stp || !Y) return 0;
    ENC(P_CONV);
    a_conv a = { qkv, taps, 0u, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:4];
    [e setBuffer:(__bridge id<MTLBuffer>)Mix offset:moff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Conv offset:coff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)St offset:soff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Y offset:yoff atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Stp offset:stpoff atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake((qkv + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_l2norm(void *Y, size_t yoff, uint32_t nheads, uint32_t qheads,
                float eps, float qscale) {
    if (!g_enc || !Y) return 0;
    ENC(P_L2NORM);
    a_l2 a = { nheads, qheads, eps, qscale };
    [e setBytes:&a length:sizeof(a) atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Y offset:yoff atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(nheads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

int q35m_gdn_gates(void *A, size_t aoff, void *B, size_t boff, void *Alog,
                   size_t logoff, void *Dtb, size_t dtoff, void *Decay,
                   size_t decoff, void *Beta, size_t betoff, uint32_t nh) {
    if (!g_enc || !A || !B || !Alog || !Dtb || !Decay || !Beta) return 0;
    ENC(P_GDN_GATES);
    [e setBytes:&nh length:sizeof(nh) atIndex:6];
    [e setBuffer:(__bridge id<MTLBuffer>)A offset:aoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)B offset:boff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Alog offset:logoff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Dtb offset:dtoff atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Decay offset:decoff atIndex:4];
    [e setBuffer:(__bridge id<MTLBuffer>)Beta offset:betoff atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return 1;
}

int q35m_gdn(void *S, size_t soff, void *Sp, size_t spoff, void *Qkv,
             size_t qoff, void *Z, size_t zoff, void *Nw, size_t nwoff,
             void *Decay, size_t decoff, void *Beta, size_t betoff, void *Out,
             size_t ooff, uint32_t nh, uint32_t hk, uint32_t hv,
             uint32_t key_dim, uint32_t val_dim) {
    if (!g_enc || !S || !Sp || !Qkv || !Z || !Nw || !Out) return 0;
    ENC(P_GDN);
    a_gdn a = { hk, hv, key_dim, val_dim };
    [e setBytes:&a length:sizeof(a) atIndex:7];
    [e setBuffer:(__bridge id<MTLBuffer>)S offset:soff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Qkv offset:qoff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Z offset:zoff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Nw offset:nwoff atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Decay offset:decoff atIndex:4];
    [e setBuffer:(__bridge id<MTLBuffer>)Beta offset:betoff atIndex:5];
    [e setBuffer:(__bridge id<MTLBuffer>)Out offset:ooff atIndex:6];
    [e setBuffer:(__bridge id<MTLBuffer>)Sp offset:spoff atIndex:8];
    [e dispatchThreadgroups:MTLSizeMake(nh, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(hv, 1, 1)];
    return 1;
}

int q35m_qk(void *Qsrc, size_t qso, void *Ksrc, size_t kso, void *Qout,
            size_t qoo, void *Krow, size_t kro, void *Qnw, size_t qno,
            void *Knw, size_t kno, void *Cos, size_t co, void *Sin, size_t so,
            uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rotary, float eps) {
    if (!g_enc || !Qsrc || !Ksrc || !Qout || !Krow) return 0;
    ENC(P_QK);
    a_qk a = { nq, hd, rotary, eps };
    [e setBytes:&a length:sizeof(a) atIndex:8];
    [e setBuffer:(__bridge id<MTLBuffer>)Qsrc offset:qso atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Ksrc offset:kso atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Qout offset:qoo atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Krow offset:kro atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Qnw offset:qno atIndex:4];
    [e setBuffer:(__bridge id<MTLBuffer>)Knw offset:kno atIndex:5];
    [e setBuffer:(__bridge id<MTLBuffer>)Cos offset:co atIndex:6];
    [e setBuffer:(__bridge id<MTLBuffer>)Sin offset:so atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake(nq + nkv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_kv_store(void *Src, size_t so, void *Dst, size_t doff, uint32_t n) {
    if (!g_enc || !Src || !Dst) return 0;
    ENC(P_KVSTORE);
    [e setBytes:&n length:sizeof(n) atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Src offset:so atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Dst offset:doff atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_scores(void *Q, size_t qo, void *Kc, size_t ko, void *S, size_t so,
                uint32_t heads, uint32_t hd, uint32_t kv, uint32_t keys,
                uint32_t group, float scale) {
    if (!g_enc || !Q || !Kc || !S) return 0;
    ENC(P_SCORES);
    a_score a = { heads, hd, kv, keys, group, scale, 0u, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Q offset:qo atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Kc offset:ko atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)S offset:so atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(heads, (keys + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_softmax(void *S, size_t so, uint32_t heads, uint32_t keys) {
    if (!g_enc || !S) return 0;
    ENC(P_SOFTMAX);
    [e setBytes:&keys length:sizeof(keys) atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)S offset:so atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_av(void *S, size_t so, void *Vc, size_t vo, void *Part, size_t po,
            uint32_t heads, uint32_t hd, uint32_t kv, uint32_t keys,
            uint32_t group, uint32_t chunk, uint32_t nchunks) {
    if (!g_enc || !S || !Vc || !Part) return 0;
    ENC(P_AV);
    a_av a = { hd, kv, keys, chunk, nchunks, group, heads, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)S offset:so atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Vc offset:vo atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Part offset:po atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(heads, nchunks, 1)
        threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
    return 1;
}

int q35m_av_combine(void *Part, size_t po, void *O, size_t oo,
                    uint32_t nchunks, uint32_t heads, uint32_t hd) {
    if (!g_enc || !Part || !O) return 0;
    ENC(P_AVC);
    a_avc a = { nchunks, heads, hd, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Part offset:po atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:oo atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
    return 1;
}

int q35m_attn_gate(void *O, size_t oo, void *Qg, size_t qo,
                   uint32_t nh, uint32_t hd) {
    if (!g_enc || !O || !Qg) return 0;
    ENC(P_GATE);
    a_gate a = { nh, hd };
    [e setBytes:&a length:sizeof(a) atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:oo atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Qg offset:qo atIndex:1];
    uint32_t n = nh * hd;
    [e dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_silu_mul(void *G, size_t go, void *U, size_t uo, uint32_t n) {
    if (!g_enc || !G || !U) return 0;
    ENC(P_SILUMUL);
    [e setBytes:&n length:sizeof(n) atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)G offset:go atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)U offset:uo atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

/* ------------------------------------------------------------------ */
/* the row-batched forms: one dispatch for all n rows                  */
/* ------------------------------------------------------------------ */
/* sx / so are element strides between rows, so the caller passes the
 * allocation widths of the scratch buffers rather than the projection widths --
 * the same convention q35m_gemv_n uses, and for the same reason. */

int q35m_rmsnorm_rows(void *X, size_t xoff, void *W, size_t woff,
                      void *O, size_t ooff, uint32_t n, float eps, int add_one,
                      uint32_t rows, uint32_t sx, uint32_t so) {
    if (!g_enc || !X || !W || !O || rows < 1u) return 0;
    ENC(P_RMSNORM_ROWS);
    a_norm_rows a = { n, eps, add_one ? 1u : 0u, sx, so };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)W offset:woff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:ooff atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_add_rows(void *X, size_t xoff, void *Y, size_t yoff, uint32_t n,
                  uint32_t rows, uint32_t sx, uint32_t sy) {
    if (!g_enc || !X || !Y || rows < 1u) return 0;
    ENC(P_ADD_ROWS);
    a_pair a = { n, sx, sy, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Y offset:yoff atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(rows, (n + 255u) / 256u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_silu_mul_rows(void *G, size_t go, void *U, size_t uo, uint32_t n,
                       uint32_t rows, uint32_t sx, uint32_t sy) {
    if (!g_enc || !G || !U || rows < 1u) return 0;
    ENC(P_SILUMUL_ROWS);
    a_pair a = { n, sx, sy, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)G offset:go atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)U offset:uo atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(rows, (n + 255u) / 256u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_l2norm_rows(void *Y, size_t yoff, uint32_t nheads, uint32_t qheads,
                     float eps, float qscale, uint32_t rows, uint32_t sx) {
    if (!g_enc || !Y || rows < 1u) return 0;
    ENC(P_L2NORM_ROWS);
    a_l2_rows a = { nheads, qheads, eps, qscale, sx };
    [e setBytes:&a length:sizeof(a) atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Y offset:yoff atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(nheads, rows, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

int q35m_gdn_gates_rows(void *A, size_t aoff, void *B, size_t boff, void *Alog,
                        size_t logoff, void *Dtb, size_t dtoff, void *Decay,
                        size_t decoff, void *Beta, size_t betoff, uint32_t nh,
                        uint32_t rows, uint32_t sa, uint32_t sb, uint32_t sd,
                        uint32_t sbe) {
    if (!g_enc || !A || !B || !Alog || !Dtb || !Decay || !Beta || rows < 1u)
        return 0;
    ENC(P_GDNGATES_ROWS);
    a_gate_rows a = { nh, sa, sb, sd, sbe };
    [e setBytes:&a length:sizeof(a) atIndex:6];
    [e setBuffer:(__bridge id<MTLBuffer>)A offset:aoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)B offset:boff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Alog offset:logoff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Dtb offset:dtoff atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Decay offset:decoff atIndex:4];
    [e setBuffer:(__bridge id<MTLBuffer>)Beta offset:betoff atIndex:5];
    [e dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return 1;
}


/* ------------------------------------------------------------------ */
/* Muse-Glimmer kernels                                                */
/* ------------------------------------------------------------------ */

int q35m_mg_init(void) {
    if (!g_ready) return 0;
    if (g_mg_ready) return 1;
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:cwick_mg_shader_source()];
    id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        CWICK_INFO("q35gpu", "Muse shader compile failed: %s",
                   err ? err.localizedDescription.UTF8String : "(no error)");
        return 0;
    }
    for (int i = 0; i < PM_N; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:
                                  [NSString stringWithUTF8String:PM_NAME[i]]];
        if (!fn) {
            CWICK_INFO("q35gpu", "Muse kernel %s is missing", PM_NAME[i]);
            return 0;
        }
        g_mgpso[i] = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_mgpso[i]) {
            CWICK_INFO("q35gpu", "Muse pipeline %s failed: %s", PM_NAME[i],
                       err ? err.localizedDescription.UTF8String : "(no error)");
            return 0;
        }
    }
    g_mg_ready = 1;
    return 1;
}

#define MENC(i) id<MTLComputeCommandEncoder> e = g_enc; \
                if (!e || !g_mgpso[i]) return 0; \
                q35m_barrier_auto(); \
                [e setComputePipelineState:g_mgpso[i]]

typedef struct { uint32_t k, cols, rows_per_tg, pad; } mg_a_gemv;
typedef struct { uint32_t n; float eps; uint32_t has_w, pad; } mg_a_norm;
typedef struct { uint32_t nq, nkv, hd; float eps, qscale; uint32_t rope, pad; }
    mg_a_qk;
typedef struct { uint32_t kvrow, cap, pos, hd; } mg_a_kv;
typedef struct { uint32_t heads, hd, cap, keys, kstart, group;
                 float scale; uint32_t pad; } mg_a_score;
typedef struct { uint32_t heads, hd, cap, keys, kstart, group, chunk,
                 nchunks; } mg_a_av;
typedef struct { uint32_t nchunks, heads, hd, pad; } mg_a_cg;
typedef struct { float mult, cap; uint32_t n, pad; } mg_a_cap;

int q35m_mg_gemv(void *W, size_t woff, uint32_t k, uint32_t cols,
                 void *X, size_t xoff, void *O, size_t ooff) {
    if (!g_enc || !W || !X || !O) return 0;
    MENC(PM_GEMV);
    mg_a_gemv a = { k, cols, 8u, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)W offset:woff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:ooff atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(1, (cols + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_mg_norm(void *X, size_t xoff, void *W, size_t woff,
                 void *O, size_t ooff, uint32_t n, float eps, uint32_t has_w) {
    if (!g_enc || !X || !O) return 0;
    MENC(PM_NORM);
    mg_a_norm a = { n, eps, has_w, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)(W ? W : X) offset:(W ? woff : xoff)
            atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)O offset:ooff atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_mg_cnorm_res(void *Src, size_t soff, void *W, size_t woff,
                      void *X, size_t xoff, uint32_t n, float eps) {
    if (!g_enc || !Src || !W || !X) return 0;
    MENC(PM_CNORM_RES);
    mg_a_norm a = { n, eps, 1u, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Src offset:soff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)W offset:woff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)X offset:xoff atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_mg_qk(void *Q, size_t qoff, void *K, size_t koff, void *Cos,
               size_t coff, void *Sin, size_t soff, uint32_t nq, uint32_t nkv,
               uint32_t hd, float eps, float qscale, uint32_t rope) {
    if (!g_enc || !Q || !K || !Cos || !Sin) return 0;
    MENC(PM_QK);
    mg_a_qk a = { nq, nkv, hd, eps, qscale, rope, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:4];
    [e setBuffer:(__bridge id<MTLBuffer>)Q offset:qoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)K offset:koff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Cos offset:coff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Sin offset:soff atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(nq + nkv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

int q35m_mg_kv_store(void *K, size_t koff, void *V, size_t voff,
                     void *Kc, size_t kcoff, void *Vc, size_t vcoff,
                     uint32_t kvrow, uint32_t cap, uint32_t pos, uint32_t hd) {
    if (!g_enc || !K || !V || !Kc || !Vc) return 0;
    MENC(PM_KV_STORE);
    mg_a_kv a = { kvrow, cap, pos, hd };
    [e setBytes:&a length:sizeof(a) atIndex:4];
    [e setBuffer:(__bridge id<MTLBuffer>)K offset:koff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)V offset:voff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Kc offset:kcoff atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)Vc offset:vcoff atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((2u * kvrow + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_mg_scores(void *Q, size_t qoff, void *Kc, size_t kcoff, void *S,
                   size_t soff, uint32_t heads, uint32_t hd, uint32_t cap,
                   uint32_t keys, uint32_t kstart, uint32_t group, float scale) {
    if (!g_enc || !Q || !Kc || !S) return 0;
    MENC(PM_SCORES);
    mg_a_score a = { heads, hd, cap, keys, kstart, group, scale, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Q offset:qoff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Kc offset:kcoff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)S offset:soff atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(heads, (keys + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_mg_softmax(void *S, size_t soff, uint32_t heads, uint32_t keys) {
    if (!g_enc || !S) return 0;
    MENC(PM_SOFTMAX);
    [e setBytes:&keys length:sizeof(keys) atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)S offset:soff atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_mg_av(void *S, size_t soff, void *Vc, size_t vcoff, void *Part,
               size_t poff, uint32_t heads, uint32_t hd, uint32_t cap,
               uint32_t keys, uint32_t kstart, uint32_t group, uint32_t chunk,
               uint32_t nchunks) {
    if (!g_enc || !S || !Vc || !Part) return 0;
    MENC(PM_AV);
    mg_a_av a = { heads, hd, cap, keys, kstart, group, chunk, nchunks };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)S offset:soff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Vc offset:vcoff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Part offset:poff atIndex:2];
    [e dispatchThreadgroups:MTLSizeMake(heads, nchunks, 1)
        threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
    return 1;
}

int q35m_mg_combine_gate(void *Part, size_t poff, void *Gate, size_t goff,
                         void *Out, size_t ooff, uint32_t nchunks,
                         uint32_t heads, uint32_t hd) {
    if (!g_enc || !Part || !Gate || !Out) return 0;
    MENC(PM_COMBINE_GATE);
    mg_a_cg a = { nchunks, heads, hd, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:3];
    [e setBuffer:(__bridge id<MTLBuffer>)Part offset:poff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)Gate offset:goff atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)Out offset:ooff atIndex:2];
    const uint32_t total = heads * hd;
    [e dispatchThreadgroups:MTLSizeMake((total + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_mg_silu_mul(void *G, size_t goff, void *U, size_t uoff, uint32_t n) {
    if (!g_enc || !G || !U) return 0;
    MENC(PM_SILU_MUL);
    [e setBytes:&n length:sizeof(n) atIndex:2];
    [e setBuffer:(__bridge id<MTLBuffer>)G offset:goff atIndex:0];
    [e setBuffer:(__bridge id<MTLBuffer>)U offset:uoff atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q35m_mg_softcap(void *L, size_t loff, uint32_t n, float mult, float cap) {
    if (!g_enc || !L) return 0;
    MENC(PM_SOFTCAP);
    mg_a_cap a = { mult, cap, n, 0u };
    [e setBytes:&a length:sizeof(a) atIndex:1];
    [e setBuffer:(__bridge id<MTLBuffer>)L offset:loff atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}
