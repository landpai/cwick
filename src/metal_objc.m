// metal_objc.m — ObjC compile unit for cwick's optional Metal backend.
//
// cwick is a pure-C program and its decode step has no GPU path at all: the
// routed-expert GEMV (the single biggest arithmetic hotspot of a decode step)
// runs as scalar dequant + GEMV on the CPU. This unit is the bridge that lets
// cwick hand that loop to the GPU.
//
// Why an .m file: the Metal runtime is ObjC. The device/queue/buffer APIs
// are C-callable, but dispatch takes MTLSize structs *by value*, which the
// variadic objc_msgSend ABI mangles. Compiling this unit as ObjC lets the
// compiler generate the correct struct ABI for every call, while everything
// outside stays plain C (the shader source lives in metal_shader.c).
//
// The shader is compiled at runtime from an embedded source string
// (newLibraryWithSource), so no .metallib precompile step or asset pipeline
// is needed.
//
// ---------------------------------------------------------------------------
// Zero-copy: why the expert cache lives inside Metal buffers
// ---------------------------------------------------------------------------
// On Apple Silicon the GPU and the CPU share one physical memory, so a
// MTLBuffer in StorageModeShared *is* ordinary malloc-able RAM that the GPU
// can also address. That makes the obvious implementation of this backend a
// trap: allocating a fresh 8 MiB buffer per call and memcpy()ing the expert
// weights into it costs the full memory bandwidth twice for zero benefit --
// measured at 858 us per expert GEMV, i.e. 0.93 s of a decode step spent
// purely moving bytes the SSD had just delivered.
//
// The fix is `newBufferWithBytesNoCopy` over the mapped model, done once:
// make the *destination* of the expert read itself GPU-visible. Every
// expert-cache blob and prefetch slot is carved out of a large shared
// MTLBuffer arena, so `cwick_stream_read` preads from the SSD straight into
// memory the GPU can read. `cwick_metal_gemv_fp8` then binds that arena with
// an offset instead of copying -- no allocation, no memcpy, one dispatch.
// Buffers that do not live in an arena (resident safetensors mappings, test
// harnesses) fall back to a reused scratch buffer, so the backend is correct
// either way and only the fast path changes.
//
// This backend is opt-in (--backend metal / CWICK_METAL=1). If the
// device/library/pipeline fails to come up, cwick_metal_gemv_fp8 returns 0 and
// the engine silently falls back to the CPU path -- GPU offload must never
// break a generation.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <pthread.h>
#include <sys/mman.h>
#include <mach/mach_time.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#include "cwick.h"
#include "log.h"
#include "mem.h"

/* The shader source string is defined here (pure C) so the ObjC unit and any
 * future caller share one copy. */
extern const char *cwick_metal_shader_source(void);

typedef struct {
    uint32_t k;
    uint32_t cols;
    uint32_t ncb;
    uint32_t n_rows;
    uint32_t stride;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} cwick_metal_gemv_args;

typedef struct {
    uint32_t k;
    uint32_t cols;
    uint32_t rows_per_tg;   /* simdgroups per threadgroup: rows [gid.y*rptg, +rptg) */
    uint32_t pad1;
    uint32_t pad2;
} cwick_metal_bf16_args;

typedef struct {
    uint32_t k;
    uint32_t cols;
    uint32_t half;
    uint32_t format;
    float global_scale;
} cwick_metal_ik_packed_args;

static id<MTLDevice>                g_dev;
static id<MTLCommandQueue>          g_queue;
static id<MTLComputePipelineState>  g_pso;      // FP8 expert GEMV v1
static id<MTLComputePipelineState>  g_pso_v2;   // FP8 expert GEMV v2
static id<MTLComputePipelineState>  g_pso_v3;   // FP8 expert GEMV v3 (LUT decode, default)
static id<MTLComputePipelineState>  g_pso_v3d;  // v3 without the LUT (diagnostic)
static id<MTLComputePipelineState>  g_pso_v4;   // v3 slicing + arithmetic decode (opt-in, slower)
static id<MTLComputePipelineState>  g_pso_bf16; // resident BF16 linear GEMV
static id<MTLComputePipelineState>  g_pso_ik_nvfp4;
static id<MTLComputePipelineState>  g_pso_ik_mxfp8;
static id<MTLComputePipelineState>  g_pso_ik_mxfp4;
static id<MTLComputePipelineState>  g_pso_nc_conv;
static id<MTLComputePipelineState>  g_pso_nc_delta;
static id<MTLComputePipelineState>  g_pso_nc_l2norm;
static id<MTLComputePipelineState>  g_pso_nc_gate;
static id<MTLComputePipelineState>  g_pso_nc_grmsnorm;
static id<MTLComputePipelineState>  g_pso_nc_gemv;
static id<MTLComputePipelineState>  g_pso_nc_relu2;
static id<MTLComputePipelineState>  g_pso_nc_add;
static id<MTLComputePipelineState>  g_pso_nc_mxfp4;
static id<MTLComputePipelineState>  g_pso_nc_router;
static id<MTLComputePipelineState>  g_pso_nc_wide_read;
static id<MTLComputePipelineState>  g_pso_nc_wide_write;
static id<MTLComputePipelineState>  g_pso_nc_rmsnorm;
static id<MTLComputePipelineState>  g_pso_ik_situ;
/* DeepSeek's two weight formats: e2m1 with a 32-element e8m0 scale (routed and
 * shared experts) and bf16 with the same block scale (every dense projection).
 * Optional: if either function is missing the DeepSeek backend simply keeps the
 * whole GEMV on the CPU pool. */
static id<MTLComputePipelineState>  g_pso_ds_fp4;
static id<MTLComputePipelineState>  g_pso_ds_bf16;
static id<MTLComputePipelineState>  g_pso_row_gemv; // FP8 with per-row scale
static id<MTLComputePipelineState>  g_pso_row_gemm; // same, m activation rows
/* Eight output rows per simdgroup, sixteen activation rows per tile: 128
 * accumulators, which is the most this GPU keeps in registers. Wider tiles
 * spill and lose several times over. CWICK_FP8ROW_GEMM=0 falls back to the
 * one-row kernel for A/B. */
static id<MTLComputePipelineState> g_pso_row_gemm8;
static int g_row_wide = 1;
static id<MTLComputePipelineState>  g_pso_f32_gemm; // plain f32, speech stages
/* BF16 weight GEMM over m activation rows: the GPU twin of cwick_gemm_bf16,
 * which is the prefill walk's compute ceiling on the CPU. */
static id<MTLComputePipelineState>  g_pso_bf16_mma;
static id<MTLComputePipelineState>  g_pso_bf16_mma_h64;
static id<MTLComputePipelineState>  g_pso_bf16_mma_h128;
static id<MTLComputePipelineState>  g_pso_mg_bfround;
static id<MTLComputePipelineState>  g_pso_mg_silumul;
/* Block-scaled FP8 GEMM on the matrix units: the grouped routed-expert leaf. */
static id<MTLComputePipelineState>  g_pso_fp8blk_gemm;
static id<MTLComputePipelineState>  g_pso_fp8z_gemm;
static id<MTLComputePipelineState>  g_pso_q4attn;
static id<MTLComputePipelineState>  g_pso_q4attn_tc;
static id<MTLComputePipelineState>  g_pso_mg_attn;
/* How much of the 256-dim head one attention threadgroup owns, in 8-dim
 * blocks, and how many threadgroups that takes. Thirty-two keeps the whole
 * head in one threadgroup and drops the 1.5x score recomputation a 16-wide
 * split paid; the value is written into the shader source before it is
 * compiled, so the two cannot drift. */
static int                          g_q4attn_nv = 32;
static id<MTLComputePipelineState>  g_pso_ka;   // keepalive
static int                          g_fp8_kernel = 3;  /* CWICK_FP8_KERNEL */

/* A command buffer of compute dispatches is *serialised* by default: Metal
 * will not retire dispatch i+1 until i retires. That default is right for a
 * chain of kernels and exactly wrong for the two batches here, whose only
 * dispatches are independent GEMVs that write disjoint output slabs. With
 * the serial default each 8 MiB matrix waited for its own read to finish
 * before the next one could start, so the GPU measured ~45 GB/s on the
 * routed experts -- latency, not bandwidth. A concurrent encoder lets the
 * dispatches overlap: the same batch then runs at ~118 GB/s, which is no
 * longer the transport but the fp8 decode (see the note below).
 *
 * Only the *encoder* decides this; MTLCommandBufferDescriptor has no such
 * property. The fallback matters because a refused batch costs the caller a
 * whole CPU redo, while a serial batch costs only speed. */
static id<MTLComputeCommandEncoder> cwick_concurrent_encoder(id<MTLCommandBuffer> cb) {
    if (!cb) return nil;
    if (@available(macOS 12.0, *)) {
        id<MTLComputeCommandEncoder> e =
            [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (e) return e;
    }
    return [cb computeCommandEncoder];
}

/* GPU busy time accounting (MTLCommandBuffer GPUStartTime..GPUEndTime) so the
 * NemoChonk prefill stats can separate kernel execution from commit/wait and
 * host-side overhead. Reset per prefill, summed over the GEMM paths. */
static double g_gpu_busy_s[3] = {0, 0, 0};  /* 0 total, 1 single, 2 batch */
/* host-side GEMM bookkeeping: 0 f32->f16 staging, 1 encode, 2 commit+wait,
 * 3 output copy-out. */
static double g_gemm_host_s[4] = {0, 0, 0, 0};
static double g_now_s(void) { return (double)cwick_prof_ns() / 1e9; }
void cwick_metal_gpu_busy_reset_bridge(void) {
    g_gpu_busy_s[0] = g_gpu_busy_s[1] = g_gpu_busy_s[2] = 0.0;
    for (int i = 0; i < 4; i++) g_gemm_host_s[i] = 0.0;
}
double cwick_metal_gpu_busy_ms_bridge(int which) { return g_gpu_busy_s[which] * 1000.0; }
double cwick_metal_gemm_host_ms_bridge(int which) { return g_gemm_host_s[which] * 1000.0; }
static inline double cwick_cb_start(id<MTLCommandBuffer> cb) {
#if defined(__aarch64__)
    return cb.GPUStartTime;
#else
    (void)cb; return 0.0;   /* GPU timestamps unavailable on macOS 10.14 SDK */
#endif
}
static inline double cwick_cb_end(id<MTLCommandBuffer> cb) {
#if defined(__aarch64__)
    return cb.GPUEndTime;
#else
    (void)cb; return 0.0;
#endif
}
static inline void gpu_busy_add(id<MTLCommandBuffer> cb, int kind) {
    if (!cb) return;
    double a = cwick_cb_start(cb), b = cwick_cb_end(cb);
    if (b > a && a > 0.0) { g_gpu_busy_s[0] += (b - a); g_gpu_busy_s[kind] += (b - a); }
}

/* ------------------------------------------------------------------ */
/* GPU keepalive                                                        */
/* ------------------------------------------------------------------ */
/* A decode step spends ~85% of its wall time on the CPU (streaming the
 * routed experts off the SSD, running attention) with only ~1.4 ms of GPU
 * work per layer in between. Apple's GPU power management reads those gaps
 * as idle and drops the clock, and the ramp-up cost is paid inside the next
 * command buffer's GPUEndTime -- so a slow "GEMV phase" can be a power-
 * management artefact rather than a kernel problem. Measured with
 * tools/verify/mbatch.c (16 dispatches of the real expert shape):
 *
 *   back-to-back                46 us/dispatch   (172 GB/s)
 *   ...after a 2 ms idle gap    61 us/dispatch
 *   ...after a 6 ms idle gap    96 us/dispatch    (83 GB/s)
 *
 * The real loop's gaps are 5-10 ms, i.e. the 96 us column. A thread that
 * dispatches the trivial keepalive kernel every CWICK_KA_PERIOD microseconds
 * holds the clock up and recovers ~60 ms per decode step. It costs one
 * thread and ~2% of the GPU; CWICK_KEEPALIVE=0 disables it. */
static id<MTLBuffer> g_ka_buf;
static pthread_t     g_ka_thread;
static int           g_ka_run;

static void *ka_main(void *arg) {
    (void)arg;
    const char *pe = getenv("CWICK_KA_PERIOD");
    long period = pe ? strtol(pe, NULL, 10) : 600;
    if (period < 100) period = 100;
    if (period > 20000) period = 20000;
    while (g_ka_run) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:g_pso_ka];
            [enc setBuffer:g_ka_buf offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        usleep((useconds_t)period);
    }
    return NULL;
}

int cwick_metal_keepalive_start(void) {
    if (!g_pso_ka || !g_ka_buf || g_ka_run) return 0;
    if (getenv("CWICK_KEEPALIVE") &&
        strcmp(getenv("CWICK_KEEPALIVE"), "0") == 0) return 0;
    g_ka_run = 1;
    if (pthread_create(&g_ka_thread, NULL, ka_main, NULL) != 0) {
        g_ka_run = 0;
        return 0;
    }
    return 1;
}

void cwick_metal_keepalive_stop(void) {
    if (!g_ka_run) return;
    g_ka_run = 0;
    pthread_join(g_ka_thread, NULL);
}

/* ------------------------------------------------------------------ */
/* Shared-memory arena: GPU-visible allocation for streamed experts   */
/* ------------------------------------------------------------------ */

#define CWICK_ARENA_PAGE   4096u
#define CWICK_ARENA_MIN    (256ull << 20)   /* 256 MiB first arena        */
#define CWICK_ARENA_MAX    (2ull  << 30)    /* 2 GiB arena ceiling        */

/* Size-class LIFO for the blocks the expert cache churns.
 *
 * The arena's general free list is address-ordered and coalesced, which is
 * the right structure for merging neighbours and the wrong one for the
 * decode loop's actual traffic: ~550 admissions and ~550 evictions per step,
 * every one of them the SAME size (one FP8 matrix + its scale side). Both
 * directions walked that list, which measured 43 ms/step of alloc plus
 * ~27 ms/step of free at a 16 GiB cache -- pure bookkeeping, and the reason
 * a larger cache (more arenas, longer lists) lost more than its better hit
 * rate earned.
 *
 * These LIFOs hold blocks of exactly one size each and never coalesce, so a
 * block that lands here is invisible to the general list. That is fine for
 * the uniform blob traffic and costs nothing else: the few genuinely
 * different sizes (the 24 MiB prefill staging slab, the prefetch zones) keep
 * using the general path, and a request that misses here still falls through
 * to it.
 *
 * Why 64 bins and not 8: the bin is chosen by `(size / 4K) & (BINS-1)`, and
 * with 8 of them the checkpoint's gate/up/down matrices -- all about 7.4 MiB,
 * all differing by a few pages -- collided in one bin. A bin records exactly
 * one size, so every allocation of a size other than the one that most
 * recently landed there missed and fell through to the address-ordered free
 * list: measured 4095 misses against 6252 hits per run, 60.2 ms/step of
 * arena_alloc against 0.01 ms/step on the LIFO hit path. Widening the hash to
 * 64 bins gives the three sizes separate homes; the tables are 1 KB per
 * arena. */
#define CWICK_HOT_BINS 64u
#define CWICK_HOT_MAX  (64ull << 20)   /* bigger blocks are not churned */

typedef struct cwick_fb {
    size_t            off;
    size_t            len;
    struct cwick_fb   *next;
} cwick_fb;

typedef struct {
    uint8_t          *base;
    size_t            len;
    size_t            bump;      /* high-water mark of never-freed region */
    cwick_fb          *freelist;  /* address-ordered, coalesced on free    */
    cwick_fb          *hot[CWICK_HOT_BINS];  /* exact-size LIFOs             */
    size_t            hot_len[CWICK_HOT_BINS];
    id<MTLBuffer>     buf;
} cwick_arena;

static cwick_arena *g_arenas;
static int         g_arena_n;
static int         g_arena_cap;
static int         g_hint = -1;  /* last arena answered a view lookup */
static size_t      g_arena_bytes;

/* Wiring control + accounting (see arena_grow for the rationale). */
static int         g_nowire;         /* CWICK_METAL_NOWIRE=1              */
static int         g_wire_failed;    /* warn once, not once per arena    */
static size_t      g_wired_bytes;

/* Wall clock for the optional CWICK_METAL_TIME breakdown. */
static double cwick_metal_now_s(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

/* Threads per threadgroup for the GEMV kernel (CWICK_METAL_TPT, 32..1024). */
static NSUInteger g_tpt;

/* Persistent scratch used when a weight pointer is not arena-backed. */
static id<MTLBuffer> g_scratch_w, g_scratch_s, g_bx, g_bo;
static size_t        g_scratch_w_cap, g_scratch_s_cap, g_bx_cap, g_bo_cap;

/* Pick the expert GEMV kernel and dispatch it.
 *   v3: rows sliced across all 8 simdgroups (256 threadgroups for an expert
 *       matrix) + threadgroup-memory LUT decode. Needs tpt=256, k % 4096 == 0
 *       and cols % 8 == 0 -- that is every routed gate/up matrix. Default.
 *   v4: the same slicing with the LUT replaced by arithmetic decoding, and
 *       extended to k=2048 so the down projections get it too. Measured
 *       *slower* than v3 on both waves (1.396 -> 1.657 ms for gate/up,
 *       0.799 -> 0.851 ms for down): a bit-exact E4M3 decode is ~13 integer
 *       ops, and a shared-memory gather with its ~4-way bank conflict is
 *       cheaper than that on this GPU. Kept, opt-in, so nobody re-derives it.
 *   v2: 4 rows per simdgroup, no slicing. k % 512 == 0, cols % 32 == 0 -- the
 *       down matrices (k=2048) and anything v3/v4 decline.
 *   v1: original branchy kernel, kept for shapes neither covers.
 * CWICK_FP8_KERNEL=v1|v2|v3|v3d|v4 forces a specific one. */
static void fp8_dispatch(id<MTLComputeCommandEncoder> enc, uint32_t k,
                         uint32_t cols, uint32_t n_rows) {
    NSUInteger tpt = g_tpt ? g_tpt : 256;
    if (tpt < 32) tpt = 32;
    if (tpt > 1024) tpt = 1024;
    NSUInteger nsg = tpt / 32;
    if (nsg > cols) nsg = cols;
    tpt = nsg * 32;

    int want = g_fp8_kernel;
    id<MTLComputePipelineState> pso = NULL;
    NSUInteger gx = 0;
    if (want == 5 && g_pso_v4 && tpt == 256 && (cols % 8u) == 0u &&
        (k == 4096u || k == 2048u)) {
        pso = g_pso_v4; gx = (NSUInteger)(cols / 8u);
    } else if (want == 3 && g_pso_v3 && tpt == 256 && (k % 4096u) == 0u &&
        (cols % 8u) == 0u) {
        pso = g_pso_v3; gx = (NSUInteger)(cols / 8u);
    } else if (want == 4 && g_pso_v3d && tpt == 256 && (k % 4096u) == 0u &&
               (cols % 8u) == 0u) {
        pso = g_pso_v3d; gx = (NSUInteger)(cols / 8u);
    } else if ((want == 2 || want == 3 || want == 4 || want == 5) && g_pso_v2 &&
               (k % 512u) == 0u && (cols % (nsg * 4u)) == 0u) {
        pso = g_pso_v2; gx = (NSUInteger)(cols / (nsg * 4u));
    } else {
        pso = g_pso; gx = (NSUInteger)((cols + nsg - 1) / nsg);
    }
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroups:MTLSizeMake(gx, n_rows, 1)
           threadsPerThreadgroup:MTLSizeMake(tpt, 1, 1)];
}

static size_t round_up(size_t n, size_t a) { return (n + a - 1) & ~(a - 1); }

static int arena_grow(size_t need);

/* Compile the embedded shader once; returns 0 on any failure. */
static int cwick_metal_compile(void) {
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) return 0;
        /* Report the working set the driver actually offers. This is the
         * number `iogpu.wired_limit_mb` moves, and it is sampled here -- once
         * -- so raising that sysctl after this point cannot help this
         * process. Seeing it in the log is what turns the memory-plan
         * percentage into something checkable. */
        CWICK_INFO("mem", "Metal recommendedMaxWorkingSetSize %.2f GiB "
                         "(%.2f GiB unified memory installed)",
                  (double)g_dev.recommendedMaxWorkingSetSize / 1073741824.0,
                  (double)[[NSProcessInfo processInfo] physicalMemory]
                      / 1073741824.0);
        /* Settle the wired-ceiling question deferred from startup: now that
         * the driver has stated its working set, say whether it covers the
         * memory plan or whether a sysctl override is genuinely needed. */
        cwick_mem_report_gpu_wired(g_dev.recommendedMaxWorkingSetSize);
        g_queue = [g_dev newCommandQueueWithMaxCommandBufferCount:64];
        if (!g_queue) return 0;

        NSError *err = nil;
        NSString *src = [NSString stringWithUTF8String:cwick_metal_shader_source()];
        /* One shader constant is worth sweeping without a rebuild: the number
         * of output accumulators per thread in the prefill attention kernel.
         * The default in the source has to match g_q4attn_nv above; this only
         * rewrites it when the environment asks for something else. */
        {
            const char *e = getenv("CWICK_Q4ATTN_NV");
            const int nv = (e && *e) ? atoi(e) : 0;
            if (nv == 8 || nv == 16 || nv == 32) {
                g_q4attn_nv = nv;
                src = [src stringByReplacingOccurrencesOfString:@"#define Q4T_NV   32"
                                                    withString:[NSString stringWithFormat:
                                                        @"#define Q4T_NV   %d", nv]];
                fprintf(stderr, "cwick: q4 attention tile: NV=%d (%d threadgroup%s"
                        " over the head dim)\n", nv, 32 / nv, 32 / nv == 1 ? "" : "s");
            } else if (e && *e) {
                fprintf(stderr, "cwick: CWICK_Q4ATTN_NV=%s ignored (8, 16 or 32)\n", e);
            }
        }
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src
            options:nil error:&err];
        if (!lib) {
            fprintf(stderr, "cwick: metal shader compile failed: %s\n",
                    err ? err.localizedDescription.UTF8String : "unknown");
            return 0;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"kernel_cwick_fp8_gemv"];
        if (!fn) return 0;
        g_pso = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_pso) return 0;
        id<MTLFunction> v2fn = [lib newFunctionWithName:@"kernel_cwick_fp8_gemv_v2"];
        if (v2fn) {
            g_pso_v2 = [g_dev newComputePipelineStateWithFunction:v2fn error:&err];
        }
        id<MTLFunction> v3fn = [lib newFunctionWithName:@"kernel_cwick_fp8_gemv_v3"];
        if (v3fn) {
            g_pso_v3 = [g_dev newComputePipelineStateWithFunction:v3fn error:&err];
        }
        id<MTLFunction> v3dfn = [lib newFunctionWithName:@"kernel_cwick_fp8_gemv_v3d"];
        if (v3dfn) {
            g_pso_v3d = [g_dev newComputePipelineStateWithFunction:v3dfn error:&err];
        }
        id<MTLFunction> v4fn = [lib newFunctionWithName:@"kernel_cwick_fp8_gemv_v4"];
        if (v4fn) {
            g_pso_v4 = [g_dev newComputePipelineStateWithFunction:v4fn error:&err];
        }
        const char *kv = getenv("CWICK_FP8_KERNEL");
        if (kv) {
            if (strcmp(kv, "v1") == 0) g_fp8_kernel = 1;
            else if (strcmp(kv, "v2") == 0) g_fp8_kernel = 2;
            else if (strcmp(kv, "v3") == 0) g_fp8_kernel = 3;
            else if (strcmp(kv, "v3d") == 0) g_fp8_kernel = 4;
            else if (strcmp(kv, "v4") == 0) g_fp8_kernel = 5;
        }
        id<MTLFunction> bf16_fn = [lib newFunctionWithName:@"kernel_cwick_bf16_gemv"];
        if (!bf16_fn) return 0;
        g_pso_bf16 = [g_dev newComputePipelineStateWithFunction:bf16_fn error:&err];
        if (!g_pso_bf16) return 0;
        id<MTLFunction> iknv_fn = [lib newFunctionWithName:@"kernel_cwick_ik_nvfp4_gemv"];
        if (iknv_fn)
            g_pso_ik_nvfp4 = [g_dev newComputePipelineStateWithFunction:iknv_fn error:&err];
        id<MTLFunction> ikmx_fn = [lib newFunctionWithName:@"kernel_cwick_ik_mxfp8_gemv"];
        if (ikmx_fn)
            g_pso_ik_mxfp8 = [g_dev newComputePipelineStateWithFunction:ikmx_fn error:&err];
        id<MTLFunction> ikm4_fn = [lib newFunctionWithName:@"kernel_cwick_ik_mxfp4_gemv"];
        if (ikm4_fn)
            g_pso_ik_mxfp4 = [g_dev newComputePipelineStateWithFunction:ikm4_fn error:&err];
        id<MTLFunction> nccv_fn = [lib newFunctionWithName:@"kernel_cwick_nc_conv"];
        if (nccv_fn)
            g_pso_nc_conv = [g_dev newComputePipelineStateWithFunction:nccv_fn error:&err];
        id<MTLFunction> ncdl_fn = [lib newFunctionWithName:@"kernel_cwick_nc_delta"];
        if (ncdl_fn)
            g_pso_nc_delta = [g_dev newComputePipelineStateWithFunction:ncdl_fn error:&err];
        id<MTLFunction> ncl2_fn = [lib newFunctionWithName:@"kernel_cwick_nc_l2norm"];
        if (ncl2_fn) g_pso_nc_l2norm = [g_dev newComputePipelineStateWithFunction:ncl2_fn error:&err];
        id<MTLFunction> ncg_fn = [lib newFunctionWithName:@"kernel_cwick_nc_gate"];
        if (ncg_fn) g_pso_nc_gate = [g_dev newComputePipelineStateWithFunction:ncg_fn error:&err];
        id<MTLFunction> ncgr_fn = [lib newFunctionWithName:@"kernel_cwick_nc_grmsnorm"];
        if (ncgr_fn) g_pso_nc_grmsnorm = [g_dev newComputePipelineStateWithFunction:ncgr_fn error:&err];
        id<MTLFunction> ncgv_fn = [lib newFunctionWithName:@"kernel_cwick_nc_gemv"];
        if (ncgv_fn) g_pso_nc_gemv = [g_dev newComputePipelineStateWithFunction:ncgv_fn error:&err];
        id<MTLFunction> ncrl_fn = [lib newFunctionWithName:@"kernel_cwick_nc_relu2"];
        if (ncrl_fn) g_pso_nc_relu2 = [g_dev newComputePipelineStateWithFunction:ncrl_fn error:&err];
        id<MTLFunction> ncad_fn = [lib newFunctionWithName:@"kernel_cwick_nc_add"];
        if (ncad_fn) g_pso_nc_add = [g_dev newComputePipelineStateWithFunction:ncad_fn error:&err];
        id<MTLFunction> ncm4_fn = [lib newFunctionWithName:@"kernel_cwick_nc_mxfp4"];
        if (ncm4_fn) g_pso_nc_mxfp4 = [g_dev newComputePipelineStateWithFunction:ncm4_fn error:&err];
        id<MTLFunction> ncr_fn = [lib newFunctionWithName:@"kernel_cwick_nc_router"];
        if (ncr_fn) g_pso_nc_router = [g_dev newComputePipelineStateWithFunction:ncr_fn error:&err];
        id<MTLFunction> ncwr_fn = [lib newFunctionWithName:@"kernel_cwick_nc_wide_read"];
        if (ncwr_fn) g_pso_nc_wide_read = [g_dev newComputePipelineStateWithFunction:ncwr_fn error:&err];
        id<MTLFunction> ncww_fn = [lib newFunctionWithName:@"kernel_cwick_nc_wide_write"];
        if (ncww_fn) g_pso_nc_wide_write = [g_dev newComputePipelineStateWithFunction:ncww_fn error:&err];
        id<MTLFunction> ncrn_fn = [lib newFunctionWithName:@"kernel_cwick_nc_rmsnorm"];
        if (ncrn_fn) g_pso_nc_rmsnorm = [g_dev newComputePipelineStateWithFunction:ncrn_fn error:&err];

        id<MTLFunction> iksitu_fn = [lib newFunctionWithName:@"kernel_cwick_ik_situ"];
        if (iksitu_fn)
            g_pso_ik_situ = [g_dev newComputePipelineStateWithFunction:iksitu_fn error:&err];
        id<MTLFunction> dsfp4_fn = [lib newFunctionWithName:@"kernel_cwick_ds_fp4_gemv"];
        if (dsfp4_fn)
            g_pso_ds_fp4 = [g_dev newComputePipelineStateWithFunction:dsfp4_fn
                                                                error:&err];
        id<MTLFunction> dsbf16_fn = [lib newFunctionWithName:@"kernel_cwick_ds_bf16_gemv"];
        if (dsbf16_fn)
            g_pso_ds_bf16 = [g_dev newComputePipelineStateWithFunction:dsbf16_fn
                                                                 error:&err];
        id<MTLFunction> rowg_fn = [lib newFunctionWithName:@"kernel_cwick_fp8row_gemv"];
        if (rowg_fn)
            g_pso_row_gemv = [g_dev newComputePipelineStateWithFunction:rowg_fn
                                                                  error:&err];
        id<MTLFunction> rowm_fn = [lib newFunctionWithName:@"kernel_cwick_fp8row_gemm"];
        if (rowm_fn)
            g_pso_row_gemm = [g_dev newComputePipelineStateWithFunction:rowm_fn
                                                                  error:&err];
        id<MTLFunction> rowm8_fn = [lib newFunctionWithName:@"kernel_cwick_fp8row_gemm8x16"];
        if (rowm8_fn)
            g_pso_row_gemm8 = [g_dev newComputePipelineStateWithFunction:rowm8_fn
                                                                   error:&err];
        {
            const char *e = getenv("CWICK_FP8ROW_GEMM");
            if (e && atoi(e) == 0) g_row_wide = 0;
        }
        id<MTLFunction> f32m_fn = [lib newFunctionWithName:@"kernel_cwick_f32_gemm"];
        if (f32m_fn)
            g_pso_f32_gemm = [g_dev newComputePipelineStateWithFunction:f32m_fn
                                                                  error:&err];
        id<MTLFunction> bf16mm_fn = [lib newFunctionWithName:@"kernel_cwick_bf16_gemm_mma"];
        if (bf16mm_fn)
            g_pso_bf16_mma = [g_dev newComputePipelineStateWithFunction:bf16mm_fn
                                                                  error:&err];
        id<MTLFunction> bf16h64_fn =
            [lib newFunctionWithName:@"kernel_cwick_bf16_gemm_mma_h64"];
        if (bf16h64_fn)
            g_pso_bf16_mma_h64 = [g_dev
                newComputePipelineStateWithFunction:bf16h64_fn error:&err];
        id<MTLFunction> bf16h128_fn =
            [lib newFunctionWithName:@"kernel_cwick_bf16_gemm_mma_h128"];
        if (bf16h128_fn)
            g_pso_bf16_mma_h128 = [g_dev
                newComputePipelineStateWithFunction:bf16h128_fn error:&err];
        id<MTLFunction> bfr_fn =
            [lib newFunctionWithName:@"kernel_cwick_mg_bfround"];
        if (bfr_fn)
            g_pso_mg_bfround = [g_dev
                newComputePipelineStateWithFunction:bfr_fn error:&err];
        id<MTLFunction> mgs_fn =
            [lib newFunctionWithName:@"kernel_cwick_mg_silumul"];
        if (mgs_fn)
            g_pso_mg_silumul = [g_dev
                newComputePipelineStateWithFunction:mgs_fn error:&err];
        id<MTLFunction> fp8blk_fn = [lib newFunctionWithName:@"kernel_cwick_fp8blk_gemm"];
        if (fp8blk_fn)
            g_pso_fp8blk_gemm = [g_dev newComputePipelineStateWithFunction:fp8blk_fn
                                                                     error:&err];
        id<MTLFunction> fp8z_fn = [lib newFunctionWithName:@"kernel_cwick_fp8blk_gemm_z"];
        if (fp8z_fn)
            g_pso_fp8z_gemm = [g_dev newComputePipelineStateWithFunction:fp8z_fn
                                                                   error:&err];
        id<MTLFunction> q4a_fn = [lib newFunctionWithName:@"kernel_cwick_q4_attn"];
        if (q4a_fn)
            g_pso_q4attn = [g_dev newComputePipelineStateWithFunction:q4a_fn
                                                                error:&err];
        id<MTLFunction> q4t_fn = [lib newFunctionWithName:@"kernel_cwick_q4_attn_tc"];
        if (q4t_fn)
            g_pso_q4attn_tc = [g_dev newComputePipelineStateWithFunction:q4t_fn
                                                                   error:&err];
        id<MTLFunction> mga_fn = [lib newFunctionWithName:@"kernel_cwick_mg_attn"];
        if (mga_fn)
            g_pso_mg_attn = [g_dev newComputePipelineStateWithFunction:mga_fn
                                                                  error:&err];
        id<MTLFunction> ka_fn = [lib newFunctionWithName:@"kernel_cwick_keepalive"];
        if (ka_fn) {
            g_pso_ka = [g_dev newComputePipelineStateWithFunction:ka_fn error:&err];
            if (g_pso_ka)
                g_ka_buf = [g_dev newBufferWithLength:256
                                             options:MTLResourceStorageModeShared];
        }

        const char *t = getenv("CWICK_METAL_TPT");
        if (t) {
            long v = strtol(t, NULL, 10);
            if (v >= 32 && v <= 1024) g_tpt = (NSUInteger)((v / 32) * 32);
        }
    }
    return 1;
}

/* Grow the arena array by one shared buffer big enough for `need` bytes.
 * Arena size doubles each time (capped) so a multi-GiB expert cache needs a
 * handful of buffers instead of thousands. */
static int arena_grow(size_t need) {
    size_t want = CWICK_ARENA_MIN;
    if (g_arena_n > 0) {
        size_t last = g_arenas[g_arena_n - 1].len;
        if (last * 2 > want) want = last * 2;
    }
    if (want < need) want = need;
    /* The 2 GiB per-buffer ceiling exists so a multi-GiB cache is a handful
     * of buffers rather than one giant one. A single request larger than the
     * ceiling still has to be served by one buffer -- clamping it here made
     * any allocation above ~5.75 GiB fail outright (the doubling sequence
     * 256M,512M,1G,2G,2G can never reach 6 GiB), which is how the arena
     * allocator silently refused large GPU-visible reservations. */
    if (want > CWICK_ARENA_MAX && need <= CWICK_ARENA_MAX) want = CWICK_ARENA_MAX;
    if (want < need) return 0;
    want = round_up(want, CWICK_ARENA_PAGE);

    id<MTLBuffer> buf = [g_dev newBufferWithLength:want
                                           options:MTLResourceStorageModeShared];
    if (!buf || !buf.contents) return 0;

    /* ---- wire it ----------------------------------------------------
     * A shared MTLBuffer is ordinary pageable RAM that happens to be GPU-
     * addressable. When the VM compresses or reclaims those pages the CPU
     * pays a fault of a few microseconds; the GPU pays milliseconds, and it
     * shows up inside waitUntilCompleted, not in GPUEndTime, so it looks
     * like "the GPU is slow" when it is really the compressor.
     *
     * Measured on this machine with a 47.9 GiB expert cache: 65 ms average
     * and 3.6 s worst-case commit+wait against 109 ms of actual GPU work per
     * step. Shrinking the cache to 8 GiB removed the stalls (2018 us
     * average) and cut the step from 6691 ms to 955 ms -- more streaming,
     * far less wall time.
     *
     * mlock() keeps the pages resident and incompressible, so the large
     * cache keeps its hit rate without the faults. CWICK_METAL_NOWIRE=1
     * restores the old behaviour for A/B.
     *
     * Note that mlock only locks pages that are already resident, and a
     * freshly allocated MTLBuffer has none mapped -- so this wires nothing
     * until Metal touches the pages. Pre-touching with a memset was tried
     * (to make the wire real) and measured SLOWER: 48-token decode went
     * 762 -> 838 ms/step, because faulting 16 GiB in costs ~5 s one-off
     * while the steady-state read rate does not improve. The per-read rate
     * is ~1.7 GB/s and twelve of them run concurrently for ~10.5 GB/s
     * aggregate, which is the SSD's random-read ceiling for this checkpoint
     * -- not a residency problem. */
    if (!g_nowire) {
        int w = -1;
        @autoreleasepool {
            w = mlock(buf.contents, want);
        }
        if (w != 0) {
            if (!g_wire_failed) {
                g_wire_failed = 1;
                fprintf(stderr,
                        "cwick: warning: could not wire %zu MiB of GPU-visible "
                        "memory (%s); expert cache pages may be compressed and "
                        "the GPU will stall on them\n",
                        want >> 20, strerror(errno));
            }
        } else {
            g_wired_bytes += want;
        }
    }

    if (g_arena_n == g_arena_cap) {
        int cap = g_arena_cap ? g_arena_cap * 2 : 8;
        cwick_arena *na = realloc(g_arenas, (size_t)cap * sizeof(cwick_arena));
        if (!na) return 0;
        g_arenas = na;
        g_arena_cap = cap;
    }
    cwick_arena *a = &g_arenas[g_arena_n];
    /* ARC releases the previous value of a->buf before storing the new one,
     * and this slot is fresh realloc memory holding garbage -- releasing it
     * is a wild release that shows up far from here (it crashed inside
     * objc_release under cwick_metal_arena_alloc). It only ever looked safe
     * because the allocator happened to hand back zeroed pages. */
    memset((void *)a, 0, sizeof(*a));   /* cast: ARC field, zeroed on purpose */
    a->base = (uint8_t *)buf.contents;
    a->len = want;
    a->bump = 0;
    a->freelist = NULL;
    for (unsigned b = 0; b < CWICK_HOT_BINS; b++) { a->hot[b] = NULL; a->hot_len[b] = 0; }
    a->buf = buf;
    g_arena_n++;
    g_arena_bytes += want;
    return 1;
}

/* Every block carries a 16-byte header holding its own length, so a free can
 * return exactly the bytes that were handed out. Deriving the length from the
 * neighbours instead would release live blocks sitting between the freed one
 * and the arena's high-water mark -- the cache would then hand the same bytes
 * out twice and the GEMV would read the wrong weights. */
#define CWICK_ARENA_HDR 16u

static uint8_t *arena_block(cwick_arena *a, size_t off, size_t need) {
    *((size_t *)(void *)(a->base + off)) = need;
    return a->base + off + CWICK_ARENA_HDR;
}

/* Allocate GPU-visible memory (16-byte aligned). NULL means "use malloc". */
uint64_t g_arena_alloc_ns;   /* prof: time inside arena_alloc */
uint64_t g_arena_free_ns;    /* prof: time inside arena_free  */
uint64_t g_arena_hot_hits;   /* prof: exact-size LIFO hits    */
uint64_t g_arena_hot_misses; /* prof: exact-size LIFO misses  */
uint64_t g_arena_grow_ns;     /* prof: time in the slow paths  */
uint64_t g_arena_grows;       /* prof: arena_grow calls        */
uint64_t g_arena_hot_ns;       /* prof: time in the LIFO hit path */
/* prof: time inside arena_alloc / arena_free, in NANOSECONDS.
 * mach_absolute_time() is NOT nanoseconds on this hardware -- the timebase
 * here is 125/3, so using the raw value under-reports by 41.7x (which is how
 * a 43 ms/step allocator once measured as 1.7 ms). Convert, always. */
static uint64_t arena_ticks(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (uint64_t)((double)mach_absolute_time() * (double)tb.numer /
                      (double)tb.denom);
}
static void *arena_alloc_inner(size_t need);
/* The arena's free list, hot LIFOs and bump pointer are shared mutable state.
 * While there was one generation at a time the only concurrency was the
 * reader pool, which does not allocate; with several slots, two threads can
 * call this at once and a bump-plus-freelist-pop is not atomic. One mutex
 * around alloc and free is the whole cost -- the critical section is a few
 * hundred ns against a ~0.6 ms arena call. */
static pthread_mutex_t g_arena_mtx = PTHREAD_MUTEX_INITIALIZER;

void *cwick_metal_arena_alloc(size_t bytes) {
    if (!g_pso || bytes == 0) return NULL;
    size_t need = round_up(bytes + CWICK_ARENA_HDR, CWICK_ARENA_PAGE);
    if (need < bytes) return NULL;             /* overflow */
    uint64_t _ta = arena_ticks();
    pthread_mutex_lock(&g_arena_mtx);
    void *r = arena_alloc_inner(need);
    pthread_mutex_unlock(&g_arena_mtx);
    __atomic_fetch_add(&g_arena_alloc_ns, arena_ticks() - _ta, __ATOMIC_RELAXED);
    return r;
}

static void *arena_alloc_inner(size_t need) {
    /* Exact-size LIFO first: this is the path ~550 times per decode step. */
    if (need <= CWICK_HOT_MAX) {
        size_t b = (need / CWICK_ARENA_PAGE) & (CWICK_HOT_BINS - 1u);
        uint64_t _th = arena_ticks();
        for (int i = 0; i < g_arena_n; i++) {
            cwick_arena *a = &g_arenas[i];
            if (a->hot_len[b] == need && a->hot[b]) {
                cwick_fb *n = a->hot[b];
                a->hot[b] = n->next;
                size_t off = n->off;
                free(n);
                g_arena_hot_hits++;
                g_arena_hot_ns += arena_ticks() - _th;
                return arena_block(a, off, need);
            }
        }
        g_arena_hot_misses++;
    }
    /* first fit across the free lists */
    uint64_t _tg = arena_ticks();
    for (int i = 0; i < g_arena_n; i++) {
        cwick_fb **pp = &g_arenas[i].freelist;
        while (*pp) {
            if ((*pp)->len >= need) {
                size_t off = (*pp)->off;
                (*pp)->off += need;
                (*pp)->len -= need;
                if ((*pp)->len == 0) {
                    cwick_fb *dead = *pp;
                    *pp = dead->next;
                    free(dead);
                }
                return arena_block(&g_arenas[i], off, need);
            }
            pp = &(*pp)->next;
        }
    }
    /* bump from an arena that still has room */
    for (int i = 0; i < g_arena_n; i++) {
        if (g_arenas[i].len - g_arenas[i].bump >= need) {
            size_t off = g_arenas[i].bump;
            g_arenas[i].bump += need;
            return arena_block(&g_arenas[i], off, need);
        }
    }
    g_arena_grow_ns += arena_ticks() - _tg;
    g_arena_grows++;
    if (!arena_grow(need)) return NULL;
    cwick_arena *a = &g_arenas[g_arena_n - 1];
    size_t off = a->bump;
    a->bump += need;
    return arena_block(a, off, need);
}

/* Return a block to its arena's free list, coalescing with neighbours.
 * Returns 1 if the pointer was arena-owned. */
static int arena_free_inner(void *p);
int cwick_metal_arena_free(void *p) {
    if (!p) return 0;
    uint64_t _tf = arena_ticks();
    pthread_mutex_lock(&g_arena_mtx);
    int r = arena_free_inner(p);
    pthread_mutex_unlock(&g_arena_mtx);
    __atomic_fetch_add(&g_arena_free_ns, arena_ticks() - _tf, __ATOMIC_RELAXED);
    return r;
}

static int arena_free_inner(void *p) {
    if (!p) return 0;
    uintptr_t addr = (uintptr_t)p;
    for (int i = 0; i < g_arena_n; i++) {
        cwick_arena *a = &g_arenas[i];
        if (addr < (uintptr_t)a->base || addr >= (uintptr_t)(a->base + a->len))
            continue;
        size_t off = addr - (uintptr_t)a->base;
        if (off < CWICK_ARENA_HDR) return 0;    /* not one of our blocks */
        off -= CWICK_ARENA_HDR;
        size_t len = *((size_t *)(void *)(a->base + off));
        if (len == 0 || off + len > a->len) return 0;

        /* Exact-size LIFO when the block is one the cache churns: O(1), no
         * walk, no coalesce. The block stays out of the general list, which
         * is fine because nothing asks for that exact size any other way. */
        if (len <= CWICK_HOT_MAX) {
            size_t b = (len / CWICK_ARENA_PAGE) & (CWICK_HOT_BINS - 1u);
            if (a->hot_len[b] == 0 || a->hot_len[b] == len) {
                cwick_fb *node = malloc(sizeof(cwick_fb));
                if (node) {
                    node->off = off;
                    node->len = len;
                    node->next = a->hot[b];
                    a->hot[b] = node;
                    a->hot_len[b] = len;
                    return 1;
                }
            }
        }

        cwick_fb **pp = &a->freelist;
        cwick_fb  *prev = NULL;
        while (*pp && (*pp)->off < off) { prev = *pp; pp = &(*pp)->next; }
        cwick_fb *node = malloc(sizeof(cwick_fb));
        if (!node) return 1;                   /* leak the block; stay safe */
        node->off = off;
        node->len = len;
        node->next = *pp;
        *pp = node;
        /* coalesce with the following block, then with the preceding one */
        while (node->next && node->off + node->len == node->next->off) {
            cwick_fb *dead = node->next;
            node->len += dead->len;
            node->next = dead->next;
            free(dead);
        }
        if (prev && prev->off + prev->len == node->off) {
            prev->len += node->len;
            prev->next = node->next;
            free(node);
        }
        return 1;
    }
    return 0;
}

size_t cwick_metal_arena_bytes(void) { return g_arena_bytes; }

/* ------------------------------------------------------------------ */
/* No-copy views over mapped (resident) weights                        */
/* ------------------------------------------------------------------ */
/* The resident spine is mmap'd and its pages are already unified memory
 * the GPU can read, so a BF16 projection can be bound with
 * newBufferWithBytesNoCopy instead of uploading 64-134 MiB. But creating
 * that buffer is expensive, and doing it *per call* cost more than the
 * scalar GEMV it was meant to replace (measured: the whole attention phase
 * stayed at ~2.5 s/step even with the backend up). So the mapped model is
 * wrapped once at load and the result cached, so each tensor pays the wrap
 * exactly once per process. */
typedef struct {
    uintptr_t        addr;     /* page-aligned base of the mapping window */
    size_t           len;
    size_t           lead;     /* bytes from addr to the tensor's data */
    id<MTLBuffer>    buf;
} cwick_view;

static cwick_view *g_views;
static int        g_view_n, g_view_cap;
static int        g_view_hint = -1;

/* Find or create a cached no-copy view covering [p, p+len).
 *
 * CONTRACT: *buf must be initialised to nil by the caller. These helpers
 * store through an `id<MTLBuffer> __strong *` out-param, and a strong store
 * RELEASES the value already there. ARC cannot tell that a stack slot the
 * caller never initialised holds garbage (it cannot see through the
 * pointer), so an uninitialised caller slot means a wild objc_release --
 * which showed up as a rare EXC_BAD_ACCESS inside objc_release, roughly one
 * run in five, at the first bf16 or fp8 GEMV of the process. Every call
 * site below now passes a nil-initialised buffer; keep it that way. */
static int view_of(const void *p, size_t len, id<MTLBuffer> __strong *buf,
                   size_t *off) {
    uintptr_t raw = (uintptr_t)p;
    const uintptr_t page = 4096u;
    uintptr_t base = raw & ~(page - 1u);
    size_t lead = (size_t)(raw - base);
    /* newBufferWithBytesNoCopy requires a page-multiple length; handing it a
     * ragged size makes the wrap unreliable (and the GPU then reads past the
     * end of what was adopted). */
    size_t need = ((len + lead + page - 1u) / page) * page;

    if (g_view_hint >= 0 && g_view_hint < g_view_n) {
        cwick_view *v = &g_views[g_view_hint];
        if (raw >= v->addr && raw + len <= v->addr + v->len) {
            *buf = v->buf; *off = raw - v->addr;
            return 1;
        }
    }
    for (int i = 0; i < g_view_n; i++) {
        cwick_view *v = &g_views[i];
        if (raw >= v->addr && raw + len <= v->addr + v->len) {
            *buf = v->buf; *off = raw - v->addr;
            g_view_hint = i;
            return 1;
        }
    }
    /* Not wrapped yet: do it once and keep it. */
    /* Prefault before handing the region to the GPU. A no-copy buffer requires
     * its backing pages to be resident; a weight only the GPU ever reads may
     * never have been touched by the CPU, and the GPU page table then lacks the
     * mapping -- a rare, timing dependent SIGSEGV inside the kernel rather than
     * a clean error. This belongs to the wrap, not to the call: one volatile
     * read per 4 KiB page is a TLB miss each, which over a 131 MB projection is
     * milliseconds paid again on every token. */
    {
        volatile const unsigned char *vp = (volatile const unsigned char *)base;
        unsigned char sink = 0;
        /* Only the pages that actually hold the tensor: `need` is rounded UP
         * to a page, and a tensor that ends at the end of a shard file makes
         * that tail page fall outside the mapping. Reading it there is a
         * SIGBUS, not a clean failure. */
        size_t touch = lead + len;
        for (size_t o = 0; o < touch; o += (size_t)page) sink |= vp[o];
        sink |= vp[touch - 1];
        (void)sink;
    }
    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)base
                                              length:need
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
    if (!b) return 0;
    if (g_view_n == g_view_cap) {
        int cap = g_view_cap ? g_view_cap * 2 : 64;
        cwick_view *nv = realloc(g_views, (size_t)cap * sizeof(cwick_view));
        if (!nv) return 0;
        g_views = nv;
        g_view_cap = cap;
    }
    cwick_view *v = &g_views[g_view_n];
    /* ARC releases the previous value of v->buf before storing the new one,
     * and a slot past the old g_view_n is fresh realloc memory holding
     * garbage -- releasing it is a wild release. This is the same crash the
     * arena hit (see the memset in arena_grow): it surfaced as SIGBUS/SIGSEGV
     * inside objc_release under cwick_metal_gemv_bf16 during prefill, and it
     * only fired once the view cache outgrew its first 64 entries, which is
     * why short prompts looked fine. Zero the slot on purpose. */
    memset((void *)v, 0, sizeof(*v));   /* cast: ARC field, zeroed on purpose */
    v->addr = base; v->len = need; v->lead = lead; v->buf = b;
    g_view_hint = g_view_n;
    g_view_n++;
    *buf = b; *off = lead;
    return 1;
}

/* Does [p, p+len) live inside one of our arenas? */
void cwick_metal_adopt_bridge(const void *base, size_t len) {
    if (!g_dev || !base || !len) return;
    id<MTLBuffer> b = nil;
    size_t off = 0;
    (void)view_of(base, len, &b, &off);
}

static int arena_view(const void *p, size_t len, id<MTLBuffer> __strong *buf, size_t *off) {
    uintptr_t addr = (uintptr_t)p;
    if (g_hint >= 0 && g_hint < g_arena_n) {
        cwick_arena *a = &g_arenas[g_hint];
        if (addr >= (uintptr_t)a->base && addr + len <= (uintptr_t)(a->base + a->len)) {
            *buf = a->buf;
            *off = addr - (uintptr_t)a->base;
            return 1;
        }
    }
    for (int i = 0; i < g_arena_n; i++) {
        cwick_arena *a = &g_arenas[i];
        if (addr >= (uintptr_t)a->base && addr + len <= (uintptr_t)(a->base + a->len)) {
            *buf = a->buf;
            *off = addr - (uintptr_t)a->base;
            g_hint = i;
            return 1;
        }
    }
    return 0;
}

/* Grow-or-return a persistent scratch buffer. */
/* KV views for the prefill attention kernel.
 *
 * view_of() adopts a whole buffer, which for the attention means the entire
 * capacity: at --context 262144 that is 537 MB per full-attention layer, 5.4 GB
 * across the ten of them. Metal charges that per dispatch: the kernel itself
 * runs 7-8 ms, but waitUntilCompleted took 62 ms per call and the same binary
 * with --context 8192 (33 MB per layer) took 8.6 ms. Only the populated prefix
 * is ever read -- `nkeys = pos + n` bounds the kernel -- so adopt a geometric
 * window that starts at the populated rows and grows by powers of two. One
 * wrap per doubling, at most nine over a 262144-token session, instead of a
 * 537 MB adoption for the whole run.
 *
 * The cache is keyed by address, so each layer keeps its own window; the
 * smallest window that covers the request is used, which is what makes the
 * per-dispatch cost follow the live context rather than the capacity. */
#define KAP_SLOTS 256
typedef struct {
    const void *addr;
    size_t len;
    id<MTLBuffer> __strong buf;
} kap_view;
static kap_view g_kap[KAP_SLOTS];
static int g_kap_n;

static id<MTLBuffer> kap_view_of(const void *p, size_t need, size_t cap_bytes,
                                 size_t *off) {
    const uintptr_t page = 4096u;
    const uintptr_t raw = (uintptr_t)p;
    const uintptr_t base = raw & ~(page - 1u);
    const size_t lead = (size_t)(raw - base);
    size_t want = ((need + lead + page - 1u) / page) * page;
    if (want > cap_bytes) want = cap_bytes;

    int best = -1;
    for (int i = 0; i < g_kap_n; i++) {
        kap_view *v = &g_kap[i];
        if (v->addr != (const void *)base || v->len < want) continue;
        if (best < 0 || v->len < g_kap[best].len) best = i;
    }
    if (best >= 0) { *off = lead; return g_kap[best].buf; }

    size_t grow = page;
    while (grow < want) grow <<= 1;
    if (grow > cap_bytes) grow = cap_bytes;
    if (grow < want) grow = want;

    /* Prefault the pages this window adopts. A no-copy buffer needs resident
     * backing; the rows past the live context are mapped but never touched. */
    {
        volatile const unsigned char *vp = (volatile const unsigned char *)base;
        unsigned char sink = 0;
        for (size_t o = 0; o < grow; o += (size_t)page) sink |= vp[o];
        sink |= vp[grow - 1];
        (void)sink;
    }
    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)base
                                              length:grow
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
    if (!b) return nil;
    int slot = -1;
    for (int i = 0; i < g_kap_n; i++)
        if (g_kap[i].addr == (const void *)base &&
            (slot < 0 || g_kap[i].len > g_kap[slot].len))
            slot = i;
    if (slot < 0) {
        if (g_kap_n < KAP_SLOTS) slot = g_kap_n++;
        else {
            /* Replace the smallest window overall so a long session does not
             * keep stale views alive for every layer it has touched. */
            slot = 0;
            for (int i = 1; i < g_kap_n; i++)
                if (g_kap[i].len < g_kap[slot].len) slot = i;
        }
    }
    g_kap[slot].buf = nil;
    memset((void *)&g_kap[slot], 0, sizeof(g_kap[slot]));  /* ARC field */
    g_kap[slot].addr = (const void *)base;
    g_kap[slot].len = grow;
    g_kap[slot].buf = b;
    *off = lead;
    return b;
}

static id<MTLBuffer> scratch(id<MTLBuffer> __strong *slot, size_t *cap, size_t need) {
    if (*slot && *cap >= need) return *slot;
    size_t want = *cap ? *cap * 2 : round_up(need, CWICK_ARENA_PAGE);
    if (want < need) want = need;
    id<MTLBuffer> b = [g_dev newBufferWithLength:want
                                         options:MTLResourceStorageModeShared];
    if (!b) return nil;
    *slot = b;
    *cap = want;
    return b;
}

/* ------------------------------------------------------------------ */
/* Batched GEMV                                                        */
/* ------------------------------------------------------------------ */
/* One dispatch per expert matrix is launch-bound, not bandwidth-bound.
 * CWICK_METAL_TIME on this machine reports the split directly:
 *
 *   T enc=5-28us commit=3-11us wait=295-724us gpu=105-123us
 *
 * so ~105 us of GPU work is wrapped in ~330-570 us of round trip, and a
 * decode step issues 1080 of them -- the launch overhead alone is the GEMV
 * phase.
 *
 * The routed group has exactly two waves: gate and up are independent, down
 * consumes both. Encoding one wave into a single command buffer turns 24
 * round trips per layer into 2, and 1080 per step into 84. Same kernels,
 * same arithmetic, same answers. */

#define CWICK_ARGS_STRIDE 256u   /* Metal buffer-binding alignment, roomy */

typedef struct {
    id<MTLBuffer> b;
    size_t        off;
    void         *dst;
    size_t        bytes;
} cwick_bcopy;

struct cwick_batch_s {
    id<MTLCommandBuffer>           cb;
    id<MTLComputeCommandEncoder>   enc;
    id<MTLBuffer>                  args;     /* cwick_metal_gemv_args array */
    NSUInteger                     args_cap; /* in entries                */
    NSUInteger                     args_n;
    id<MTLBuffer>                  bx, bo;   /* x and out staging         */
    size_t                         bx_cap, bo_cap;
    size_t                         bx_used, bo_used;
    id<MTLBuffer>                  pz;      /* expert table for gemm_z   */
    size_t                         pz_cap;  /* bytes                     */
    cwick_bcopy                    *cp;
    int                            ncp, cpcap;
    int                            bad;
};

/* One batch per generation slot.
 *
 * This was a single static with the comment "reused: decode is sequential",
 * and that was true while the server ran one generation at a time. With more
 * than one slot, two threads would take the same struct: each `begin` resets
 * bx_used/args_n and each `add` appends, so the second one would silently
 * truncate the first one's dispatch list and encode a command buffer over
 * buffer offsets that are being rewritten underneath it.
 *
 * Concurrency was measured to be worth it (two independent server processes
 * served two requests in 226 s against 334 s serially,
 * 1.48x), so the batch is now indexed by slot. `slot` is clamped, which keeps
 * every existing single-slot caller working unchanged. */
#define CWICK_METAL_BATCH_SLOTS 4
static struct cwick_batch_s *g_batch[CWICK_METAL_BATCH_SLOTS];

static int batch_reserve(struct cwick_batch_s *b, size_t xb, size_t ob,
                         size_t *xoff, size_t *ooff) {
    *xoff = ((b->bx_used + 63u) & ~(size_t)63u);
    *ooff = ((b->bo_used + 63u) & ~(size_t)63u);
    size_t xneed = *xoff + xb, oneed = *ooff + ob;
    if (!b->bx || b->bx_cap < xneed) {
        size_t want = b->bx_cap ? b->bx_cap * 2 : (1u << 20);
        if (want < xneed) want = xneed;
        id<MTLBuffer> nb = [g_dev newBufferWithLength:want
                                             options:MTLResourceStorageModeShared];
        if (!nb) return 0;
        b->bx = nb; b->bx_cap = want;
    }
    if (!b->bo || b->bo_cap < oneed) {
        size_t want = b->bo_cap ? b->bo_cap * 2 : (1u << 20);
        if (want < oneed) want = oneed;
        id<MTLBuffer> nb = [g_dev newBufferWithLength:want
                                             options:MTLResourceStorageModeShared];
        if (!nb) return 0;
        b->bo = nb; b->bo_cap = want;
    }
    b->bx_used = xneed; b->bo_used = oneed;
    return 1;
}

static int cwick_metal_batch_timing(void) {
    static int c = -1;
    if (c < 0) c = getenv("CWICK_METAL_BATCH_TIME") != NULL ? 1 : 0;
    return c;
}


void *cwick_metal_batch_begin_bridge(int slot) {
    if (!g_pso || !g_queue) return NULL;
    if (slot < 0) slot = 0;
    if (slot >= (int)CWICK_METAL_BATCH_SLOTS) slot = CWICK_METAL_BATCH_SLOTS - 1;
    if (!g_batch[slot]) {
        g_batch[slot] = calloc(1, sizeof(struct cwick_batch_s));
        if (!g_batch[slot]) return NULL;
    }
    struct cwick_batch_s *b = g_batch[slot];
    b->cb = nil; b->enc = nil;
    b->args_n = 0; b->bx_used = 0; b->bo_used = 0;
    b->ncp = 0; b->bad = 0;
    return b;
}


/* One-shot diagnostics for the batch bridge. When a window is refused every
 * layer of it falls back to the CPU group, and the profile only says
 * "batch->cpu" -- which does not name the precondition that failed. Six lines
 * per process, only on refusal, so this is free in the normal case. */
static int g_mdiag_left = 6;
static void mdiag(const char *why, const void *p, size_t n) {
    if (g_mdiag_left <= 0) return;
    g_mdiag_left--;
    fprintf(stderr, "cwick: metal batch refused: %s ptr=%p len=%zu\n", why, p, n);
}

int cwick_metal_batch_gemv_bridge(void *vb, const void *w_fp8, const float *scale_inv,
                          const float *x, float *out,
                          uint32_t k, uint32_t cols, uint32_t ncb,
                          uint32_t n_rows, uint32_t stride) {
    struct cwick_batch_s *b = (struct cwick_batch_s *)vb;
    if (!b || b->bad || !w_fp8 || !x || !out || !k || !cols || !ncb) return 0;
    if (k % 128u != 0u) { b->bad = 1; return 0; }

    const size_t wbytes = (size_t)cols * k;
    const size_t sbytes = (size_t)(cols / 128u) * ncb * sizeof(float);
    /* The kernel reads xr[0..k) for each row (xr = x + row*stride), so the
     * host must copy (n_rows-1)*stride + k floats. Copying n_rows*stride was
     * fine for the prefill rows path (stride == k) but copied just 4 bytes
     * for Qwen4's expert batch (n_rows=1, stride=1), leaving the GPU to read
     * uninitialised memory -- the "second token diverges" symptom. */
    const size_t xbytes = ((size_t)(n_rows - 1) * stride + k) * sizeof(float);
    const size_t obytes = (size_t)n_rows * cols * sizeof(float);

    /* nil first: arena_view/view_of write through an `__strong *` out-param,
     * which RELEASES the old value before storing. An uninitialised stack
     * slot therefore releases garbage -- the wild objc_release that crashed
     * roughly one run in five. ARC does not track init state through a
     * pointer, so the caller has to nil it. */
    id<MTLBuffer> bw = nil, bs = nil;
    size_t woff = 0, soff = 0;
    /* The streamed expert is already in a GPU-visible arena; a cache hit is
     * too. Resident weights (the per-layer shared expert, for one) live in
     * the mmap'd spine instead, and Metal can read those pages directly as
     * well -- `view_of` wraps them with newBufferWithBytesNoCopy, so they
     * ride the batch with no copy. Only a pointer that is neither arena- nor
     * mapping-backed is refused, because that would cost an 8 MiB memcpy per
     * matrix -- which is what made the unbatched path slow.
     *
     * Refusing the mapped case was why the shared expert's three GEMVs ran on
     * the CPU: ~190 CPU fp8 GEMVs per decode step at ~335 us each. */
    if (!arena_view(w_fp8, wbytes, &bw, &woff) &&
        !view_of(w_fp8, wbytes, &bw, &woff)) {
        mdiag("weight not arena- or mapping-backed", w_fp8, wbytes);
        b->bad = 1;
        return 0;
    }
    if (scale_inv && !arena_view(scale_inv, sbytes, &bs, &soff) &&
        !view_of(scale_inv, sbytes, &bs, &soff)) {
        mdiag("scales not arena- or mapping-backed", scale_inv, sbytes);
        b->bad = 1;
        return 0;
    }

    size_t xoff = 0, ooff = 0;
    if (!batch_reserve(b, xbytes, obytes, &xoff, &ooff)) {
        mdiag("batch_reserve full", (const void *)&xbytes, xbytes + obytes);
        b->bad = 1; return 0;
    }
    memcpy((uint8_t *)b->bx.contents + xoff, x, xbytes);

    if (b->args_n >= b->args_cap) {
        NSUInteger cap = b->args_cap ? b->args_cap * 2 : 32;
        id<MTLBuffer> na = [g_dev newBufferWithLength:(size_t)cap * CWICK_ARGS_STRIDE
                                             options:MTLResourceStorageModeShared];
        if (!na) { b->bad = 1; return 0; }
        b->args = na; b->args_cap = cap;
    }
    cwick_metal_gemv_args *ap =
        (cwick_metal_gemv_args *)((uint8_t *)b->args.contents +
                                 (size_t)b->args_n * CWICK_ARGS_STRIDE);
    ap->k = k; ap->cols = cols; ap->ncb = ncb;
    ap->n_rows = n_rows; ap->stride = stride;
    ap->pad0 = ap->pad1 = ap->pad2 = 0;

    if (!b->cb) {
        b->cb = [g_queue commandBuffer];
        if (!b->cb) { b->bad = 1; return 0; }
        b->enc = cwick_concurrent_encoder(b->cb);
        if (!b->enc) { b->bad = 1; return 0; }
        [b->enc setComputePipelineState:g_pso];
    }
    NSUInteger aoff = (NSUInteger)b->args_n * CWICK_ARGS_STRIDE;
    [b->enc setBuffer:b->args offset:aoff atIndex:0];
    [b->enc setBuffer:bw  offset:woff atIndex:1];
    [b->enc setBuffer:scale_inv ? bs : nil offset:soff atIndex:2];
    [b->enc setBuffer:b->bx offset:xoff atIndex:3];
    [b->enc setBuffer:b->bo offset:ooff atIndex:4];
    fp8_dispatch(b->enc, k, cols, n_rows);

    if (b->ncp == b->cpcap) {
        int cap = b->cpcap ? b->cpcap * 2 : 32;
        cwick_bcopy *nc = realloc(b->cp, (size_t)cap * sizeof(cwick_bcopy));
        if (!nc) { b->bad = 1; return 0; }
        /* realloc hands back dirty heap for the grown region. cwick_bcopy
         * carries an ARC-strong buffer, so `nc[i].b = ...` below first RELEASES
         * whatever the slot already holds -- and on dirty heap that is a
         * garbage pointer. The release then faults inside objc_release before
         * any batch is committed. Clear the region before any ARC store runs;
         * the field-by-field writes that used to be here had exactly the
         * opposite effect of what they claimed. */
        memset((void *)(nc + b->cpcap), 0,
               (size_t)(cap - b->cpcap) * sizeof(cwick_bcopy));
        b->cp = nc; b->cpcap = cap;
    }
    b->cp[b->ncp].b = b->bo;
    b->cp[b->ncp].off = ooff;
    b->cp[b->ncp].dst = out;
    b->cp[b->ncp].bytes = obytes;
    b->ncp++;
    b->args_n++;
    return 1;
}

/* Matrix-unit variant of the entry above, for callers that already grouped
 * their rows by weight matrix: n_rows is how many tokens share this matrix,
 * and one GEMM replaces those n_rows GEMVs. Same buffer discipline -- x is
 * staged into the batch and out is copied back at end() -- so a caller can
 * mix the two leaves in one command buffer. */
int cwick_metal_batch_gemm_blk_bridge(void *vb, const void *w_fp8,
                                      const float *scale_inv,
                                      const float *x, float *out,
                                      uint32_t k, uint32_t cols, uint32_t ncb,
                                      uint32_t n_rows, uint32_t stride) {
    struct cwick_batch_s *b = (struct cwick_batch_s *)vb;
    if (!b || b->bad || !w_fp8 || !x || !out || !k || !cols || !ncb) return 0;
    if ((k % 128u) != 0u || (cols % 64u) != 0u || !g_pso_fp8blk_gemm) {
        b->bad = 1;
        return 0;
    }
    const size_t wbytes = (size_t)cols * k;
    const size_t sbytes = (size_t)((cols + 127u) / 128u) * ncb * sizeof(float);
    const size_t xbytes = ((size_t)(n_rows - 1) * stride + k) * sizeof(float);
    const size_t obytes = (size_t)n_rows * cols * sizeof(float);

    id<MTLBuffer> bw = nil, bs = nil;
    size_t woff = 0, soff = 0;
    if (!arena_view(w_fp8, wbytes, &bw, &woff) &&
        !view_of(w_fp8, wbytes, &bw, &woff)) {
        mdiag("gemm_blk weight not arena- or mapping-backed", w_fp8, wbytes);
        b->bad = 1;
        return 0;
    }
    if (scale_inv && !arena_view(scale_inv, sbytes, &bs, &soff) &&
        !view_of(scale_inv, sbytes, &bs, &soff)) {
        mdiag("gemm_blk scales not arena- or mapping-backed", scale_inv, sbytes);
        b->bad = 1;
        return 0;
    }

    size_t xoff = 0, ooff = 0;
    if (!batch_reserve(b, xbytes, obytes, &xoff, &ooff)) {
        mdiag("gemm_blk batch_reserve full", (const void *)&xbytes, xbytes + obytes);
        b->bad = 1;
        return 0;
    }
    memcpy((uint8_t *)b->bx.contents + xoff, x, xbytes);

    if (b->args_n >= b->args_cap) {
        NSUInteger cap = b->args_cap ? b->args_cap * 2 : 32;
        id<MTLBuffer> na = [g_dev newBufferWithLength:(size_t)cap * CWICK_ARGS_STRIDE
                                             options:MTLResourceStorageModeShared];
        if (!na) { b->bad = 1; return 0; }
        b->args = na; b->args_cap = cap;
    }
    cwick_metal_gemv_args *ap =
        (cwick_metal_gemv_args *)((uint8_t *)b->args.contents +
                                 (size_t)b->args_n * CWICK_ARGS_STRIDE);
    ap->k = k; ap->cols = cols; ap->ncb = ncb;
    ap->n_rows = n_rows; ap->stride = stride;
    ap->pad0 = ap->pad1 = ap->pad2 = 0;

    if (!b->cb) {
        b->cb = [g_queue commandBuffer];
        if (!b->cb) { b->bad = 1; return 0; }
        b->enc = cwick_concurrent_encoder(b->cb);
        if (!b->enc) { b->bad = 1; return 0; }
    }
    NSUInteger aoff = (NSUInteger)b->args_n * CWICK_ARGS_STRIDE;
    [b->enc setComputePipelineState:g_pso_fp8blk_gemm];
    [b->enc setBuffer:b->args offset:aoff atIndex:0];
    [b->enc setBuffer:bw  offset:woff atIndex:1];
    [b->enc setBuffer:scale_inv ? bs : nil offset:soff atIndex:2];
    [b->enc setBuffer:b->bx offset:xoff atIndex:3];
    [b->enc setBuffer:b->bo offset:ooff atIndex:4];
    /* 16-token x FP8G_NT-channel tiles, 128 threads (four simdgroups). The
     * tile width here must equal FP8G_NT in the shader. */
    [b->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((cols + 63u) / 64u),
                                             (NSUInteger)((n_rows + 15u) / 16u), 1)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (b->ncp == b->cpcap) {
        int cap = b->cpcap ? b->cpcap * 2 : 32;
        cwick_bcopy *nc = realloc(b->cp, (size_t)cap * sizeof(cwick_bcopy));
        if (!nc) { b->bad = 1; return 0; }
        memset((void *)(nc + b->cpcap), 0,
               (size_t)(cap - b->cpcap) * sizeof(cwick_bcopy));
        b->cp = nc; b->cpcap = cap;
    }
    b->cp[b->ncp].b = b->bo;
    b->cp[b->ncp].off = ooff;
    b->cp[b->ncp].dst = out;
    b->cp[b->ncp].bytes = obytes;
    b->ncp++;
    b->args_n++;
    return 1;
}

/* Host mirror of cwick_fp8z_ent in metal_shader.c. Both are 48 bytes. */
typedef struct {
    uint64_t w_off, s_off, x_off, o_off;
    uint32_t n_rows, tile, sel, pad;
} cwick_metal_blk_ent;

typedef struct {
    uint32_t k, cols, ncb, stride, n_entries, pad0, pad1, pad2;
} cwick_metal_blk_hdr;

int cwick_metal_adopt_range(const void *addr, size_t len) {
    if (!addr || !len) return 0;
    id<MTLBuffer> __strong b = nil;
    size_t off = 0;
    int ok = view_of(addr, len, &b, &off);
    b = nil;
    return ok;
}

static int blk_x_in_window(const void *p, size_t len,
                           const void *base, size_t base_len) {
    uintptr_t a = (uintptr_t)p, b = (uintptr_t)base;
    return a >= b && (a - b) <= base_len && len <= base_len - (a - b);
}

/* One dispatch for every (expert, row tile) pair. The per-expert form above
 * issues A*2 dispatches per layer (gate+up, then down) and A is 256 here; on
 * an 8-column expert that is eight threadgroups per dispatch, so the GPU is
 * mostly idle between launches. This form walks a host-built table on grid.z
 * and puts thousands of threadgroups in two launches instead.
 *
 * Only one z call may live in a batch: the table is a per-batch scratch that
 * the next call would overwrite before the GPU has run the first one. */
int cwick_metal_batch_gemm_blk_x(void *vb,
                                 const void *w0, size_t w0_len,
                                 const void *s0, size_t s0_len,
                                 const void *w1, size_t w1_len,
                                 const void *s1, size_t s1_len,
                                 const float *x, size_t x_elems,
                                 float *out, size_t out_elems,
                                 const cwick_metal_blk_desc *d, int n) {
    struct cwick_batch_s *b = (struct cwick_batch_s *)vb;
    if (!b || b->bad || !d || n <= 0 || !w0 || !w0_len || !s0 || !s0_len ||
        !x || !out || !g_pso_fp8z_gemm) {
        if (b) b->bad = 1;
        return 0;
    }
    const uint32_t k = d[0].k, cols = d[0].cols;
    const uint32_t ncb = d[0].ncb, stride = d[0].stride;
    if (!k || !cols || !ncb || !stride || (k % 128u) || (cols % 64u)) {
        b->bad = 1;
        return 0;
    }
    size_t ntiles = 0;
    for (int i = 0; i < n; i++) {
        if (d[i].k != k || d[i].cols != cols || d[i].ncb != ncb ||
            d[i].stride != stride || !d[i].n_rows || d[i].sel > 1u) {
            b->bad = 1;
            return 0;
        }
        ntiles += ((size_t)d[i].n_rows + 15u) / 16u;
    }
    if (!ntiles || ntiles > 65535u) { b->bad = 1; return 0; }
    const void *bw = w1 ? w1 : w0, *bs = s1 ? s1 : s0;
    const size_t bwl = w1 ? w1_len : w0_len, bsl = s1 ? s1_len : s0_len;
    const size_t wb = (size_t)k * cols;
    const size_t sb = ((size_t)(cols + 127u) / 128u) * ncb * sizeof(float);

    id<MTLBuffer> __strong mw0 = nil, ms0 = nil, mw1 = nil, ms1 = nil;
    size_t ow0 = 0, os0 = 0, ow1 = 0, os1 = 0;
    int ok = view_of(w0, w0_len, &mw0, &ow0) &&
             view_of(s0, s0_len, &ms0, &os0) &&
             (!w1 || view_of(w1, w1_len, &mw1, &ow1)) &&
             (!s1 || view_of(s1, s1_len, &ms1, &os1));
    if (ok) for (int i = 0; i < n; i++) {
        const void *wp = d[i].sel ? bw : w0;
        const void *sp = d[i].sel ? bs : s0;
        const size_t wl = d[i].sel ? bwl : w0_len;
        const size_t sl = d[i].sel ? bsl : s0_len;
        if (!blk_x_in_window(d[i].w, wb, wp, wl) ||
            !blk_x_in_window(d[i].s, sb, sp, sl)) { ok = 0; break; }
    }
    if (!ok) {
        mdiag("gemm_blk_x weight/scale outside bound windows", w0, w0_len);
        b->bad = 1;
        return 0;
    }
    /* Metal dislikes a nil slot even when no entry selects it. */
    if (!w1) mw1 = mw0;
    if (!s1) ms1 = ms0;
    /* The buffer's contents begin at the page base, `ow` bytes before the
     * window address handed to us. Folding that into every entry lets all
     * buffers bind at offset 0 and keeps w0/w1 symmetric. */
    const uintptr_t w0base = (uintptr_t)w0 - ow0;
    const uintptr_t s0base = (uintptr_t)s0 - os0;
    const uintptr_t w1base = (uintptr_t)bw - (w1 ? ow1 : ow0);
    const uintptr_t s1base = (uintptr_t)bs - (s1 ? os1 : os0);

    const size_t xbytes = x_elems * sizeof(float);
    const size_t obytes = out_elems * sizeof(float);
    size_t xoff = 0, ooff = 0;
    if (!batch_reserve(b, xbytes, obytes, &xoff, &ooff)) {
        mdiag("gemm_blk_x batch_reserve full", (const void *)&xbytes,
              xbytes + obytes);
        b->bad = 1;
        return 0;
    }
    memcpy((uint8_t *)b->bx.contents + xoff, x, xbytes);

    id<MTLBuffer> tab = scratch(&b->pz, &b->pz_cap,
                                ntiles * sizeof(cwick_metal_blk_ent));
    if (!tab) { b->bad = 1; return 0; }
    cwick_metal_blk_ent *ents = (cwick_metal_blk_ent *)tab.contents;
    size_t ti = 0;
    for (int i = 0; i < n; i++) {
        const uintptr_t wb0 = d[i].sel ? w1base : w0base;
        const uintptr_t sb0 = d[i].sel ? s1base : s0base;
        const int tiles = (int)((d[i].n_rows + 15u) / 16u);
        for (int t = 0; t < tiles; t++) {
            ents[ti].w_off = (uintptr_t)d[i].w - wb0;
            ents[ti].s_off = (uintptr_t)d[i].s - sb0;
            ents[ti].x_off = d[i].x_off;
            ents[ti].o_off = d[i].o_off;
            ents[ti].n_rows = d[i].n_rows;
            ents[ti].tile = (uint32_t)t;
            ents[ti].sel = d[i].sel;
            ents[ti].pad = 0;
            ti++;
        }
    }
    cwick_metal_blk_hdr h = { k, cols, ncb, stride, (uint32_t)ntiles, 0, 0, 0 };
    if (!b->cb) {
        b->cb = [g_queue commandBuffer];
        if (!b->cb) { b->bad = 1; return 0; }
        b->enc = cwick_concurrent_encoder(b->cb);
        if (!b->enc) { b->bad = 1; return 0; }
    }
    [b->enc setComputePipelineState:g_pso_fp8z_gemm];
    [b->enc setBytes:&h length:sizeof(h) atIndex:0];
    [b->enc setBuffer:tab offset:0 atIndex:1];
    [b->enc setBuffer:mw0 offset:0 atIndex:2];
    [b->enc setBuffer:ms0 offset:0 atIndex:3];
    [b->enc setBuffer:b->bx offset:xoff atIndex:4];
    [b->enc setBuffer:b->bo offset:ooff atIndex:5];
    [b->enc setBuffer:mw1 offset:0 atIndex:6];
    [b->enc setBuffer:ms1 offset:0 atIndex:7];
    [b->enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((cols + 63u) / 64u),
                                             1, (NSUInteger)ntiles)
           threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (b->ncp == b->cpcap) {
        int cap = b->cpcap ? b->cpcap * 2 : 32;
        cwick_bcopy *nc = realloc(b->cp, (size_t)cap * sizeof(cwick_bcopy));
        if (!nc) { b->bad = 1; return 0; }
        memset((void *)(nc + b->cpcap), 0,
               (size_t)(cap - b->cpcap) * sizeof(cwick_bcopy));
        b->cp = nc; b->cpcap = cap;
    }
    b->cp[b->ncp].b = b->bo;
    b->cp[b->ncp].off = ooff;
    b->cp[b->ncp].dst = out;
    b->cp[b->ncp].bytes = obytes;
    b->ncp++;
    return 1;
}

int cwick_metal_batch_end_bridge(void *vb) {    struct cwick_batch_s *b = (struct cwick_batch_s *)vb;
    if (!b) return 0;
    if (b->bad || !b->cb) { mdiag("end: window already bad or no command buffer", vb, 0); b->bad = 1; return 0; }
    double _t0 = 0, _t1 = 0, _t2 = 0;
    if (cwick_metal_batch_timing()) _t0 = cwick_metal_now_s();
    [b->enc endEncoding];
    b->enc = nil;
    if (cwick_metal_batch_timing()) _t1 = cwick_metal_now_s();
    [b->cb commit];
    [b->cb waitUntilCompleted];
    if (cwick_metal_batch_timing()) _t2 = cwick_metal_now_s();
    int ok = (b->cb.status == MTLCommandBufferStatusCompleted && !b->cb.error);
    if (cwick_metal_batch_timing())
        fprintf(stderr, "B n=%d enc=%.1fus commit+wait=%.1fus gpu=%.1fus "
                        "bx=%zu bo=%zu\n",
                b->ncp, (_t1 - _t0) * 1e6, (_t2 - _t1) * 1e6,
                (cwick_cb_end(b->cb) - cwick_cb_start(b->cb)) * 1e6,
                b->bx_used, b->bo_used);
    b->cb = nil;
    if (!ok) {
        mdiag(b->cb.error ? "command buffer error" : "command buffer status != completed",
              vb, (size_t)b->ncp);
        b->bad = 1; return 0;
    }
    /* Copy each result out of the buffer it was actually written into, not out
     * of b->bo. A batch that outgrows the 1 MiB staging default replaces it
     * mid-flight, and every entry registered before that growth still lives in
     * the retired buffer: reading the current one at the same offsets returns
     * the new buffer's zeroed prefix. That showed up as the first 1021 of 1800
     * expert rows arriving as exact zeros -- and only on batches large enough
     * to grow, which is why the single-dispatch probes never saw it. The
     * retired buffers stay alive because the command buffer retains every
     * resource bound to its encoders (retainedReferences defaults to YES). */
    for (int i = 0; i < b->ncp; i++)
        memcpy(b->cp[i].dst, (uint8_t *)b->cp[i].b.contents + b->cp[i].off,
               b->cp[i].bytes);
    return 1;
}

void cwick_metal_batch_abort_bridge(void *vb) {
    struct cwick_batch_s *b = (struct cwick_batch_s *)vb;
    if (!b) return;
    if (b->enc) { [b->enc endEncoding]; b->enc = nil; }
    b->cb = nil;
    b->bad = 1;   /* results are unusable; caller redoes the group on CPU */
}

/* ------------------------------------------------------------------ */
/* The GEMV itself                                                     */
/* ------------------------------------------------------------------ */

/* Run one FP8-E4M3 GEMV on the GPU:
 *   out[c] = sum_j x[j] * W[c][j] * inv_scale[block(c,j)]
 * W is [cols, k] row-major uint8 E4M3; scale_inv is [cols/128, ncb] f32
 * (128 output rows share one scale block, ncb == k/128).
 * Returns 0 unless the whole dispatch completed. */
int cwick_metal_gemv_fp8(const void *w_fp8, const float *scale_inv,
                        const float *x, float *out,
                        uint32_t k, uint32_t cols, uint32_t ncb,
                        uint32_t n_rows, uint32_t stride) {
    if (!g_pso) return 0;

    const size_t wbytes = (size_t)cols * k;             /* E4M3 bytes */
    /* scale_inv layout is [cols/128, ncb] f32 (128 output rows share one
     * scale block), NOT [cols, ncb] -- the on-disk shape is [16, 32] for a
     * 2048-wide expert, i.e. 2 KiB, not 256 KiB. Reading cols*ncb here was
     * the prefill segfault (256 KiB read of a 2 KiB buffer). */
    const size_t sbytes = (size_t)(cols / 128u) * ncb * sizeof(float);
    /* The kernel reads xr[0..k) for each row (xr = x + row*stride), so the
     * host must copy (n_rows-1)*stride + k floats. Copying n_rows*stride was
     * fine for the prefill rows path (stride == k) but copied just 4 bytes
     * for Qwen4's expert batch (n_rows=1, stride=1), leaving the GPU to read
     * uninitialised memory -- the "second token diverges" symptom. */
    const size_t xbytes = ((size_t)(n_rows - 1) * stride + k) * sizeof(float);
    const size_t obytes = (size_t)n_rows * cols * sizeof(float);

    @autoreleasepool {
        /* nil first, see the out-param release note in the batch bridge. */
        id<MTLBuffer> bw = nil, bs = nil;
        size_t woff = 0, soff = 0;

        /* Zero-copy fast path: the weights the stream reader just pulled off
         * the SSD are already in an arena the GPU can address. */
        int w_zero = arena_view(w_fp8, wbytes, &bw, &woff);
        int s_zero = w_zero ? arena_view(scale_inv, sbytes, &bs, &soff) : 0;

        if (!w_zero) {
            bw = scratch(&g_scratch_w, &g_scratch_w_cap, wbytes);
            if (!bw) return 0;
            memcpy(bw.contents, w_fp8, wbytes);
        }
        if (!s_zero) {
            bs = scratch(&g_scratch_s, &g_scratch_s_cap, sbytes);
            if (!bs) return 0;
            memcpy(bs.contents, scale_inv, sbytes);
        }

        id<MTLBuffer> bx = scratch(&g_bx, &g_bx_cap, xbytes);
        id<MTLBuffer> bo = scratch(&g_bo, &g_bo_cap, obytes);
        if (!bx || !bo) return 0;
        memcpy(bx.contents, x, xbytes);

        cwick_metal_gemv_args args;
        args.k = k; args.cols = cols; args.ncb = ncb;
        args.n_rows = n_rows; args.stride = stride;
        args.pad0 = args.pad1 = args.pad2 = 0;

        double _t0 = 0, _t1 = 0, _t2 = 0, _t3 = 0;
        if (getenv("CWICK_METAL_TIME")) _t0 = cwick_metal_now_s();
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bw offset:woff atIndex:1];   /* weights (E4M3 bytes) */
        [enc setBuffer:bs offset:soff atIndex:2];   /* scale_inv */
        [enc setBuffer:bx offset:0 atIndex:3];      /* x */
        [enc setBuffer:bo offset:0 atIndex:4];      /* out */

        fp8_dispatch(enc, k, cols, n_rows);
        [enc endEncoding];
        if (getenv("CWICK_METAL_TIME")) _t1 = cwick_metal_now_s();
        [cb commit];
        if (getenv("CWICK_METAL_TIME")) _t2 = cwick_metal_now_s();
        [cb waitUntilCompleted];
        if (getenv("CWICK_METAL_TIME")) _t3 = cwick_metal_now_s();
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;

        memcpy(out, bo.contents, obytes);
        if (getenv("CWICK_METAL_TIME")) {
            fprintf(stderr, "T enc=%.1fus commit=%.1fus wait=%.1fus gpu=%.1fus\n",
                    (_t1-_t0)*1e6, (_t2-_t1)*1e6, (_t3-_t2)*1e6,
                    (cwick_cb_end(cb) - cwick_cb_start(cb))*1e6);
        }
    }
    return 1;
}

/* BF16 linear GEMV for resident/mapped weights. The old CPU path dequoted a
 * whole [rows, k] matrix to fp32 before every SGEMV; this kernel reads the
 * checkpoint's BF16 directly and shares the same unified-memory pages. */
int cwick_metal_gemv_bf16(const void *w_bf16, const float *x, float *out,
                         uint32_t k, uint32_t cols) {
    if (!g_pso_bf16 || !w_bf16 || !x || !out || !k || !cols) return 0;
    const size_t wbytes = (size_t)cols * k * sizeof(uint16_t);
    const size_t xbytes = (size_t)k * sizeof(float);
    const size_t obytes = (size_t)cols * sizeof(float);

    @autoreleasepool {
        /* nil first: arena_view/view_of release the out-param's old value. */
        id<MTLBuffer> bw = nil;
        size_t woff = 0;
        if (!arena_view(w_bf16, wbytes, &bw, &woff) &&
            !view_of(w_bf16, wbytes, &bw, &woff)) {
            /* Last resort (a mapping Metal refuses to adopt): one scratch
             * upload. Slow, so it is worth knowing about -- CWICK_METAL_TIME
             * reports the per-dispatch breakdown. */
            bw = scratch(&g_scratch_w, &g_scratch_w_cap, wbytes);
            if (!bw) return 0;
            memcpy(bw.contents, w_bf16, wbytes);
        }
        id<MTLBuffer> bx = scratch(&g_bx, &g_bx_cap, xbytes);
        id<MTLBuffer> bo = scratch(&g_bo, &g_bo_cap, obytes);
        if (!bx || !bo) return 0;
        memcpy(bx.contents, x, xbytes);

        NSUInteger tpt = g_tpt ? g_tpt : 256;
        if (tpt < 32) tpt = 32;
        if (tpt > 1024) tpt = 1024;
        NSUInteger nsg = tpt / 32;
        if (nsg > cols) nsg = cols;
        if (nsg < 1) nsg = 1;
        tpt = nsg * 32;
        /* Each simdgroup computes one distinct output row, so the grid is
         * ceil(cols / nsg) threadgroups and every row is covered exactly
         * once. The kernel used to take its row from gid.y alone, which
         * computed only every nsg-th row and left the rest of `out` holding
         * whatever the staging buffer had in it. */
        cwick_metal_bf16_args args = { k, cols, (uint32_t)nsg, 0, 0 };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_bf16];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bw offset:woff atIndex:1];
        [enc setBuffer:bx offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, (cols + nsg - 1) / nsg, 1)
            threadsPerThreadgroup:MTLSizeMake(tpt, 1, 1)];
        [enc endEncoding];
        double _t0 = 0, _t1 = 0, _t2 = 0;
        if (getenv("CWICK_METAL_TIME")) _t0 = cwick_metal_now_s();
        [cb commit];
        if (getenv("CWICK_METAL_TIME")) _t1 = cwick_metal_now_s();
        [cb waitUntilCompleted];
        if (getenv("CWICK_METAL_TIME")) _t2 = cwick_metal_now_s();
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, bo.contents, obytes);
        if (getenv("CWICK_METAL_TIME"))
            fprintf(stderr, "Tb enc=%.1fus commit=%.1fus wait=%.1fus gpu=%.1fus k=%u cols=%u\n",
                    (_t1-_t0)*1e6, (_t2-_t1)*1e6,
                    (_t2-_t1)*1e6 - (cwick_cb_end(cb) - cwick_cb_start(cb))*1e6,
                    (cwick_cb_end(cb) - cwick_cb_start(cb))*1e6, k, cols);
    }
    return 1;
}

/* ---- FP8 linear with a per-output-row scale -------------------------
 * A checkpoint can quantise channel-wise (one scale per output row, shape
 * [n, 1]) instead of block-wise. The row factor is constant across the dot
 * product, so the kernel needs no per-block bookkeeping at all: one E4M3 dot
 * per output row, one multiply at the end. `scale` here is f32 [n].
 *
 * Both entry points are zero-copy over the mapped weights, which is what
 * makes them usable for a 32 GiB checkpoint: the GPU reads the same pages
 * the loader mapped. */
static int row_gemm_run(const void *w, const float *scale, const float *x,
                        float *out, uint32_t k, uint32_t n, uint32_t m,
                        uint32_t stride, id<MTLComputePipelineState> pso,
                        uint32_t rps) {
    if (!pso || !w || !scale || !x || !out || !k || !n || !m) return 0;
    if ((k % 128u) != 0u) return 0;
    const size_t wbytes = (size_t)n * k;
    const size_t sbytes = (size_t)n * sizeof(float);
    const size_t xbytes = (size_t)m * stride * sizeof(float);
    const size_t obytes = (size_t)m * n * sizeof(float);

    @autoreleasepool {
        /* nil first: the view helpers release the out-param's old value. */
        id<MTLBuffer> bw = nil, bs = nil;
        size_t woff = 0, soff = 0;
        if (!arena_view(w, wbytes, &bw, &woff) &&
            !view_of(w, wbytes, &bw, &woff)) {
            bw = scratch(&g_scratch_w, &g_scratch_w_cap, wbytes);
            if (!bw) return 0;
            memcpy(bw.contents, w, wbytes);
        }
        if (!arena_view(scale, sbytes, &bs, &soff) &&
            !view_of(scale, sbytes, &bs, &soff)) {
            bs = scratch(&g_scratch_s, &g_scratch_s_cap, sbytes);
            if (!bs) return 0;
            memcpy(bs.contents, scale, sbytes);
        }
        id<MTLBuffer> bx = scratch(&g_bx, &g_bx_cap, xbytes);
        id<MTLBuffer> bo = scratch(&g_bo, &g_bo_cap, obytes);
        if (!bx || !bo) return 0;
        memcpy(bx.contents, x, xbytes);

        struct { uint32_t k, n, m, stride; } args = { k, n, m, stride };
        NSUInteger tpt = g_tpt ? g_tpt : 256;
        if (tpt < 32) tpt = 32;
        if (tpt > 1024) tpt = 1024;
        NSUInteger nsg = tpt / 32;
        NSUInteger rows = (NSUInteger)n * rps;
        if (nsg > rows) nsg = rows;
        tpt = nsg * 32;

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bw offset:woff atIndex:1];
        [enc setBuffer:bs offset:soff atIndex:2];
        [enc setBuffer:bx offset:0 atIndex:3];
        [enc setBuffer:bo offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + nsg * rps - 1) / (nsg * rps)), 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tpt, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, bo.contents, obytes);
    }
    return 1;
}

int cwick_metal_gemv_fp8_row(const void *w, const float *scale, const float *x,
                             float *out, uint32_t k, uint32_t n) {
    return row_gemm_run(w, scale, x, out, k, n, 1, k, g_pso_row_gemv, 1);
}

int cwick_metal_gemm_fp8_row(const void *w, const float *scale, const float *x,
                             float *out, uint32_t k, uint32_t n, uint32_t m) {
    if (m == 1) return cwick_metal_gemv_fp8_row(w, scale, x, out, k, n);
    if (g_row_wide && g_pso_row_gemm8)
        return row_gemm_run(w, scale, x, out, k, n, m, k, g_pso_row_gemm8, 8);
    return row_gemm_run(w, scale, x, out, k, n, m, k, g_pso_row_gemm, 1);
}

/* ---- BF16 linear over m activation rows ------------------------------
 * w is [n][k] row-major BF16, x is [m][k] f32, out is [m][n] f32. This is
 * the GPU twin of cwick_gemm_bf16, which dequantises a 64-row tile to f32
 * and runs cblas_sgemm on the CPU pool -- 0.44 TFLOPS, the measured ceiling
 * of the layer-major prefill walk.
 *
 * Returns 0 (caller uses the CPU) when the shape or alignment does not suit
 * the kernel, and also when the weight mapping is not mappable: staging a
 * multi-GiB projection per call would cost more than the GEMM saves, so an
 * unmappable tensor is a fall-back rather than a path. */
static int bf16_gemm_mma_run(const void *w_bf16, const float *x, float *out,
                             uint32_t k, uint32_t n, uint32_t m) {
    const size_t wbytes = (size_t)n * k * sizeof(uint16_t);
    const size_t xbytes = (size_t)m * k * sizeof(float);
    const size_t obytes = (size_t)m * n * sizeof(float);
    @autoreleasepool {
        id<MTLBuffer> bw = nil;
        size_t woff = 0;
        if (!arena_view(w_bf16, wbytes, &bw, &woff) &&
            !view_of(w_bf16, wbytes, &bw, &woff))
            return 0;
        id<MTLBuffer> bx = scratch(&g_bx, &g_bx_cap, xbytes);
        id<MTLBuffer> bo = scratch(&g_bo, &g_bo_cap, obytes);
        if (!bx || !bo) return 0;
        memcpy(bx.contents, x, xbytes);

        struct { uint32_t k, n, m, stride; } args = { k, n, m, k };
        const NSUInteger ntg = (n + 63u) / 64u;
        const NSUInteger mtg = ((NSUInteger)m + 63u) / 64u;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        double _e0 = g_now_s();
        [enc setComputePipelineState:g_pso_bf16_mma];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bw offset:woff atIndex:1];
        [enc setBuffer:bx offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ntg, mtg, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        g_gemm_host_s[1] += g_now_s() - _e0;
        double _c0 = g_now_s();
        [cb commit];
        [cb waitUntilCompleted];
        g_gemm_host_s[2] += g_now_s() - _c0;
        gpu_busy_add(cb, 1);
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, bo.contents, obytes);
    }
    return 1;
}

/* ---- registered host output buffers ----------------------------------
 * A page-aligned host scratch array (MG_CHUNK rows, rounded up to 64) can be
 * adopted once as a no-copy Metal buffer, so a prefill GEMM stores straight
 * into it and the host skips copying the projection out of the staging
 * buffer. Only explicitly registered pointers take this path. */
#define MGO_SLOTS 16
typedef struct {
    const void *addr;
    size_t len;
    id<MTLBuffer> __strong buf;
} mgo_slot;
static mgo_slot g_mgo[MGO_SLOTS];
static int g_mgo_n;

int cwick_metal_mg_out_register(void *p, size_t bytes) {
    if (!g_dev || !g_pso_bf16_mma || !p || !bytes) return 0;
    const uintptr_t page = 4096u;
    if (((uintptr_t)p & (page - 1u))) return 0;
    const size_t len = ((bytes + page - 1u) / page) * page;
    for (int i = 0; i < g_mgo_n; i++)
        if (g_mgo[i].addr == p && g_mgo[i].buf && g_mgo[i].len >= len)
            return 1;
    volatile const unsigned char *vp = (volatile const unsigned char *)p;
    unsigned char sink = 0;
    for (size_t o = 0; o < len; o += page) sink |= vp[o];
    sink |= vp[len - 1];
    (void)sink;
    @autoreleasepool {
        id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:p
                                                   length:len
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (!b) return 0;
        int slot = -1;
        for (int i = 0; i < g_mgo_n; i++)
            if (g_mgo[i].addr == p) { slot = i; break; }
        if (slot < 0) {
            if (g_mgo_n >= MGO_SLOTS) return 0;
            slot = g_mgo_n++;
        }
        g_mgo[slot].buf = nil;
        memset((void *)&g_mgo[slot], 0, sizeof(g_mgo[slot]));
        g_mgo[slot].addr = p;
        g_mgo[slot].len = len;
        g_mgo[slot].buf = b;
    }
    return 1;
}

void cwick_metal_mg_out_unregister(void *p) {
    for (int i = 0; i < g_mgo_n; i++)
        if (g_mgo[i].addr == p) {
            g_mgo[i].buf = nil;
            memset((void *)&g_mgo[i], 0, sizeof(g_mgo[i]));
        }
}

/* ---- batched BF16 MMA ------------------------------------------------
 * Land a sublayer's independent GEMMs in ONE command buffer: one commit+wait
 * for the group instead of one per projection. Any item that cannot be
 * served marks the batch bad and the caller redoes the group on the CPU.
 *
 * Items use the half-activation direct-store kernels when available: the
 * host converts the activation to half (lossless for bf16-rounded rows) and
 * the kernel stores straight into a padded output region, which measured
 * 8-25% faster than the staged variant across the Muse projection shapes.
 * mode 0 keeps the staged kernel for shapes the fast ones cannot serve.
 * When the caller asked for rounded outputs the same command buffer runs an
 * in-place BF16 round dispatch right after each GEMM (before the copy for
 * staged outputs, or in place on a registered host buffer). */
typedef struct {
    __unsafe_unretained id<MTLBuffer> wb;
    __unsafe_unretained id<MTLBuffer> obuf;
    size_t woff, xoff, ooff;
    float *out;
    size_t obytes;
    uint32_t k, n, m, mode;
    const float *xsrc;
    uint32_t xk, xm;
} gb_item;
typedef struct {
    size_t bx_cap, bxh_cap, bo_cap, bx_used, bxh_used, bo_used;
    int n, bad, round;
    gb_item it[64];
} gb_batch;
static gb_batch g_gb;
/* Strong globals: a buffer stored in a C struct field would be released when the
 * local that created it goes out of scope (ARC does not retain id fields). */
static id<MTLBuffer> g_gb_bx = nil, g_gb_bxh = nil, g_gb_bo = nil;

static int gb_grow(id<MTLBuffer> __strong *buf, size_t *cap, size_t need,
                   size_t keep) {
    if (*buf && *cap >= need) return 1;
    size_t want = *cap ? *cap : (1u << 20);
    while (want < need) want *= 2;
    id<MTLBuffer> nb = [g_dev newBufferWithLength:want
                                         options:MTLResourceStorageModeShared];
    if (!nb) return 0;
    if (*buf && keep) memcpy(nb.contents, (*buf).contents, keep);
    *buf = nb; *cap = want;
    return 1;
}

static void gb_f32_to_f16(const float *src, void *dstv, size_t n) {
    uint16_t *dst = (uint16_t *)dstv;
#ifdef __ARM_NEON
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)),
                                      vcvt_f16_f32(vld1q_f32(src + i + 4)));
        vst1q_u16(dst + i, vreinterpretq_u16_f16(h));
    }
    for (; i < n; i++) {
        _Float16 h = (_Float16)src[i];
        memcpy(&dst[i], &h, 2);
    }
#else
    for (size_t i = 0; i < n; i++) {
        _Float16 h = (_Float16)src[i];
        memcpy(&dst[i], &h, 2);
    }
#endif
}

void *cwick_metal_gemm_bf16_batch_begin_bridge(void) {
    if (!g_pso_bf16_mma) return NULL;
    g_gb.bx_used = g_gb.bxh_used = g_gb.bo_used = 0;
    g_gb.n = 0; g_gb.bad = 0; g_gb.round = 0;
    return &g_gb;
}

void cwick_metal_gemm_bf16_batch_set_round(void *vb, int on) {
    if (vb) ((gb_batch *)vb)->round = on ? 1 : 0;
}

int cwick_metal_gemm_bf16_batch_add_bridge(void *vb, const void *w,
                                           const float *x, float *out,
                                           uint32_t k, uint32_t n, uint32_t m) {
    gb_batch *b = (gb_batch *)vb;
    if (!b || b->bad || !w || !x || !out) return 0;
    if (!g_pso_bf16_mma || (n % 64u) || (k % 32u) || m == 0u ||
        (b->round && !g_pso_mg_bfround) ||
        ((uintptr_t)w & 7u) || ((uintptr_t)x & 15u) || b->n >= 64) {
        b->bad = 1; return 0;
    }
    const size_t wbytes = (size_t)n * k * 2;
    const size_t obytes = (size_t)m * n * 4;
    id<MTLBuffer> wbuf = nil; size_t woff = 0;
    if (!arena_view(w, wbytes, &wbuf, &woff) &&
        !view_of(w, wbytes, &wbuf, &woff)) { b->bad = 1; return 0; }
    const int hfast = g_pso_bf16_mma_h64 != nil;
    const uint32_t mode =
        !hfast ? 0u
               : (g_pso_bf16_mma_h128 && (n % 128u) == 0 && n >= 8192u) ? 2u
                                                                         : 1u;
    const size_t mpad = ((size_t)m + 63u) & ~(size_t)63u;
    const size_t opad = mode ? mpad * (size_t)n * 4 : obytes;
    /* Share one converted activation across items that read the same x. */
    size_t xoff = 0;
    int reused = 0;
    for (int i = 0; i < b->n; i++) {
        gb_item *o = &b->it[i];
        if (o->xsrc == x && o->xk == k && o->xm == m && o->mode == mode) {
            xoff = o->xoff; reused = 1; break;
        }
    }
    if (!reused) {
        if (mode) {
            xoff = (b->bxh_used + 63u) & ~(size_t)63u;
            const size_t xhbytes = (size_t)m * k * 2;
            if (!gb_grow(&g_gb_bxh, &b->bxh_cap, xoff + xhbytes, b->bxh_used)) {
                b->bad = 1; return 0;
            }
            { double _c0 = g_now_s();
              gb_f32_to_f16(x, (char *)g_gb_bxh.contents + xoff, (size_t)m * k);
              g_gemm_host_s[0] += g_now_s() - _c0; }
            b->bxh_used = xoff + xhbytes;
        } else {
            xoff = (b->bx_used + 63u) & ~(size_t)63u;
            const size_t xbytes = (size_t)m * k * 4;
            if (!gb_grow(&g_gb_bx, &b->bx_cap, xoff + xbytes, b->bx_used)) {
                b->bad = 1; return 0;
            }
            memcpy((char *)g_gb_bx.contents + xoff, x, xbytes);
            b->bx_used = xoff + xbytes;
        }
    }
    /* Registered host output: store straight into the caller's array. */
    id<MTLBuffer> obuf = nil;
    size_t ooff = 0;
    for (int i = 0; i < g_mgo_n; i++)
        if (g_mgo[i].addr == (const void *)out && g_mgo[i].buf &&
            g_mgo[i].len >= opad) {
            obuf = g_mgo[i].buf; ooff = 0; break;
        }
    if (!obuf) {
        ooff = (b->bo_used + 63u) & ~(size_t)63u;
        if (!gb_grow(&g_gb_bo, &b->bo_cap, ooff + opad, b->bo_used)) {
            b->bad = 1; return 0;
        }
        b->bo_used = ooff + opad;
    }
    gb_item *it = &b->it[b->n++];
    it->wb = wbuf; it->obuf = obuf;
    it->woff = woff; it->xoff = xoff; it->ooff = ooff;
    it->out = out; it->obytes = obytes; it->k = k; it->n = n; it->m = m;
    it->mode = mode; it->xsrc = x; it->xk = k; it->xm = m;
    return 1;
}

int cwick_metal_gemm_bf16_batch_end_bridge(void *vb) {
    gb_batch *b = (gb_batch *)vb;
    if (!b) return 0;
    if (b->bad) return 0;
    if (b->n == 0) return 1;
    id<MTLCommandBuffer> cb = [g_queue commandBuffer];
    if (!cb) return 0;
    /* Independent items overlap under a concurrent encoder; the optional
     * in-encoder rounding pass depends on its own GEMM, so it keeps serial. */
    double _e0 = g_now_s();
    id<MTLComputeCommandEncoder> enc =
        b->round ? [cb computeCommandEncoder] : cwick_concurrent_encoder(cb);
    if (!enc) return 0;
    for (int i = 0; i < b->n; i++) {
        gb_item *it = &b->it[i];
        struct { uint32_t k, n, m, stride; } args = { it->k, it->n, it->m, it->k };
        id<MTLComputePipelineState> pso =
            it->mode == 2 ? g_pso_bf16_mma_h128
            : it->mode == 1 ? g_pso_bf16_mma_h64
                            : g_pso_bf16_mma;
        id<MTLBuffer> dst = it->obuf ? it->obuf : g_gb_bo;
        [enc setComputePipelineState:pso];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:it->wb offset:it->woff atIndex:1];
        [enc setBuffer:(it->mode ? g_gb_bxh : g_gb_bx) offset:it->xoff atIndex:2];
        [enc setBuffer:dst offset:it->ooff atIndex:3];
        const NSUInteger cols = it->mode == 2 ? (NSUInteger)(it->n / 128u)
                                              : (NSUInteger)((it->n + 63u) / 64u);
        const NSUInteger tp = it->mode == 2 ? 256u : 128u;
        [enc dispatchThreadgroups:MTLSizeMake(cols,
                                              ((NSUInteger)it->m + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(tp, 1, 1)];
        if (b->round) {
            struct { uint32_t n; } ra = { it->n * it->m };
            const uint32_t nelem = it->n * it->m;
            NSUInteger ng = (NSUInteger)((nelem + 255u) / 256u);
            if (ng > 1024u) ng = 1024u;
            [enc setComputePipelineState:g_pso_mg_bfround];
            [enc setBuffer:dst offset:it->ooff atIndex:0];
            [enc setBytes:&ra length:sizeof(ra) atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(ng, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }
    [enc endEncoding];
    g_gemm_host_s[1] += g_now_s() - _e0;
    double _c0 = g_now_s();
    [cb commit];
    [cb waitUntilCompleted];
    g_gemm_host_s[2] += g_now_s() - _c0;
    gpu_busy_add(cb, 2);
    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
    { double _o0 = g_now_s();
      for (int i = 0; i < b->n; i++)
        if (!b->it[i].obuf)
            memcpy(b->it[i].out, (char *)g_gb_bo.contents + b->it[i].ooff,
                   b->it[i].obytes);
      g_gemm_host_s[3] += g_now_s() - _o0; }
    return 1;
}

/* ---- fused Muse MLP ----------------------------------------------------
 * gate/up GEMM -> SwiGLU -> down GEMM -> BF16 round in ONE command buffer.
 * The intermediates stay on the device: bg/bu (f32, padded rows), bh (half
 * activation for the down projection, exact for the bf16-rounded result) and
 * the down output, stored straight into out_d when it is a registered host
 * array or into a staging buffer otherwise. Returns 0 (caller keeps the
 * batched path) on any shape, pipeline or weight-mapping miss. */
int cwick_metal_mg_mlp(float *out_d, const void *w_gate, const void *w_up,
                       const void *w_down, const float *x,
                       int64_t k, int64_t inter, int64_t rows) {
    if (!g_dev || !g_queue || !g_pso_bf16_mma_h64 || !g_pso_bf16_mma_h128 ||
        !g_pso_mg_bfround || !g_pso_mg_silumul) return 0;
    if (!out_d || !w_gate || !w_up || !w_down || !x) return 0;
    if (rows < 16 || rows > 1024 || k <= 0 || inter <= 0) return 0;
    if ((k % 64) || (inter % 64) || ((uintptr_t)x & 15u)) return 0;
    if (((uintptr_t)w_gate & 7u) || ((uintptr_t)w_up & 7u) ||
        ((uintptr_t)w_down & 7u)) return 0;
    const uint32_t K = (uint32_t)k, I = (uint32_t)inter, M = (uint32_t)rows;
    const int up_mode = (I % 128u == 0 && I >= 8192u) ? 2 : 1;
    const int dn_mode = (K % 128u == 0 && K >= 8192u) ? 2 : 1;
    const size_t mpad = ((size_t)M + 63u) & ~(size_t)63u;
    const size_t xhbytes = (size_t)M * K * 2;
    const size_t upbytes = mpad * (size_t)I * 4;
    const size_t h2bytes = mpad * (size_t)I * 2;
    const size_t dnbytes = mpad * (size_t)K * 4;
    id<MTLBuffer> wg = nil, wu = nil, wd = nil;
    size_t og = 0, ou = 0, od = 0;
    if (!arena_view(w_gate, (size_t)I * K * 2, &wg, &og) &&
        !view_of(w_gate, (size_t)I * K * 2, &wg, &og)) return 0;
    if (!arena_view(w_up, (size_t)I * K * 2, &wu, &ou) &&
        !view_of(w_up, (size_t)I * K * 2, &wu, &ou)) return 0;
    if (!arena_view(w_down, (size_t)K * I * 2, &wd, &od) &&
        !view_of(w_down, (size_t)K * I * 2, &wd, &od)) return 0;
    @autoreleasepool {
        static id<MTLBuffer> s_xh = nil, s_g = nil, s_u = nil, s_h = nil;
        static id<MTLBuffer> s_d = nil;
        static size_t s_xh_cap = 0, s_g_cap = 0, s_u_cap = 0, s_h_cap = 0;
        static size_t s_d_cap = 0;
        id<MTLBuffer> bxh = scratch(&s_xh, &s_xh_cap, xhbytes);
        id<MTLBuffer> bg = scratch(&s_g, &s_g_cap, upbytes);
        id<MTLBuffer> bu = scratch(&s_u, &s_u_cap, upbytes);
        id<MTLBuffer> bh = scratch(&s_h, &s_h_cap, h2bytes);
        id<MTLBuffer> bd = nil;
        int direct = 0;
        for (int i = 0; i < g_mgo_n; i++)
            if (g_mgo[i].addr == (const void *)out_d && g_mgo[i].buf &&
                g_mgo[i].len >= dnbytes) {
                bd = g_mgo[i].buf; direct = 1; break;
            }
        if (!bd) bd = scratch(&s_d, &s_d_cap, dnbytes);
        if (!bxh || !bg || !bu || !bh || !bd) return 0;
        gb_f32_to_f16(x, bxh.contents, (size_t)M * K);

        struct { uint32_t k, n, m, stride; } ag = { K, I, M, K };
        struct { uint32_t k, n, m, stride; } ad = { I, K, M, I };
        struct { uint32_t n; } as = { M * I };
        struct { uint32_t n; } ar = { M * K };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        const NSUInteger grow = (NSUInteger)((M + 63u) / 64u);
        const MTLSize up_tg = MTLSizeMake(up_mode == 2 ? I / 128u : I / 64u,
                                          grow, 1);
        const NSUInteger up_tp = up_mode == 2 ? 256u : 128u;
        id<MTLComputePipelineState> ups =
            up_mode == 2 ? g_pso_bf16_mma_h128 : g_pso_bf16_mma_h64;
        [enc setComputePipelineState:ups];
        [enc setBytes:&ag length:sizeof(ag) atIndex:0];
        [enc setBuffer:wg offset:og atIndex:1];
        [enc setBuffer:bxh offset:0 atIndex:2];
        [enc setBuffer:bg offset:0 atIndex:3];
        [enc dispatchThreadgroups:up_tg
            threadsPerThreadgroup:MTLSizeMake(up_tp, 1, 1)];
        [enc setBuffer:wu offset:ou atIndex:1];
        [enc setBuffer:bu offset:0 atIndex:3];
        [enc dispatchThreadgroups:up_tg
            threadsPerThreadgroup:MTLSizeMake(up_tp, 1, 1)];
        [enc setComputePipelineState:g_pso_mg_silumul];
        [enc setBuffer:bg offset:0 atIndex:0];
        [enc setBuffer:bu offset:0 atIndex:1];
        [enc setBuffer:bh offset:0 atIndex:2];
        [enc setBytes:&as length:sizeof(as) atIndex:3];
        NSUInteger sg = (NSUInteger)((as.n + 255u) / 256u);
        if (sg > 2048u) sg = 2048u;
        if (sg < 1u) sg = 1u;
        [enc dispatchThreadgroups:MTLSizeMake(sg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        id<MTLComputePipelineState> dns =
            dn_mode == 2 ? g_pso_bf16_mma_h128 : g_pso_bf16_mma_h64;
        [enc setComputePipelineState:dns];
        [enc setBytes:&ad length:sizeof(ad) atIndex:0];
        [enc setBuffer:wd offset:od atIndex:1];
        [enc setBuffer:bh offset:0 atIndex:2];
        [enc setBuffer:bd offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(dn_mode == 2 ? K / 128u : K / 64u,
                                              grow, 1)
            threadsPerThreadgroup:MTLSizeMake(dn_mode == 2 ? 256u : 128u, 1, 1)];
        [enc setComputePipelineState:g_pso_mg_bfround];
        [enc setBuffer:bd offset:0 atIndex:0];
        [enc setBytes:&ar length:sizeof(ar) atIndex:1];
        NSUInteger rg = (NSUInteger)((ar.n + 255u) / 256u);
        if (rg > 1024u) rg = 1024u;
        if (rg < 1u) rg = 1u;
        [enc dispatchThreadgroups:MTLSizeMake(rg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        if (!direct) memcpy(out_d, bd.contents, (size_t)M * K * 4);
    }
    return 1;
}

int cwick_metal_nc_gemv_run(const void *w, const float *x, float *out,
                          int64_t k, int64_t cols) {
    if (!g_pso_nc_gemv || k <= 0 || cols <= 0) return 0;
    @autoreleasepool {
        size_t wb = (size_t)k * cols * 2, xb = (size_t)k * 4, ob = (size_t)cols * 4;
        id<MTLBuffer> bw = [g_dev newBufferWithBytes:w length:wb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx = [g_dev newBufferWithBytes:x length:xb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
        if (!bw || !bx || !bo) return 0;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_pso_nc_gemv];
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        uint32_t kv = (uint32_t)k, cv = (uint32_t)cols;
        [enc setBytes:&kv length:4 atIndex:3];
        [enc setBytes:&cv length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)cols, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, bo.contents, ob);
    }
    return 1;
}

/* ================= NemoChonk GPU engine context (Stage 5) =================
 * Persistent device buffers for one-token scratch and per-block conv/ssm state;
 * the whole GDP mixer is encoded into ONE command buffer with zero-copy weight
 * binding. One commit+wait per block. */
#define NC_MAXBLK 80
typedef struct {
    int64_t H, qdim, kdim, vdim, nq, nv, HH, dk, dv, nblocks;
    id<MTLBuffer> xb, qb, kb, vb, decb, betb, gaccb, accb, ob;
    id<MTLBuffer> convq[NC_MAXBLK], convk[NC_MAXBLK], convv[NC_MAXBLK], ssm[NC_MAXBLK];
    id<MTLBuffer> streamsb; int64_t nres;
} nc_engine_ctx;

static int nc_bindw(const void *p, size_t bytes, id<MTLBuffer> __strong *buf, size_t *off) {
    if (!p || !bytes) return 0;
    return arena_view(p, bytes, buf, off) || view_of(p, bytes, buf, off);
}
static __attribute__((unused)) id<MTLBuffer> nc_scratch(id<MTLBuffer> __strong *b, size_t bytes) {
    if (!*b || (*b).length < bytes) {
        *b = [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }
    return *b;
}

void *cwick_metal_nc_engine_open_bridge(int64_t nblocks, int64_t H, int64_t qdim,
        int64_t kdim, int64_t vdim, int64_t nq, int64_t nv, int64_t HH,
        int64_t dk, int64_t dv) {
    if (!g_dev || !g_pso_nc_gemv || !g_pso_nc_conv || !g_pso_nc_delta) return NULL;
    nc_engine_ctx *e = (nc_engine_ctx *)calloc(1, sizeof(nc_engine_ctx));
    if (!e) return NULL;
    e->H=H; e->qdim=qdim; e->kdim=kdim; e->vdim=vdim; e->nq=nq; e->nv=nv;
    e->HH=HH; e->dk=dk; e->dv=dv; e->nblocks=nblocks>NC_MAXBLK?NC_MAXBLK:nblocks;
    @autoreleasepool {
        e->xb=[g_dev newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
        e->qb=[g_dev newBufferWithLength:qdim*4 options:MTLResourceStorageModeShared];
        e->kb=[g_dev newBufferWithLength:kdim*4 options:MTLResourceStorageModeShared];
        e->vb=[g_dev newBufferWithLength:vdim*4 options:MTLResourceStorageModeShared];
        e->decb=[g_dev newBufferWithLength:nq*4 options:MTLResourceStorageModeShared];
        e->betb=[g_dev newBufferWithLength:nq*HH*4 options:MTLResourceStorageModeShared];
        e->gaccb=[g_dev newBufferWithLength:nv*dv*4 options:MTLResourceStorageModeShared];
        e->accb=[g_dev newBufferWithLength:nv*dv*4 options:MTLResourceStorageModeShared];
        e->ob=[g_dev newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
        for (int b=0;b<e->nblocks;b++){
            e->convq[b]=[g_dev newBufferWithLength:(NSUInteger)(4*qdim)*4 options:MTLResourceStorageModeShared];
            e->convk[b]=[g_dev newBufferWithLength:(NSUInteger)(4*kdim)*4 options:MTLResourceStorageModeShared];
            e->convv[b]=[g_dev newBufferWithLength:(NSUInteger)(4*vdim)*4 options:MTLResourceStorageModeShared];
            e->ssm[b]=[g_dev newBufferWithLength:(NSUInteger)(nv*dv*dk)*4 options:MTLResourceStorageModeShared];
            memset(e->convq[b].contents,0,(size_t)4*qdim*4);
            memset(e->convk[b].contents,0,(size_t)4*kdim*4);
            memset(e->convv[b].contents,0,(size_t)4*vdim*4);
            memset(e->ssm[b].contents,0,(size_t)nv*dv*dk*4);
        }
    }
    return e;
}
void cwick_metal_nc_engine_close_bridge(void *eng) { if (eng) free(eng); }
void cwick_metal_nc_engine_reset_bridge(void *eng) {
    nc_engine_ctx *e=(nc_engine_ctx*)eng; if(!e) return;
    for(int b=0;b<e->nblocks;b++){
        memset(e->convq[b].contents,0,(size_t)4*e->qdim*4);
        memset(e->convk[b].contents,0,(size_t)4*e->kdim*4);
        memset(e->convv[b].contents,0,(size_t)4*e->vdim*4);
        memset(e->ssm[b].contents,0,(size_t)e->nv*e->dv*e->dk*4);
    }
}

/* encode the GDP mixer for block `blk` into one command buffer. Returns 1 if the
 * GPU produced out (host array), 0 on any unmet precondition. Weights are BF16
 * pointers bound zero-copy; wqc/wkc/wvc/onorm/Alog/dtb may be NULL. */
int cwick_metal_nc_gdp_mixer_bridge(void *eng, int64_t blk, const void *wq,
        const void *wk, const void *wv, const void *wo, const void *wog,
        const void *wdec, const void *wbeta, const void *wqc, const void *wkc,
        const void *wvc, const void *onorm, const void *Alog, const void *dtb,
        float eps, float qscale, const float *x, float *out) {
    nc_engine_ctx *e=(nc_engine_ctx*)eng;
    if(!e||blk<0||blk>=e->nblocks||!wq||!wk||!wv||!wo) return 0;
    @autoreleasepool {
        id<MTLBuffer> bwq,bwk,bwv,bwo,bwog,bwdec,bwbeta,bwqc,bwkc,bwvc,bo_,bal,bdt;
        size_t oq,ok,ov,oo,oog,odec,obeta,oqc,okc,ovc,oon,oal,odt;
        if(!nc_bindw(wq,(size_t)e->qdim*e->H*2,&bwq,&oq)) return 0;
        if(!nc_bindw(wk,(size_t)e->kdim*e->H*2,&bwk,&ok)) return 0;
        if(!nc_bindw(wv,(size_t)e->vdim*e->H*2,&bwv,&ov)) return 0;
        if(!nc_bindw(wo,(size_t)e->H*e->nv*e->dv*2,&bwo,&oo)) return 0;
        bool hog = wog && nc_bindw(wog,(size_t)e->nv*e->dv*e->H*2,&bwog,&oog);
        bool hdec = wdec && nc_bindw(wdec,(size_t)e->nq*e->H*2,&bwdec,&odec);
        bool hbeta = wbeta && nc_bindw(wbeta,(size_t)e->nq*e->HH*e->H*2,&bwbeta,&obeta);
        bool hqc = wqc && nc_bindw(wqc,(size_t)e->qdim*4*2,&bwqc,&oqc);
        bool hkc = wkc && nc_bindw(wkc,(size_t)e->kdim*4*2,&bwkc,&okc);
        bool hvc = wvc && nc_bindw(wvc,(size_t)e->vdim*4*2,&bwvc,&ovc);
        if(!nc_bindw(onorm,(size_t)e->nv*e->dv*2,&bo_,&oon)) return 0;
        if(!Alog||!dtb) return 0;
        if(!nc_bindw(Alog,(size_t)e->nv*2,&bal,&oal)) return 0;
        if(!nc_bindw(dtb,(size_t)e->nv*2,&bdt,&odt)) return 0;
        memcpy(e->xb.contents,x,(size_t)e->H*4);
        id<MTLCommandBuffer> cb=[g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if(!enc) return 0;
        uint32_t kv=(uint32_t)e->H, qd=(uint32_t)e->qdim, kd=(uint32_t)e->kdim, vd=(uint32_t)e->vdim;
        uint32_t nqv=(uint32_t)e->nq, nvv=(uint32_t)e->nv, hhv=(uint32_t)e->HH;
        uint32_t dkv=(uint32_t)e->dk, dvv=(uint32_t)e->dv;
        /* generic single gemv: out[cols]=W[cols][k] x */
        void(^gemv)(id<MTLBuffer>,size_t,id<MTLBuffer>,id<MTLBuffer>,uint32_t,uint32_t)=
          ^(id<MTLBuffer> W,size_t woF,id<MTLBuffer> X,id<MTLBuffer> O,uint32_t k,uint32_t cols){
            [enc setComputePipelineState:g_pso_nc_gemv];
            [enc setBuffer:W offset:woF atIndex:0]; [enc setBuffer:X offset:0 atIndex:1];
            [enc setBuffer:O offset:0 atIndex:2];
            [enc setBytes:&k length:4 atIndex:3]; [enc setBytes:&cols length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cols,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        /* conv: state, x, out, w ; K=4 */
        void(^conv)(id<MTLBuffer>,size_t,id<MTLBuffer>,id<MTLBuffer>,id<MTLBuffer>,uint32_t)=
          ^(id<MTLBuffer> W,size_t woF,id<MTLBuffer> S,id<MTLBuffer> X,id<MTLBuffer> O,uint32_t dim){
            uint32_t K4=4;
            [enc setComputePipelineState:g_pso_nc_conv];
            [enc setBuffer:S offset:0 atIndex:0]; [enc setBuffer:X offset:0 atIndex:1];
            [enc setBuffer:O offset:0 atIndex:2]; [enc setBuffer:W offset:woF atIndex:3];
            [enc setBytes:&dim length:4 atIndex:4]; [enc setBytes:&K4 length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(dim,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        void(^l2)(id<MTLBuffer>,uint32_t,uint32_t,float,float)=
          ^(id<MTLBuffer> V,uint32_t heads,uint32_t hd,float ep,float sc){
            [enc setComputePipelineState:g_pso_nc_l2norm];
            [enc setBuffer:V offset:0 atIndex:0];
            [enc setBytes:&ep length:4 atIndex:1]; [enc setBytes:&sc length:4 atIndex:2];
            [enc setBytes:&hd length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        gemv(bwq,oq,e->xb,e->qb,kv,qd);
        if(hqc) conv(bwqc,oqc,e->convq[blk],e->qb,e->qb,qd);
        gemv(bwk,ok,e->xb,e->kb,kv,kd);
        if(hkc) conv(bwkc,okc,e->convk[blk],e->kb,e->kb,kd);
        gemv(bwv,ov,e->xb,e->vb,kv,vd);
        if(hvc) conv(bwvc,ovc,e->convv[blk],e->vb,e->vb,vd);
        if(hdec) gemv(bwdec,odec,e->xb,e->decb,kv,nqv); else memset(e->decb.contents,0,e->nq*4);
        if(hbeta) gemv(bwbeta,obeta,e->xb,e->betb,kv,nqv*hhv); else memset(e->betb.contents,0,(size_t)e->nq*e->HH*4);
        l2(e->qb,nqv,dkv,eps,qscale);
        l2(e->kb,nvv*hhv,dkv,eps,1.0f);
        if(hog) gemv(bwog,oog,e->xb,e->gaccb,kv,nvv*dvv);
        /* delta */
        { struct{uint32_t nq,nv,HH,dk,dv;} a={nqv,nvv,hhv,dkv,dvv};
          [enc setComputePipelineState:g_pso_nc_delta];
          [enc setBuffer:e->ssm[blk] offset:0 atIndex:0]; [enc setBuffer:e->accb offset:0 atIndex:1];
          [enc setBuffer:e->qb offset:0 atIndex:2]; [enc setBuffer:e->kb offset:0 atIndex:3];
          [enc setBuffer:e->vb offset:0 atIndex:4]; [enc setBuffer:e->decb offset:0 atIndex:5];
          [enc setBuffer:e->betb offset:0 atIndex:6]; [enc setBuffer:bal offset:oal atIndex:7];
          [enc setBuffer:bdt offset:odt atIndex:8];
          [enc setBytes:&a length:sizeof(a) atIndex:9];
          [enc dispatchThreads:MTLSizeMake(nvv*dvv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if(hog){ uint32_t ng=nvv*dvv;
          [enc setComputePipelineState:g_pso_nc_gate];
          [enc setBuffer:e->accb offset:0 atIndex:0]; [enc setBuffer:e->gaccb offset:0 atIndex:1];
          [enc setBytes:&ng length:4 atIndex:2];
          [enc dispatchThreads:MTLSizeMake(ng,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        { float ep=eps;
          [enc setComputePipelineState:g_pso_nc_grmsnorm];
          [enc setBuffer:e->accb offset:0 atIndex:0]; [enc setBuffer:bo_ offset:oon atIndex:1];
          [enc setBytes:&ep length:4 atIndex:2]; [enc setBytes:&dvv length:4 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(nvv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        gemv(bwo,oo,e->accb,e->ob,nvv*dvv,(uint32_t)e->H);
        [enc endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted||cb.error) return 0;
        memcpy(out,e->ob.contents,(size_t)e->H*4);
    }
    return 1;
}

int cwick_metal_nc_set_streams_bridge(void *eng, int64_t nres, const float *host) {
    nc_engine_ctx *e=(nc_engine_ctx*)eng; if(!e||nres<=0||!host){return 0;}
    size_t bytes=(size_t)nres*e->H*4;
    if(!e->streamsb || e->streamsb.length<bytes) e->streamsb=[g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if(!e->streamsb) return 0;
    memcpy(e->streamsb.contents,host,bytes); e->nres=nres; return 1;
}
int cwick_metal_nc_get_streams_bridge(void *eng, float *host) {
    nc_engine_ctx *e=(nc_engine_ctx*)eng; if(!e||!e->streamsb||!host) return 0;
    memcpy(host,e->streamsb.contents,(size_t)e->nres*e->H*4); return 1;
}
/* GDP block, whole block in ONE command buffer: wide_read->rmsnorm->GDP->wide_write,
 * streams resident on device (e->streamsb). Weights zero-copy. out_mo is the mixer
 * output (before the write) for the caller to compare/use. */
static inline float nc_bf2f(uint16_t h){ uint32_t u=(uint32_t)h<<16u; float f; __builtin_memcpy(&f,&u,4); return f; }
int cwick_metal_nc_gdp_block_bridge(void *eng, int64_t blk, const void *wq,
        const void *wk, const void *wv, const void *wo, const void *wog,
        const void *wdec, const void *wbeta, const void *wqc, const void *wkc,
        const void *wvc, const void *onorm, const void *Alog, const void *dtb,
        const void *read_logit, const void *attn_norm, const void *write_logit,
        const void *retention, float eps, float qscale, float maxforget, float *out_mo) {
    nc_engine_ctx *e=(nc_engine_ctx*)eng;
    if(!e||blk<0||blk>=e->nblocks||!wq||!wk||!wv||!wo||!e->streamsb||e->nres<=0) return 0;
    @autoreleasepool {
        id<MTLBuffer> bwq,bwk,bwv,bwo,bwog,bwdec,bwbeta,bwqc,bwkc,bwvc,bo_,bal,bdt;
        size_t oq,ok,ov,oo,oog,odec,obeta,oqc,okc,ovc,oon,oal,odt;
        if(!nc_bindw(wq,(size_t)e->qdim*e->H*2,&bwq,&oq)) return 0;
        if(!nc_bindw(wk,(size_t)e->kdim*e->H*2,&bwk,&ok)) return 0;
        if(!nc_bindw(wv,(size_t)e->vdim*e->H*2,&bwv,&ov)) return 0;
        if(!nc_bindw(wo,(size_t)e->H*e->nv*e->dv*2,&bwo,&oo)) return 0;
        bool hog = wog && nc_bindw(wog,(size_t)e->nv*e->dv*e->H*2,&bwog,&oog);
        bool hdec = wdec && nc_bindw(wdec,(size_t)e->nq*e->H*2,&bwdec,&odec);
        bool hbeta = wbeta && nc_bindw(wbeta,(size_t)e->nq*e->HH*e->H*2,&bwbeta,&obeta);
        bool hqc = wqc && nc_bindw(wqc,(size_t)e->qdim*4*2,&bwqc,&oqc);
        bool hkc = wkc && nc_bindw(wkc,(size_t)e->kdim*4*2,&bwkc,&okc);
        bool hvc = wvc && nc_bindw(wvc,(size_t)e->vdim*4*2,&bwvc,&ovc);
        if(!nc_bindw(onorm,(size_t)e->nv*e->dv*2,&bo_,&oon)) return 0;
        if(!Alog||!dtb) return 0;
        if(!nc_bindw(Alog,(size_t)e->nv*2,&bal,&oal)) return 0;
        if(!nc_bindw(dtb,(size_t)e->nv*2,&bdt,&odt)) return 0;
        id<MTLBuffer> banom=nil; size_t oan=0;
        if(!attn_norm || !nc_bindw(attn_norm,(size_t)e->H*2,&banom,&oan)) return 0;
        /* small per-vector arrays for wide read/write */
        int64_t nres=e->nres;
        id<MTLBuffer> brl=[g_dev newBufferWithLength:(NSUInteger)nres*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bwl=[g_dev newBufferWithLength:(NSUInteger)nres*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> brt=[g_dev newBufferWithLength:(NSUInteger)nres*4 options:MTLResourceStorageModeShared];
        if(!brl||!bwl||!brt) return 0;
        for(int64_t i=0;i<nres;i++){
            ((float*)brl.contents)[i]= read_logit?nc_bf2f(((const uint16_t*)read_logit)[i]):0.f;
            ((float*)bwl.contents)[i]= write_logit?nc_bf2f(((const uint16_t*)write_logit)[i]):0.f;
            ((float*)brt.contents)[i]= retention?nc_bf2f(((const uint16_t*)retention)[i]):0.f;
        }
        id<MTLCommandBuffer> cb=[g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if(!enc) return 0;
        uint32_t kv=(uint32_t)e->H, qd=(uint32_t)e->qdim, kd=(uint32_t)e->kdim, vd=(uint32_t)e->vdim;
        uint32_t nqv=(uint32_t)e->nq, nvv=(uint32_t)e->nv, hhv=(uint32_t)e->HH;
        uint32_t dkv=(uint32_t)e->dk, dvv=(uint32_t)e->dv, nrv=(uint32_t)nres;
        float mf=maxforget;
        /* wide_read -> e->xb */
        [enc setComputePipelineState:g_pso_nc_wide_read];
        [enc setBuffer:e->streamsb offset:0 atIndex:0]; [enc setBuffer:brl offset:0 atIndex:1];
        [enc setBytes:&nrv length:4 atIndex:2]; [enc setBytes:&kv length:4 atIndex:3];
        [enc setBuffer:e->xb offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(kv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        /* rmsnorm(e->xb, attn_norm) in place */
        { float ep=eps;
          [enc setComputePipelineState:g_pso_nc_rmsnorm];
          [enc setBuffer:e->xb offset:0 atIndex:0]; [enc setBuffer:banom offset:oan atIndex:1];
          [enc setBuffer:e->xb offset:0 atIndex:2]; [enc setBytes:&ep length:4 atIndex:3]; [enc setBytes:&kv length:4 atIndex:4];
          [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        void(^gemv)(id<MTLBuffer>,size_t,id<MTLBuffer>,id<MTLBuffer>,uint32_t,uint32_t)=
          ^(id<MTLBuffer> W,size_t woF,id<MTLBuffer> X,id<MTLBuffer> O,uint32_t k,uint32_t cols){
            [enc setComputePipelineState:g_pso_nc_gemv];
            [enc setBuffer:W offset:woF atIndex:0]; [enc setBuffer:X offset:0 atIndex:1]; [enc setBuffer:O offset:0 atIndex:2];
            [enc setBytes:&k length:4 atIndex:3]; [enc setBytes:&cols length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(cols,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        void(^conv)(id<MTLBuffer>,size_t,id<MTLBuffer>,id<MTLBuffer>,id<MTLBuffer>,uint32_t)=
          ^(id<MTLBuffer> W,size_t woF,id<MTLBuffer> S,id<MTLBuffer> X,id<MTLBuffer> O,uint32_t dim){
            uint32_t K4=4;
            [enc setComputePipelineState:g_pso_nc_conv];
            [enc setBuffer:S offset:0 atIndex:0]; [enc setBuffer:X offset:0 atIndex:1]; [enc setBuffer:O offset:0 atIndex:2]; [enc setBuffer:W offset:woF atIndex:3];
            [enc setBytes:&dim length:4 atIndex:4]; [enc setBytes:&K4 length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(dim,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        void(^l2)(id<MTLBuffer>,uint32_t,uint32_t,float,float)=
          ^(id<MTLBuffer> V,uint32_t heads,uint32_t hd,float ep,float sc){
            [enc setComputePipelineState:g_pso_nc_l2norm];
            [enc setBuffer:V offset:0 atIndex:0];
            [enc setBytes:&ep length:4 atIndex:1]; [enc setBytes:&sc length:4 atIndex:2]; [enc setBytes:&hd length:4 atIndex:3];
            [enc dispatchThreads:MTLSizeMake(heads,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };
        gemv(bwq,oq,e->xb,e->qb,kv,qd);
        if(hqc) conv(bwqc,oqc,e->convq[blk],e->qb,e->qb,qd);
        gemv(bwk,ok,e->xb,e->kb,kv,kd);
        if(hkc) conv(bwkc,okc,e->convk[blk],e->kb,e->kb,kd);
        gemv(bwv,ov,e->xb,e->vb,kv,vd);
        if(hvc) conv(bwvc,ovc,e->convv[blk],e->vb,e->vb,vd);
        if(hdec) gemv(bwdec,odec,e->xb,e->decb,kv,nqv); else memset(e->decb.contents,0,e->nq*4);
        if(hbeta) gemv(bwbeta,obeta,e->xb,e->betb,kv,nqv*hhv); else memset(e->betb.contents,0,(size_t)e->nq*e->HH*4);
        l2(e->qb,nqv,dkv,eps,qscale);
        l2(e->kb,nvv*hhv,dkv,eps,1.0f);
        if(hog) gemv(bwog,oog,e->xb,e->gaccb,kv,nvv*dvv);
        { struct{uint32_t nq,nv,HH,dk,dv;} a={nqv,nvv,hhv,dkv,dvv};
          [enc setComputePipelineState:g_pso_nc_delta];
          [enc setBuffer:e->ssm[blk] offset:0 atIndex:0]; [enc setBuffer:e->accb offset:0 atIndex:1];
          [enc setBuffer:e->qb offset:0 atIndex:2]; [enc setBuffer:e->kb offset:0 atIndex:3]; [enc setBuffer:e->vb offset:0 atIndex:4];
          [enc setBuffer:e->decb offset:0 atIndex:5]; [enc setBuffer:e->betb offset:0 atIndex:6];
          [enc setBuffer:bal offset:oal atIndex:7]; [enc setBuffer:bdt offset:odt atIndex:8];
          [enc setBytes:&a length:sizeof(a) atIndex:9];
          [enc dispatchThreads:MTLSizeMake(nvv*dvv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if(hog){ uint32_t ng=nvv*dvv;
          [enc setComputePipelineState:g_pso_nc_gate];
          [enc setBuffer:e->accb offset:0 atIndex:0]; [enc setBuffer:e->gaccb offset:0 atIndex:1]; [enc setBytes:&ng length:4 atIndex:2];
          [enc dispatchThreads:MTLSizeMake(ng,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        { float ep=eps;
          [enc setComputePipelineState:g_pso_nc_grmsnorm];
          [enc setBuffer:e->accb offset:0 atIndex:0]; [enc setBuffer:bo_ offset:oon atIndex:1];
          [enc setBytes:&ep length:4 atIndex:2]; [enc setBytes:&dvv length:4 atIndex:3];
          [enc dispatchThreads:MTLSizeMake(nvv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
          [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        gemv(bwo,oo,e->accb,e->ob,nvv*dvv,(uint32_t)e->H);
        /* wide_write(streams, e->ob) */
        [enc setComputePipelineState:g_pso_nc_wide_write];
        [enc setBuffer:e->streamsb offset:0 atIndex:0]; [enc setBuffer:e->ob offset:0 atIndex:1];
        [enc setBuffer:bwl offset:0 atIndex:2]; [enc setBuffer:brt offset:0 atIndex:3];
        [enc setBytes:&nrv length:4 atIndex:4]; [enc setBytes:&kv length:4 atIndex:5]; [enc setBytes:&mf length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(kv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding];
        [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted||cb.error) return 0;
        if(out_mo) memcpy(out_mo,e->ob.contents,(size_t)e->H*4);
    }
    return 1;
}

static id<MTLBuffer> fb_gate, fb_lat, fb_b, fb_xb, fb_scb, fb_accb, fb_u, fb_sh;
static id<MTLBuffer> fbbuf(id<MTLBuffer> __strong *b, int64_t n) {
    size_t bytes = (size_t)n * 4;
    if (!*b || (*b).length < bytes) *b = [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    return *b;
}
/* MoE FFN phase A on device: gate+down+shared-w1 (relu2) from shortcut/x into
 * gate/lat (host) and a device shared buffer; one command buffer. */
int cwick_metal_nc_moe_phaseA_bridge(const void *gate, const void *down,
        const void *sw1, const float *shortcut, const float *x,
        float *gate_host, float *lat_host, int64_t H, int64_t E, int64_t L,
        int64_t si) {
    if (!g_pso_nc_gemv || !gate || !down || !shortcut || !x || !gate_host || !lat_host) return 0;
    @autoreleasepool {
        id<MTLBuffer> bg, bd; size_t og, od;
        if (!nc_bindw(gate, (size_t)E * H * 2, &bg, &og)) return 0;
        if (!nc_bindw(down, (size_t)L * H * 2, &bd, &od)) return 0;
        id<MTLBuffer> bsw1=nil; size_t osw1=0;
        bool hs = sw1 && nc_bindw(sw1, (size_t)si * H * 2, &bsw1, &osw1);
        id<MTLBuffer> gb=fbbuf(&fb_gate,E), lb=fbbuf(&fb_lat,L);
        id<MTLBuffer> xb=fbbuf(&fb_xb,H), scb=fbbuf(&fb_scb,H);
        id<MTLBuffer> bb=fbbuf(&fb_b,si);
        if (!gb||!lb||!xb||!scb) return 0;
        memcpy(scb.contents, shortcut, (size_t)H*4);
        memcpy(xb.contents, x, (size_t)H*4);
        id<MTLCommandBuffer> cb=[g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if (!enc) return 0;
        uint32_t Hv=(uint32_t)H, Ev=(uint32_t)E, Lv=(uint32_t)L, Sv=(uint32_t)si; float lim=16.0f;
        [enc setComputePipelineState:g_pso_nc_gemv];
        [enc setBuffer:bg offset:og atIndex:0]; [enc setBuffer:scb offset:0 atIndex:1]; [enc setBuffer:gb offset:0 atIndex:2];
        [enc setBytes:&Hv length:4 atIndex:3]; [enc setBytes:&Ev length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Ev,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setBuffer:bd offset:od atIndex:0]; [enc setBuffer:scb offset:0 atIndex:1]; [enc setBuffer:lb offset:0 atIndex:2];
        [enc setBytes:&Hv length:4 atIndex:3]; [enc setBytes:&Lv length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Lv,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (hs && bb) {
            [enc setBuffer:bsw1 offset:osw1 atIndex:0]; [enc setBuffer:xb offset:0 atIndex:1]; [enc setBuffer:bb offset:0 atIndex:2];
            [enc setBytes:&Hv length:4 atIndex:3]; [enc setBytes:&Sv length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Sv,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:g_pso_nc_relu2];
            [enc setBuffer:bb offset:0 atIndex:0]; [enc setBytes:&Sv length:4 atIndex:1]; [enc setBytes:&lim length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(Sv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(gate_host, gb.contents, (size_t)E*4);
        memcpy(lat_host, lb.contents, (size_t)L*4);
    }
    return 1;
}
/* MoE FFN phase B: up(acc) + shared-w2(device relu'd b), summed into out. */
int cwick_metal_nc_moe_phaseB_bridge(const void *up, const void *sw2,
        const float *acc, float *out, int64_t H, int64_t L, int64_t si) {
    if (!g_pso_nc_gemv || !up || !acc || !out) return 0;
    @autoreleasepool {
        id<MTLBuffer> bu; size_t ou;
        if (!nc_bindw(up, (size_t)H * L * 2, &bu, &ou)) return 0;
        id<MTLBuffer> bsw2=nil; size_t osw2=0;
        bool hs = sw2 && nc_bindw(sw2, (size_t)H * si * 2, &bsw2, &osw2);
        id<MTLBuffer> accb=fbbuf(&fb_accb,L), ub=fbbuf(&fb_u,H), shb=fbbuf(&fb_sh,H);
        id<MTLBuffer> bb=fb_b;
        if (!accb||!ub) return 0;
        if (hs && !bb) hs=false;
        memcpy(accb.contents, acc, (size_t)L*4);
        id<MTLCommandBuffer> cb=[g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if (!enc) return 0;
        uint32_t Hv=(uint32_t)H, Lv=(uint32_t)L, Sv=(uint32_t)si;
        [enc setComputePipelineState:g_pso_nc_gemv];
        [enc setBuffer:bu offset:ou atIndex:0]; [enc setBuffer:accb offset:0 atIndex:1]; [enc setBuffer:ub offset:0 atIndex:2];
        [enc setBytes:&Lv length:4 atIndex:3]; [enc setBytes:&Hv length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Hv,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        if (hs) {
            [enc setBuffer:bsw2 offset:osw2 atIndex:0]; [enc setBuffer:bb offset:0 atIndex:1]; [enc setBuffer:shb offset:0 atIndex:2];
            [enc setBytes:&Sv length:4 atIndex:3]; [enc setBytes:&Hv length:4 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Hv,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:g_pso_nc_add];
            [enc setBuffer:ub offset:0 atIndex:0]; [enc setBuffer:shb offset:0 atIndex:1]; [enc setBytes:&Hv length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(Hv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        }
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, ub.contents, (size_t)H*4);
    }
    return 1;
}

int cwick_metal_nc_rmsnorm_run(const float *x, const void *w, float *out,
                              int64_t nvec, int64_t H, float eps) {
    if (!g_pso_nc_rmsnorm || nvec <= 0 || H <= 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> bx=[g_dev newBufferWithBytes:x length:(NSUInteger)(nvec*H)*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw=[g_dev newBufferWithBytes:w length:(NSUInteger)H*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo=[g_dev newBufferWithLength:(NSUInteger)(nvec*H)*4 options:MTLResourceStorageModeShared];
        if(!bx||!bw||!bo) return 0;
        id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if(!enc) return 0; uint32_t Hv=(uint32_t)H;
        [enc setComputePipelineState:g_pso_nc_rmsnorm];
        [enc setBuffer:bx offset:0 atIndex:0]; [enc setBuffer:bw offset:0 atIndex:1]; [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&eps length:4 atIndex:3]; [enc setBytes:&Hv length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)nvec,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted||cb.error) return 0;
        memcpy(out,bo.contents,(size_t)(nvec*H)*4);
    }
    return 1;
}

int cwick_metal_nc_wide_read_run(const float *streams, int64_t nres, int64_t H,
                                const float *rl, float *mix) {
    if (!g_pso_nc_wide_read || nres <= 0 || H <= 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> bs=[g_dev newBufferWithBytes:streams length:(NSUInteger)(nres*H)*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> br=[g_dev newBufferWithBytes:rl length:(NSUInteger)nres*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo=[g_dev newBufferWithLength:(NSUInteger)H*4 options:MTLResourceStorageModeShared];
        if(!bs||!br||!bo) return 0;
        id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if(!enc) return 0; uint32_t nrv=(uint32_t)nres, Hv=(uint32_t)H;
        [enc setComputePipelineState:g_pso_nc_wide_read];
        [enc setBuffer:bs offset:0 atIndex:0]; [enc setBuffer:br offset:0 atIndex:1];
        [enc setBytes:&nrv length:4 atIndex:2]; [enc setBytes:&Hv length:4 atIndex:3];
        [enc setBuffer:bo offset:0 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(Hv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted||cb.error) return 0;
        memcpy(mix,bo.contents,(size_t)H*4);
    }
    return 1;
}
int cwick_metal_nc_wide_write_run(float *streams, int64_t nres, int64_t H,
                                 const float *upd, const float *wl, const float *rtl,
                                 float mf) {
    if (!g_pso_nc_wide_write || nres <= 0 || H <= 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> bs=[g_dev newBufferWithBytes:streams length:(NSUInteger)(nres*H)*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bu=[g_dev newBufferWithBytes:upd length:(NSUInteger)H*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw=[g_dev newBufferWithBytes:wl length:(NSUInteger)nres*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> brt=[g_dev newBufferWithBytes:rtl length:(NSUInteger)nres*4 options:MTLResourceStorageModeShared];
        if(!bs||!bu||!bw||!brt) return 0;
        id<MTLCommandBuffer> cb=[g_queue commandBuffer]; id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if(!enc) return 0; uint32_t nrv=(uint32_t)nres, Hv=(uint32_t)H;
        [enc setComputePipelineState:g_pso_nc_wide_write];
        [enc setBuffer:bs offset:0 atIndex:0]; [enc setBuffer:bu offset:0 atIndex:1];
        [enc setBuffer:bw offset:0 atIndex:2]; [enc setBuffer:brt offset:0 atIndex:3];
        [enc setBytes:&nrv length:4 atIndex:4]; [enc setBytes:&Hv length:4 atIndex:5]; [enc setBytes:&mf length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(Hv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if(cb.status!=MTLCommandBufferStatusCompleted||cb.error) return 0;
        memcpy(streams,bs.contents,(size_t)(nres*H)*4);
    }
    return 1;
}

int cwick_metal_nc_router_run(const float *gate, const float *bias, int *ids,
                             float *wts, int64_t E, int64_t topk, float rscale) {
    if (!g_pso_nc_router || !gate || !bias || !ids || !wts) return 0;
    @autoreleasepool {
        id<MTLBuffer> bg = [g_dev newBufferWithBytes:gate length:(NSUInteger)E*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [g_dev newBufferWithBytes:bias length:(NSUInteger)E*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bi = [g_dev newBufferWithLength:(NSUInteger)topk*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [g_dev newBufferWithLength:(NSUInteger)topk*4 options:MTLResourceStorageModeShared];
        if (!bg || !bb || !bi || !bw) return 0;
        id<MTLCommandBuffer> cb=[g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if (!enc) return 0;
        uint32_t Ev=(uint32_t)E, Tv=(uint32_t)topk;
        [enc setComputePipelineState:g_pso_nc_router];
        [enc setBuffer:bg offset:0 atIndex:0]; [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:bi offset:0 atIndex:2]; [enc setBuffer:bw offset:0 atIndex:3];
        [enc setBytes:&Ev length:4 atIndex:4]; [enc setBytes:&Tv length:4 atIndex:5]; [enc setBytes:&rscale length:4 atIndex:6];
        [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(ids, bi.contents, (size_t)topk*4);
        memcpy(wts, bw.contents, (size_t)topk*4);
    }
    return 1;
}

int cwick_metal_nc_mxfp4_run(const void *pak, const void *scl, const float *x,
                            float *out, int64_t n, int64_t k) {
    if (!g_pso_nc_mxfp4 || !pak || !scl || !x || !out || n <= 0 || k <= 0) return 0;
    @autoreleasepool {
        id<MTLBuffer> bp, bs; size_t op, os;
        if (!nc_bindw(pak, (size_t)n * (k >> 1), &bp, &op)) return 0;
        if (!nc_bindw(scl, (size_t)n * (k >> 5), &bs, &os)) return 0;
        id<MTLBuffer> bx = [g_dev newBufferWithBytes:x length:(NSUInteger)k*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_dev newBufferWithLength:(NSUInteger)n*4 options:MTLResourceStorageModeShared];
        if (!bx || !bo) return 0;
        id<MTLCommandBuffer> cb=[g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
        if (!enc) return 0;
        uint32_t kv=(uint32_t)k, nv=(uint32_t)n;
        [enc setComputePipelineState:g_pso_nc_mxfp4];
        [enc setBuffer:bp offset:op atIndex:0]; [enc setBuffer:bs offset:os atIndex:1];
        [enc setBuffer:bx offset:0 atIndex:2]; [enc setBuffer:bo offset:0 atIndex:3];
        [enc setBytes:&kv length:4 atIndex:4]; [enc setBytes:&nv length:4 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nv,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, bo.contents, (size_t)n*4);
    }
    return 1;
}

int cwick_metal_nc_dense_ffn_bridge(const void *w1, const void *w2,
        const float *x, float *out, int64_t H, int64_t I) {
    if (!g_pso_nc_gemv || !g_pso_nc_relu2 || !w1 || !w2 || !x || !out) return 0;
    @autoreleasepool {
        id<MTLBuffer> bw1, bw2; size_t o1, o2;
        if (!nc_bindw(w1, (size_t)I * H * 2, &bw1, &o1)) return 0;
        if (!nc_bindw(w2, (size_t)H * I * 2, &bw2, &o2)) return 0;
        id<MTLBuffer> bx = [g_dev newBufferWithBytes:x length:(NSUInteger)H*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [g_dev newBufferWithLength:(NSUInteger)I*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_dev newBufferWithLength:(NSUInteger)H*4 options:MTLResourceStorageModeShared];
        if (!bx || !bb || !bo) return 0;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        uint32_t Hv=(uint32_t)H, Iv=(uint32_t)I; float lim=16.0f;
        [enc setComputePipelineState:g_pso_nc_gemv];
        [enc setBuffer:bw1 offset:o1 atIndex:0]; [enc setBuffer:bx offset:0 atIndex:1]; [enc setBuffer:bb offset:0 atIndex:2];
        [enc setBytes:&Hv length:4 atIndex:3]; [enc setBytes:&Iv length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Iv,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:g_pso_nc_relu2];
        [enc setBuffer:bb offset:0 atIndex:0]; [enc setBytes:&Iv length:4 atIndex:1]; [enc setBytes:&lim length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(Iv,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:g_pso_nc_gemv];
        [enc setBuffer:bw2 offset:o2 atIndex:0]; [enc setBuffer:bb offset:0 atIndex:1]; [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBytes:&Iv length:4 atIndex:3]; [enc setBytes:&Hv length:4 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Hv,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, bo.contents, (size_t)H*4);
    }
    return 1;
}

int cwick_metal_nc_l2norm_run(float *vec, int64_t heads, int64_t hd,
                              float eps, float scale) {
    if (!g_pso_nc_l2norm || heads <= 0 || hd <= 0) return 0;
    @autoreleasepool {
        size_t b = (size_t)heads * hd * 4;
        id<MTLBuffer> bv = [g_dev newBufferWithBytes:vec length:b options:MTLResourceStorageModeShared];
        if (!bv) return 0;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_pso_nc_l2norm];
        [enc setBuffer:bv offset:0 atIndex:0];
        [enc setBytes:&eps length:4 atIndex:1];
        [enc setBytes:&scale length:4 atIndex:2];
        uint32_t hdv = (uint32_t)hd; [enc setBytes:&hdv length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(vec, bv.contents, b);
    }
    return 1;
}
int cwick_metal_nc_gate_run(float *t, const float *g, int64_t n) {
    if (!g_pso_nc_gate || n <= 0) return 0;
    @autoreleasepool {
        size_t b = (size_t)n * 4;
        id<MTLBuffer> bt = [g_dev newBufferWithBytes:t length:b options:MTLResourceStorageModeShared];
        id<MTLBuffer> bg = [g_dev newBufferWithBytes:g length:b options:MTLResourceStorageModeShared];
        if (!bt || !bg) return 0;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_pso_nc_gate];
        [enc setBuffer:bt offset:0 atIndex:0];
        [enc setBuffer:bg offset:0 atIndex:1];
        uint32_t nv = (uint32_t)n; [enc setBytes:&nv length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(t, bt.contents, b);
    }
    return 1;
}
int cwick_metal_nc_grmsnorm_run(float *acc, const void *onorm, int64_t nv,
                                int64_t dv, float eps) {
    if (!g_pso_nc_grmsnorm || nv <= 0 || dv <= 0) return 0;
    @autoreleasepool {
        size_t ab = (size_t)nv * dv * 4, ob = (size_t)nv * dv * 2;
        id<MTLBuffer> ba = [g_dev newBufferWithBytes:acc length:ab options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_dev newBufferWithBytes:onorm length:ob options:MTLResourceStorageModeShared];
        if (!ba || !bo) return 0;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_pso_nc_grmsnorm];
        [enc setBuffer:ba offset:0 atIndex:0];
        [enc setBuffer:bo offset:0 atIndex:1];
        [enc setBytes:&eps length:4 atIndex:2];
        uint32_t dvv = (uint32_t)dv; [enc setBytes:&dvv length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(acc, ba.contents, ab);
    }
    return 1;
}

int cwick_metal_nc_delta_run(float *ssm, float *acc, const float *q,
                            const float *k, const float *v, const float *dec,
                            const float *bet, const void *Alog, const void *dtb,
                            int64_t nq, int64_t nv, int64_t HH, int64_t dk,
                            int64_t dv) {
    if (!g_pso_nc_delta) return 0;
    @autoreleasepool {
        struct { uint32_t nq, nv, HH, dk, dv; } a = {
            (uint32_t)nq, (uint32_t)nv, (uint32_t)HH, (uint32_t)dk, (uint32_t)dv };
        const size_t ssmb = (size_t)nv * dv * dk * 4, accb = (size_t)nv * dv * 4;
        const size_t qb = (size_t)nq * dk * 4, kb = (size_t)nv * HH * dk * 4;
        const size_t vb = (size_t)nv * HH * dv * 4, decb = (size_t)nq * 4;
        const size_t betb = (size_t)nq * HH * 4, alb = (size_t)nv * 2;
        id<MTLBuffer> bssm = [g_dev newBufferWithBytes:ssm length:ssmb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bacc = [g_dev newBufferWithLength:accb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bq = [g_dev newBufferWithBytes:q length:qb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bk = [g_dev newBufferWithBytes:k length:kb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bv = [g_dev newBufferWithBytes:v length:vb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdec = [g_dev newBufferWithBytes:dec length:decb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbet = [g_dev newBufferWithBytes:bet length:betb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bal = [g_dev newBufferWithBytes:Alog length:alb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdt = [g_dev newBufferWithBytes:dtb length:alb options:MTLResourceStorageModeShared];
        if (!bssm || !bacc || !bq || !bk || !bv || !bdec || !bbet || !bal || !bdt) return 0;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_pso_nc_delta];
        [enc setBuffer:bssm offset:0 atIndex:0];
        [enc setBuffer:bacc offset:0 atIndex:1];
        [enc setBuffer:bq offset:0 atIndex:2];
        [enc setBuffer:bk offset:0 atIndex:3];
        [enc setBuffer:bv offset:0 atIndex:4];
        [enc setBuffer:bdec offset:0 atIndex:5];
        [enc setBuffer:bbet offset:0 atIndex:6];
        [enc setBuffer:bal offset:0 atIndex:7];
        [enc setBuffer:bdt offset:0 atIndex:8];
        [enc setBytes:&a length:sizeof(a) atIndex:9];
        NSUInteger total = (NSUInteger)(nv * dv);
        [enc dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(ssm, bssm.contents, ssmb);
        memcpy(acc, bacc.contents, accb);
    }
    return 1;
}

int cwick_metal_nc_conv_run(const void *w, float *state_host, const float *x,
                            float *out, int64_t dim, int64_t K) {
    if (!g_pso_nc_conv || dim <= 0 || K <= 0 || !w || !state_host || !x || !out)
        return 0;
    @autoreleasepool {
        const size_t wb = (size_t)dim * K * 2, sb = (size_t)K * dim * 4;
        const size_t xb = (size_t)dim * 4, ob = xb;
        id<MTLBuffer> bw = [g_dev newBufferWithBytes:w length:wb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs = [g_dev newBufferWithBytes:state_host length:sb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx = [g_dev newBufferWithBytes:x length:xb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [g_dev newBufferWithLength:ob options:MTLResourceStorageModeShared];
        if (!bw || !bs || !bx || !bo) return 0;
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (!enc) return 0;
        [enc setComputePipelineState:g_pso_nc_conv];
        [enc setBuffer:bs offset:0 atIndex:0];
        [enc setBuffer:bx offset:0 atIndex:1];
        [enc setBuffer:bo offset:0 atIndex:2];
        [enc setBuffer:bw offset:0 atIndex:3];
        uint32_t dd = (uint32_t)dim, kk = (uint32_t)K;
        [enc setBytes:&dd length:4 atIndex:4];
        [enc setBytes:&kk length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake((NSUInteger)dim, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(state_host, bs.contents, sb);
        memcpy(out, bo.contents, ob);
    }
    return 1;
}

int cwick_metal_gemm_bf16(const void *w_bf16, const float *x, float *out,
                          uint32_t k, uint32_t n, uint32_t m) {
    /* Whole 64-column tiles only, and the weight mapping must be 8-byte
     * aligned (a safetensors tensor can start at 8-mod-16) while the
     * activation buffer needs 16 for its float4 loads. Anything else is the
     * caller's cblas path; there is no second GPU kernel, because a
     * scalar-FMA one measured the same as the CPU (see the shader comment). */
    if (!g_pso_bf16_mma || (n % 64u) != 0u || m < 16u) return 0;
    if (((uintptr_t)w_bf16 & 7u) != 0u || ((uintptr_t)x & 15u) != 0u) return 0;
    return bf16_gemm_mma_run(w_bf16, x, out, k, n, m);
}

/* ---- Qwen4 full-attention prefill on the GPU ------------------------
 * See the shader comment for the tiling. Two things this bridge has to get
 * right and a third it must not:
 *
 *  1. The KV cache is the only pointer that may be wrapped no-copy. It is a
 *     process-lifetime allocation of max_seq rows, so the wrap is done over
 *     the WHOLE array (`kcap`), not over the rows this call happens to
 *     touch: newBufferWithBytesNoCopy fixes the length at creation, and a
 *     view created for the first 512 rows would leave every later call
 *     indexing past the end of the buffer.
 *  2. q/gate and the output are per-layer scratch that malloc frees between
 *     calls, so they are copied into persistent shared buffers instead of
 *     being wrapped. Wrapping freed-and-remapped memory would eventually
 *     hand the GPU a pointer into a hole.
 *  3. It must not silently run with a shape the kernel does not implement:
 *     HD is baked at 256 and heads are paired, so anything else returns 0
 *     and the caller keeps the CPU path. */
static id<MTLBuffer> g_qa_q, g_qa_o;
static size_t        g_qa_qcap, g_qa_ocap;

/* prof: split the attention bridge's wall time into GPU execution and the
 * encode/submit/wait overhead. A call that measures 3x the standalone probe
 * has to be attributed before anything is optimised. */
static uint64_t g_qa_wall_ns, g_qa_gpu_ns;
static uint64_t g_qa_view_ns, g_qa_copy_ns, g_qa_gap_ns;
static uint64_t g_qa_enc_ns, g_qa_commit_ns, g_qa_wait_ns;
static long g_qa_n;
void cwick_metal_q4_attn_prof(uint64_t *wall_ns, uint64_t *gpu_ns, long *calls) {
    if (wall_ns) *wall_ns = g_qa_wall_ns;
    if (gpu_ns) *gpu_ns = g_qa_gpu_ns;
    if (calls) *calls = g_qa_n;
}
void cwick_metal_q4_attn_prof2(uint64_t *view_ns, uint64_t *copy_ns,
                               uint64_t *gap_ns) {
    if (view_ns) *view_ns = g_qa_view_ns;
    if (copy_ns) *copy_ns = g_qa_copy_ns;
    if (gap_ns) *gap_ns = g_qa_gap_ns;
}
void cwick_metal_q4_attn_prof3(uint64_t *enc_ns, uint64_t *commit_ns,
                               uint64_t *wait_ns) {
    if (enc_ns) *enc_ns = g_qa_enc_ns;
    if (commit_ns) *commit_ns = g_qa_commit_ns;
    if (wait_ns) *wait_ns = g_qa_wait_ns;
}

int cwick_metal_q4_attn(const float *qg, const float *kc, const float *vc,
                        float *out, int64_t n, int64_t pos, int64_t kcap,
                        int H, int KVH, int HD, float scale) {
    if (!g_pso_q4attn || !g_queue) return 0;
    if (HD != 256 || H <= 0 || KVH <= 0 || (H % KVH) != 0 || (H & 1)) return 0;
    if (n <= 0 || pos < 0 || kcap < pos + n) return 0;
    /* The matrix-unit kernel is the default because it is 3-4x faster on the
     * prefill shapes that matter; CWICK_Q4_ATTN_TC=0 keeps the scalar one
     * reachable for A/B and for bisecting a numerical complaint. */
    static int tc_on = -1;
    if (tc_on < 0) {
        const char *v = getenv("CWICK_Q4_ATTN_TC");
        tc_on = (v && *v && *v == '0') ? 0 : 1;
    }
    const int use_tc = tc_on && g_pso_q4attn_tc && (H % KVH) == 0;
    const uint64_t qa_t0 = arena_ticks();
    @autoreleasepool {
        const size_t qbytes = (size_t)n * 2 * (size_t)H * (size_t)HD * sizeof(float);
        const size_t obytes = (size_t)n * (size_t)H * (size_t)HD * sizeof(float);
        const size_t kbytes = (size_t)kcap * (size_t)KVH * (size_t)HD * sizeof(float);
        id<MTLBuffer> bk = nil, bv = nil;
        size_t ko = 0, vo = 0;
        const uint64_t tv0 = arena_ticks();
        const size_t row_bytes = (size_t)KVH * (size_t)HD * sizeof(float);
        const size_t live = (size_t)(pos + n) * row_bytes;
        if (!(bk = kap_view_of(kc, live, kbytes, &ko))) {
            if (g_mdiag_left > 0) { g_mdiag_left--;
                fprintf(stderr, "cwick: q4 attn refused: K view ptr=%p live=%zu cap=%zu\n",
                        (const void *)kc, live, kbytes); }
            return 0;
        }
        if (!(bv = kap_view_of(vc, live, kbytes, &vo))) {
            if (g_mdiag_left > 0) { g_mdiag_left--;
                fprintf(stderr, "cwick: q4 attn refused: V view ptr=%p live=%zu cap=%zu\n",
                        (const void *)vc, live, kbytes); }
            return 0;
        }
        g_qa_view_ns += arena_ticks() - tv0;
        const uint64_t tc0 = arena_ticks();
        id<MTLBuffer> bq = scratch(&g_qa_q, &g_qa_qcap, qbytes);
        id<MTLBuffer> bo = scratch(&g_qa_o, &g_qa_ocap, obytes);
        if (!bq || !bo) {
            if (g_mdiag_left > 0) { g_mdiag_left--;
                fprintf(stderr, "cwick: q4 attn refused: scratch q=%zu o=%zu\n",
                        qbytes, obytes); }
            return 0;
        }
        memcpy(bq.contents, qg, qbytes);
        g_qa_copy_ns += arena_ticks() - tc0;

        struct { int n, pos, nkeys, H, KVH, group; float scale; } args;
        args.n = (int)n; args.pos = (int)pos; args.nkeys = (int)(pos + n);
        args.H = H; args.KVH = KVH; args.group = H / KVH; args.scale = scale;

        const uint64_t te0 = arena_ticks();
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (use_tc) {
            [enc setComputePipelineState:g_pso_q4attn_tc];
        } else {
            [enc setComputePipelineState:g_pso_q4attn];
        }
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bq offset:0  atIndex:1];
        [enc setBuffer:bk offset:ko atIndex:2];
        [enc setBuffer:bv offset:vo atIndex:3];
        [enc setBuffer:bo offset:0  atIndex:4];
        if (use_tc) {
            /* 64 stacked (token, head) rows per threadgroup, 8 simdgroups,
             * and 32/NV threadgroups per row block for the NV*8-dim slices
             * of the head dimension (z). */
            const int64_t rows = n * (int64_t)args.group;
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((rows + 63) / 64),
                                                  (NSUInteger)KVH,
                                                  (NSUInteger)(32 / g_q4attn_nv))
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 7) / 8),
                                                  (NSUInteger)((H + 1) / 2), 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        g_qa_enc_ns += arena_ticks() - te0;
        const CFAbsoluteTime tc = CFAbsoluteTimeGetCurrent();
        const uint64_t tk0 = arena_ticks();
        [cb commit];
        g_qa_commit_ns += arena_ticks() - tk0;
        const uint64_t tw0 = arena_ticks();
        [cb waitUntilCompleted];
        g_qa_wait_ns += arena_ticks() - tw0;
        g_qa_wall_ns += arena_ticks() - qa_t0;
        g_qa_n++;
        if (cwick_cb_start(cb) > 0.0 && cwick_cb_end(cb) > cwick_cb_start(cb)) {
            g_qa_gpu_ns += (uint64_t)((cwick_cb_end(cb) - cwick_cb_start(cb)) * 1e9);
            if (cwick_cb_start(cb) > tc)
                g_qa_gap_ns += (uint64_t)((cwick_cb_start(cb) - tc) * 1e9);
        }
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
            if (g_mdiag_left > 0) { g_mdiag_left--;
                fprintf(stderr, "cwick: q4 attn refused: cb status=%d err=%s\n",
                        (int)cb.status,
                        cb.error ? cb.error.localizedDescription.UTF8String : "none"); }
            return 0;
        }
        memcpy(out, bo.contents, obytes);
    }
    return 1;
}

/* ---- Muse-Glimmer prefill attention ---------------------------------
 * One dispatch per layer covers every query row of the chunk: graph
 * (ceil(rows/8), H/2, 1) with 128 threads. K/V live in the f32 layer cache
 * laid out [kvh][cap][hd]; the two kv heads are resolved as two views of
 * the same mmap arena so only the populated prefix of each is adopted. */
int cwick_metal_mg_attn(const float *q, const float *kc, const float *vc,
                        float *out, int64_t n, int64_t pos, int64_t kcap,
                        int H, int KVH, int HD, int window, float scale) {
    if (!g_pso_mg_attn || !g_queue) return 0;
    if (HD != 128 || H < 2 || (H & 1) || KVH < 1 || KVH > 2 || H % KVH) return 0;
    if (((H / KVH) & 1)) return 0;
    if (n <= 0 || pos < 0 || kcap < pos + n) return 0;
    if (((uintptr_t)kc & 4095u) || ((uintptr_t)vc & 4095u)) return 0;
    const size_t kbytes = (size_t)kcap * (size_t)HD * sizeof(float);
    if (kbytes & 4095u) return 0;   /* second kv head must start page-aligned */
    @autoreleasepool {
        const size_t qbytes = (size_t)n * (size_t)H * (size_t)HD * sizeof(float);
        const size_t live = (size_t)(pos + n) * (size_t)HD * sizeof(float);
        id<MTLBuffer> bk0 = nil, bk1 = nil, bv0 = nil, bv1 = nil;
        size_t ko0 = 0, ko1 = 0, vo0 = 0, vo1 = 0;
        if (!(bk0 = kap_view_of(kc, live, kbytes, &ko0))) return 0;
        if (!(bv0 = kap_view_of(vc, live, kbytes, &vo0))) return 0;
        if (KVH > 1) {
            if (!(bk1 = kap_view_of(kc + (size_t)kcap * (size_t)HD, live, kbytes, &ko1)))
                return 0;
            if (!(bv1 = kap_view_of(vc + (size_t)kcap * (size_t)HD, live, kbytes, &vo1)))
                return 0;
        } else {
            bk1 = bk0; bv1 = bv0; ko1 = ko0; vo1 = vo0;
        }
        static id<MTLBuffer> g_mga_q = nil, g_mga_o = nil;
        static size_t g_mga_qcap = 0, g_mga_ocap = 0;
        id<MTLBuffer> bq = scratch(&g_mga_q, &g_mga_qcap, qbytes);
        id<MTLBuffer> bo = scratch(&g_mga_o, &g_mga_ocap, qbytes);
        if (!bq || !bo) return 0;
        memcpy(bq.contents, q, qbytes);

        struct { int n, pos, nkeys, H, KVH, group, window; float scale; } args;
        args.n = (int)n; args.pos = (int)pos; args.nkeys = (int)(pos + n);
        args.H = H; args.KVH = KVH; args.group = H / KVH;
        args.window = window; args.scale = scale;

        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_mg_attn];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bq  offset:0   atIndex:1];
        [enc setBuffer:bk0 offset:ko0 atIndex:2];
        [enc setBuffer:bk1 offset:ko1 atIndex:3];
        [enc setBuffer:bv0 offset:vo0 atIndex:4];
        [enc setBuffer:bv1 offset:vo1 atIndex:5];
        [enc setBuffer:bo  offset:0   atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((NSUInteger)((n + 7) / 8),
                                              (NSUInteger)(H / 2), 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, bo.contents, qbytes);
    }
    return 1;
}

/* ---- plain f32 linear for the speech stages -------------------------
 * w is [n][k] row-major and stays exactly as the checkpoint mapped it;
 * x is [m][k], out is [m][n]. Returns 0 whenever the shape or alignment
 * does not suit the kernel, so the caller can fall back to Accelerate. */
static id<MTLBuffer> g_f32_x, g_f32_o;
static size_t        g_f32_x_cap, g_f32_o_cap;

int cwick_metal_gemm_f32_bridge(const float *w, const float *x, float *out,
                                uint32_t k, uint32_t n, uint32_t m) {
    if (!g_pso_f32_gemm || !w || !x || !out || !k || !n || !m) return 0;
    if ((k % 4u) != 0u) return 0;
    if (((uintptr_t)w & 15u) != 0u || ((uintptr_t)x & 15u) != 0u) return 0;
    const size_t wbytes = (size_t)n * k * sizeof(float);
    const size_t xbytes = (size_t)m * k * sizeof(float);
    const size_t obytes = (size_t)m * n * sizeof(float);

    @autoreleasepool {
        id<MTLBuffer> bw = nil;
        size_t woff = 0;
        if (!arena_view(w, wbytes, &bw, &woff) &&
            !view_of(w, wbytes, &bw, &woff)) {
            /* Copying a whole projection every call would cost more than the
             * GEMM saves, so an unmappable weight is a fall-back, not a path. */
            return 0;
        }
        id<MTLBuffer> bx = scratch(&g_f32_x, &g_f32_x_cap, xbytes);
        id<MTLBuffer> bo = scratch(&g_f32_o, &g_f32_o_cap, obytes);
        if (!bx || !bo) return 0;
        memcpy(bx.contents, x, xbytes);

        NSUInteger nsg = 8;
        if (nsg > n) nsg = n;
        NSUInteger tpt = nsg * 32;
        struct { uint32_t k, n, m, stride; } args = { k, n, m, k };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        if (!cb) return 0;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:g_pso_f32_gemm];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:bw offset:woff atIndex:1];
        [enc setBuffer:bx offset:0 atIndex:2];
        [enc setBuffer:bo offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n + nsg - 1) / nsg, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tpt, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return 0;
        memcpy(out, bo.contents, obytes);
    }
    return 1;
}

/* ---- batched BF16 GEMV ---------------------------------------------
 * The resident BF16 projections (KDA q/k/v, MLA q_a/kv_a) are big enough
 * that the GPU beats the CPU pool by ~2.4x (311 us vs 745 us for a
 * [8192,4096] matrix), but a commit+wait round trip costs ~450 us of
 * scheduling on top, so issuing them one at a time loses. Grouping the
 * independent projections of one sublayer into a single command buffer
 * pays the round trip once and lets the GPU work overlap inside it.
 *
 * Deliberately smaller in scope than the FP8 batch: no scale tensors, no
 * two-wave dependency tracking, and a fixed item array -- the callers only
 * ever group a handful of projections that share one input. Anything the
 * batch cannot serve (a non-arena, non-view weight pointer) marks it bad
 * and the caller redoes that group on the serial path, so a mistake costs
 * a fallback, not a wrong answer. */
#define CWICK_BF16_BATCH_MAX 128

struct cwick_bf16_batch_s {
    id<MTLCommandBuffer>         cb;
    id<MTLComputeCommandEncoder> enc;
    id<MTLBuffer>                args;      /* cwick_metal_bf16_args array */
    NSUInteger                   args_cap, args_n;
    id<MTLBuffer>                bx, bo;    /* x and out staging */
    size_t                       bx_cap, bo_cap, bx_used, bo_used;
    int                          n, bad;
    struct {
        /* The views outlive the batch (g_views / the arenas hold them for
         * the process), so an unretained reference is safe here and keeps
         * the ARC-out-of-malloc'd-memory hazard away. */
        __unsafe_unretained id<MTLBuffer> b;
        /* Output staging in force when this item was registered. The staging
         * buffer is replaced when a batch outgrows it, and the retired one
         * still holds this item's rows; reading the current one at the same
         * offset returns its zeroed prefix. Unretained for the same reason as
         * `b`: the command buffer retains every resource bound to its
         * encoders, so the retired buffer outlives this batch. */
        __unsafe_unretained id<MTLBuffer> ob;
        size_t                  woff;
        size_t                  xoff;
        size_t                  ooff;
        void                   *dst;
        size_t                  obytes;
        uint32_t                k, cols, nsg;
    } it[CWICK_BF16_BATCH_MAX];
};

/* Per slot, for the same reason as the FP8 batch: two concurrent generations
 * sharing one struct would each reset it and encode over the other's offsets. */
#define CWICK_METAL_BF16_BATCH_SLOTS 4
static struct cwick_bf16_batch_s *g_bf16_batch[CWICK_METAL_BF16_BATCH_SLOTS];

void *cwick_metal_bf16_batch_begin_bridge(int slot) {
    if (!g_pso_bf16 || !g_queue) return NULL;
    if (slot < 0) slot = 0;
    if (slot >= (int)CWICK_METAL_BF16_BATCH_SLOTS)
        slot = CWICK_METAL_BF16_BATCH_SLOTS - 1;
    if (!g_bf16_batch[slot]) {
        g_bf16_batch[slot] = calloc(1, sizeof(struct cwick_bf16_batch_s));
        if (!g_bf16_batch[slot]) return NULL;
    }
    struct cwick_bf16_batch_s *b = g_bf16_batch[slot];
    b->cb = nil; b->enc = nil;
    b->args_n = 0; b->bx_used = 0; b->bo_used = 0;
    b->n = 0; b->bad = 0;
    return b;
}

int cwick_metal_bf16_batch_add_bridge(void *vb, const void *w_bf16,
                                     const float *x, float *out,
                                     uint32_t k, uint32_t cols) {
    struct cwick_bf16_batch_s *b = (struct cwick_bf16_batch_s *)vb;
    if (!b || b->bad || !w_bf16 || !x || !out || !k || !cols) return 0;
    if (k % 8u != 0u || ((uintptr_t)w_bf16 & 7u) != 0u) { b->bad = 1; return 0; }
    if (b->n >= CWICK_BF16_BATCH_MAX) { b->bad = 1; return 0; }

    const size_t wbytes = (size_t)cols * k * sizeof(uint16_t);
    const size_t xbytes = (size_t)k * sizeof(float);
    const size_t obytes = (size_t)cols * sizeof(float);

    /* nil first: arena_view/view_of release the out-param's old value. */
    id<MTLBuffer> bw = nil;
    size_t woff = 0;
    if (!arena_view(w_bf16, wbytes, &bw, &woff) &&
        !view_of(w_bf16, wbytes, &bw, &woff)) {
        /* A weight Metal cannot adopt without a copy: refuse and let the
         * caller fall back, exactly like the FP8 batch does. */
        b->bad = 1;
        return 0;
    }

    size_t xoff = ((b->bx_used + 63u) & ~(size_t)63u);
    size_t ooff = ((b->bo_used + 63u) & ~(size_t)63u);
    size_t xneed = xoff + xbytes, oneed = ooff + obytes;
    if (!b->bx || b->bx_cap < xneed) {
        size_t want = b->bx_cap ? b->bx_cap * 2 : (1u << 20);
        if (want < xneed) want = xneed;
        id<MTLBuffer> nb = [g_dev newBufferWithLength:want
                                             options:MTLResourceStorageModeShared];
        if (!nb) { b->bad = 1; return 0; }
        b->bx = nb; b->bx_cap = want;
    }
    if (!b->bo || b->bo_cap < oneed) {
        size_t want = b->bo_cap ? b->bo_cap * 2 : (1u << 20);
        if (want < oneed) want = oneed;
        id<MTLBuffer> nb = [g_dev newBufferWithLength:want
                                             options:MTLResourceStorageModeShared];
        if (!nb) { b->bad = 1; return 0; }
        b->bo = nb; b->bo_cap = want;
    }
    b->bx_used = xneed; b->bo_used = oneed;
    memcpy((uint8_t *)b->bx.contents + xoff, x, xbytes);

    NSUInteger nsg = (g_tpt ? g_tpt : 256) / 32;
    if (nsg > cols) nsg = cols;
    if (nsg < 1) nsg = 1;

    b->it[b->n].b = bw;
    b->it[b->n].ob = b->bo;
    b->it[b->n].woff = woff;
    b->it[b->n].xoff = xoff;
    b->it[b->n].ooff = ooff;
    b->it[b->n].dst = out;
    b->it[b->n].obytes = obytes;
    b->it[b->n].k = k;
    b->it[b->n].cols = cols;
    b->it[b->n].nsg = (uint32_t)nsg;
    b->n++;
    return 1;
}

int cwick_metal_bf16_batch_end_bridge(void *vb) {
    struct cwick_bf16_batch_s *b = (struct cwick_bf16_batch_s *)vb;
    if (!b) return 0;
    if (b->bad) {
        /* One refused item makes the whole window unusable, and the caller
         * falls back for it. Tear the window down HERE rather than leaving an
         * open encoder for the next begin to drop: releasing a command buffer
         * that still owns a live encoder is undefined, and it surfaced as a
         * wild objc_release / SIGBUS a few hundred dispatches later. */
        if (b->enc) { [b->enc endEncoding]; b->enc = nil; }
        b->cb = nil;
        b->n = 0;
        return 0;
    }
    if (b->n == 0) return 1;

    if (b->args_n + (NSUInteger)b->n > b->args_cap || !b->args) {
        NSUInteger cap = b->args_cap ? b->args_cap : 16;
        while (cap < b->args_n + (NSUInteger)b->n) cap *= 2;
        id<MTLBuffer> na = [g_dev newBufferWithLength:(size_t)cap * CWICK_ARGS_STRIDE
                                             options:MTLResourceStorageModeShared];
        if (!na) { b->bad = 1; return 0; }
        b->args = na; b->args_cap = cap;
        b->args_n = 0;   /* the old contents were never committed */
    }

    /* Every item in this batch is a projection of the same `x` into its own
     * output buffer (see the call sites in attention.c), so the dispatches
     * are independent and may overlap. Serialised they measured ~118 GB/s. */
    b->cb = [g_queue commandBuffer];
    if (!b->cb) { b->bad = 1; return 0; }
    b->enc = cwick_concurrent_encoder(b->cb);
    if (!b->enc) { b->bad = 1; return 0; }
    [b->enc setComputePipelineState:g_pso_bf16];

    for (int i = 0; i < b->n; i++) {
        cwick_metal_bf16_args *ap =
            (cwick_metal_bf16_args *)((uint8_t *)b->args.contents +
                                     (size_t)b->args_n * CWICK_ARGS_STRIDE);
        ap->k = b->it[i].k;
        ap->cols = b->it[i].cols;
        ap->rows_per_tg = b->it[i].nsg;
        ap->pad1 = ap->pad2 = 0;
        [b->enc setBuffer:b->args offset:(NSUInteger)b->args_n * CWICK_ARGS_STRIDE
                    atIndex:0];
        [b->enc setBuffer:b->it[i].b offset:b->it[i].woff atIndex:1];
        [b->enc setBuffer:b->bx offset:b->it[i].xoff atIndex:2];
        [b->enc setBuffer:b->bo offset:b->it[i].ooff atIndex:3];
        NSUInteger nsg = b->it[i].nsg;
        [b->enc dispatchThreadgroups:MTLSizeMake(1,
                    (b->it[i].cols + nsg - 1) / nsg, 1)
                threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
        b->args_n++;
    }
    [b->enc endEncoding];
    b->enc = nil;
    double _t0 = 0, _t1 = 0;
    if (getenv("CWICK_METAL_TIME")) _t0 = cwick_metal_now_s();
    [b->cb commit];
    [b->cb waitUntilCompleted];
    if (getenv("CWICK_METAL_TIME")) {
        _t1 = cwick_metal_now_s();
        fprintf(stderr, "Tbatch n=%d wait=%.1fus gpu=%.1fus\n", b->n,
                (_t1-_t0)*1e6, (cwick_cb_end(b->cb) - cwick_cb_start(b->cb))*1e6);
    }
    int ok = (b->cb.status == MTLCommandBufferStatusCompleted && !b->cb.error);
    if (ok)
        for (int i = 0; i < b->n; i++)
            memcpy(b->it[i].dst, (uint8_t *)b->it[i].ob.contents + b->it[i].ooff,
                   b->it[i].obytes);
    b->n = 0;
    return ok;
}

/* ---- Inkling packed NVFP4 / MXFP8 expert batches --------------------
 * One item is one token row. A 32-lane simdgroup owns one output row, and all
 * items are encoded concurrently into one command buffer. The expert bytes and
 * scales stay in the resident arena; only activations and results are staged. */
#define CWICK_IK_BATCH_MAX 128
#define CWICK_IK_BATCH_SLOTS 4

struct cwick_ik_batch_s {
    id<MTLCommandBuffer>         cb;
    id<MTLComputeCommandEncoder> enc;
    id<MTLBuffer>                args;
    NSUInteger                   args_cap;
    id<MTLBuffer>                bx, bo;
    size_t                       bx_cap, bo_cap, bx_used, bo_used;
    int                          n, bad;
    struct {
        __unsafe_unretained id<MTLBuffer> wb, sb;
        size_t                  woff, soff, xoff, ooff;
        void                   *dst;
        size_t                  obytes;
        uint32_t                k, cols, half, format;
        float                   global_scale;
    } it[CWICK_IK_BATCH_MAX];
};

static struct cwick_ik_batch_s *g_ik_batch[CWICK_IK_BATCH_SLOTS];

int cwick_metal_ik_packed_ready_bridge(void) {
    return (g_queue && g_pso_ik_nvfp4 && g_pso_ik_mxfp8) ? 1 : 0;
}

void *cwick_metal_ik_packed_batch_begin_bridge(int slot) {
    if (!cwick_metal_ik_packed_ready_bridge()) return NULL;
    if (slot < 0) slot = 0;
    if (slot >= CWICK_IK_BATCH_SLOTS) slot = CWICK_IK_BATCH_SLOTS - 1;
    if (!g_ik_batch[slot]) {
        g_ik_batch[slot] = calloc(1, sizeof(struct cwick_ik_batch_s));
        if (!g_ik_batch[slot]) return NULL;
    }
    struct cwick_ik_batch_s *b = g_ik_batch[slot];
    b->cb = nil; b->enc = nil;
    b->bx_used = b->bo_used = 0;
    b->n = 0; b->bad = 0;
    return b;
}

int cwick_metal_ik_packed_batch_add_bridge(void *vb, const void *packed,
                                          const void *scale, float global_scale,
                                          const float *x, float *out,
                                          uint32_t k, uint32_t cols,
                                          uint32_t half, uint32_t format) {
    struct cwick_ik_batch_s *b = (struct cwick_ik_batch_s *)vb;
    if (!b || b->bad || !packed || !scale || !x || !out || !k || !cols ||
        (format == 3u && !g_pso_ik_mxfp4) ||
        (k & 63u) || (format < 1u || format > 3u) || half > cols ||
        (format == 1u && half && (cols & 1u)) || b->n >= CWICK_IK_BATCH_MAX)
        return 0;
    /* format 3 (MXFP4) is byte-aligned by design (byte-load kernel); formats
     * 1/2 use packed uint/uint2 loads and need 4/8-byte alignment. */
    if ((format == 1u && ((uintptr_t)packed & 3u)) ||
        (format == 2u && ((uintptr_t)packed & 7u))) {
        b->bad = 1;
        return 0;
    }

    const size_t row_values = (size_t)cols * k;
    const size_t wbytes = (format == 1u || format == 3u) ? row_values / 2u : row_values;
    const size_t sbytes = format == 1u ? row_values / 16u : row_values / 32u;
    const size_t xbytes = (size_t)k * sizeof(float);
    const size_t obytes = (size_t)cols * sizeof(float);

    id<MTLBuffer> bw = nil, bs = nil;
    size_t woff = 0, soff = 0;
    if (!arena_view(packed, wbytes, &bw, &woff) &&
        !view_of(packed, wbytes, &bw, &woff)) {
        b->bad = 1;
        return 0;
    }
    if (!arena_view(scale, sbytes, &bs, &soff) &&
        !view_of(scale, sbytes, &bs, &soff)) {
        b->bad = 1;
        return 0;
    }

    size_t xoff = (b->bx_used + 63u) & ~(size_t)63u;
    size_t ooff = (b->bo_used + 63u) & ~(size_t)63u;
    size_t xneed = xoff + xbytes, oneed = ooff + obytes;
    if (!b->bx || b->bx_cap < xneed) {
        size_t want = b->bx_cap ? b->bx_cap * 2 : (1u << 20);
        if (want < xneed) want = xneed;
        id<MTLBuffer> nb = [g_dev newBufferWithLength:want
                                             options:MTLResourceStorageModeShared];
        if (!nb) { b->bad = 1; return 0; }
        b->bx = nb; b->bx_cap = want;
    }
    if (!b->bo || b->bo_cap < oneed) {
        size_t want = b->bo_cap ? b->bo_cap * 2 : (1u << 20);
        if (want < oneed) want = oneed;
        id<MTLBuffer> nb = [g_dev newBufferWithLength:want
                                             options:MTLResourceStorageModeShared];
        if (!nb) { b->bad = 1; return 0; }
        b->bo = nb; b->bo_cap = want;
    }
    b->bx_used = xneed; b->bo_used = oneed;
    memcpy((uint8_t *)b->bx.contents + xoff, x, xbytes);

    b->it[b->n].wb = bw; b->it[b->n].sb = bs;
    b->it[b->n].woff = woff; b->it[b->n].soff = soff;
    b->it[b->n].xoff = xoff; b->it[b->n].ooff = ooff;
    b->it[b->n].dst = out; b->it[b->n].obytes = obytes;
    b->it[b->n].k = k; b->it[b->n].cols = cols;
    b->it[b->n].half = half; b->it[b->n].format = format;
    b->it[b->n].global_scale = global_scale;
    b->n++;
    return 1;
}

int cwick_metal_ik_packed_batch_end_bridge(void *vb) {
    struct cwick_ik_batch_s *b = (struct cwick_ik_batch_s *)vb;
    if (!b) return 0;
    if (b->bad) return 0;
    if (b->n == 0) return 1;
    if (!b->args || b->args_cap < (NSUInteger)b->n) {
        NSUInteger cap = b->args_cap ? b->args_cap : 16;
        while (cap < (NSUInteger)b->n) cap *= 2;
        id<MTLBuffer> na = [g_dev newBufferWithLength:(size_t)cap * CWICK_ARGS_STRIDE
                                             options:MTLResourceStorageModeShared];
        if (!na) { b->bad = 1; return 0; }
        b->args = na; b->args_cap = cap;
    }

    b->cb = [g_queue commandBuffer];
    if (!b->cb) { b->bad = 1; return 0; }
    b->enc = cwick_concurrent_encoder(b->cb);
    if (!b->enc) { b->bad = 1; return 0; }
    for (int i = 0; i < b->n; i++) {
        cwick_metal_ik_packed_args *ap =
            (cwick_metal_ik_packed_args *)((uint8_t *)b->args.contents +
                                          (size_t)i * CWICK_ARGS_STRIDE);
        ap->k = b->it[i].k; ap->cols = b->it[i].cols;
        ap->half = b->it[i].half; ap->format = b->it[i].format;
        ap->global_scale = b->it[i].global_scale;
        [b->enc setComputePipelineState:(b->it[i].format == 1u
                                         ? g_pso_ik_nvfp4
                                         : (b->it[i].format == 2u
                                                ? g_pso_ik_mxfp8 : g_pso_ik_mxfp4))];
        [b->enc setBuffer:b->args offset:(NSUInteger)i * CWICK_ARGS_STRIDE atIndex:0];
        [b->enc setBuffer:b->it[i].wb offset:b->it[i].woff atIndex:1];
        [b->enc setBuffer:b->it[i].sb offset:b->it[i].soff atIndex:2];
        [b->enc setBuffer:b->bx offset:b->it[i].xoff atIndex:3];
        [b->enc setBuffer:b->bo offset:b->it[i].ooff atIndex:4];
        [b->enc dispatchThreadgroups:MTLSizeMake(b->it[i].cols, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [b->enc endEncoding];
    b->enc = nil;
    double t0 = 0, t1 = 0;
    if (getenv("CWICK_METAL_TIME")) t0 = cwick_metal_now_s();
    [b->cb commit];
    [b->cb waitUntilCompleted];
    if (getenv("CWICK_METAL_TIME")) {
        t1 = cwick_metal_now_s();
        fprintf(stderr, "Tik n=%d wait=%.1fus gpu=%.1fus\n", b->n,
                (t1 - t0) * 1e6, (cwick_cb_end(b->cb) - cwick_cb_start(b->cb)) * 1e6);
    }
    int ok = (b->cb.status == MTLCommandBufferStatusCompleted && !b->cb.error);
    if (ok)
        for (int i = 0; i < b->n; i++)
            memcpy(b->it[i].dst, (uint8_t *)b->bo.contents + b->it[i].ooff,
                   b->it[i].obytes);
    b->n = 0;
    return ok;
}

/* ------------------------------------------------------------------ */
/* Inkling fused packed expert pairs: W13 -> SiTU -> W2 in one command  */
/* ------------------------------------------------------------------ */
#define CWICK_IK_PAIR_MAX 128
#define CWICK_IK_PAIR_SLOTS 4

typedef struct { uint inter; float gate_cap; float up_cap; } cwick_ik_situ_args;

struct cwick_ik_pair_batch_s {
    id<MTLCommandBuffer> cb;
    id<MTLBuffer> args, bx, bgu, bact, bo, gammas;
    NSUInteger args_cap, gammas_cap;
    size_t bx_cap, bgu_cap, bact_cap, bo_cap;
    size_t bx_used, bgu_used, bact_used, bo_used;
    int n, bad;
    struct {
        __unsafe_unretained id<MTLBuffer> w13b, s13b, w2b, s2b;
        size_t w13off, s13off, w2off, s2off;
        size_t xoff, guoff, actoff, ooff, obytes;
        void *dst;
        uint32_t k, cols, k2, cols2, half, format;
        float g13, g2, gamma, gate_cap, up_cap;
    } it[CWICK_IK_PAIR_MAX];
};

static struct cwick_ik_pair_batch_s *g_ik_pair[CWICK_IK_PAIR_SLOTS];

void *cwick_metal_ik_pair_batch_begin_bridge(int slot) {
    if (!g_queue || !g_pso_ik_nvfp4 || !g_pso_ik_mxfp8 || !g_pso_ik_situ) return NULL;
    if (slot < 0) slot = 0;
    if (slot >= CWICK_IK_PAIR_SLOTS) slot = CWICK_IK_PAIR_SLOTS - 1;
    if (!g_ik_pair[slot]) {
        g_ik_pair[slot] = calloc(1, sizeof(struct cwick_ik_pair_batch_s));
        if (!g_ik_pair[slot]) return NULL;
    }
    struct cwick_ik_pair_batch_s *b = g_ik_pair[slot];
    b->cb = nil;
    b->bx_used = b->bgu_used = b->bact_used = b->bo_used = 0;
    b->n = 0; b->bad = 0;
    return b;
}

static int cwick_ik_pair_reserve(id<MTLBuffer> __strong *buf, size_t *cap,
                                 size_t *used, size_t bytes, size_t *off) {
    *off = (*used + 63u) & ~(size_t)63u;
    if (!*buf || *cap < *off + bytes) {
        size_t want = *cap ? *cap : (1u << 20);
        while (want < *off + bytes) want *= 2;
        id<MTLBuffer> nb = [g_dev newBufferWithLength:want
                                              options:MTLResourceStorageModeShared];
        if (!nb) return 0;
        *buf = nb; *cap = want;
    }
    *used = *off + bytes;
    return 1;
}

int cwick_metal_ik_pair_batch_add_bridge(void *vb,
        const void *w13, const void *s13, float g13,
        const void *w2, const void *s2, float g2,
        const float *x, float *out, float gamma,
        uint32_t k, uint32_t cols, uint32_t k2, uint32_t cols2,
        uint32_t half, uint32_t format, float gate_cap, float up_cap) {
    struct cwick_ik_pair_batch_s *b = (struct cwick_ik_pair_batch_s *)vb;
    if (!b || b->bad || !w13 || !s13 || !w2 || !s2 || !x || !out ||
        !k || !k2 || !cols || !cols2 || !half || cols != 2u * half ||
        (format != 1u && format != 2u) || (k & 63u) || (k2 & 63u) ||
        b->n >= CWICK_IK_PAIR_MAX) return 0;
    size_t r13 = (size_t)cols * k, r2 = (size_t)cols2 * k2;
    size_t w13bytes = format == 1u ? r13 / 2u : r13;
    size_t s13bytes = format == 1u ? r13 / 16u : r13 / 32u;
    size_t w2bytes = format == 1u ? r2 / 2u : r2;
    size_t s2bytes = format == 1u ? r2 / 16u : r2 / 32u;
    id<MTLBuffer> bw13 = nil, bs13 = nil, bw2 = nil, bs2 = nil;
    size_t w13off = 0, s13off = 0, w2off = 0, s2off = 0;
    if ((!arena_view(w13, w13bytes, &bw13, &w13off) && !view_of(w13, w13bytes, &bw13, &w13off)) ||
        (!arena_view(s13, s13bytes, &bs13, &s13off) && !view_of(s13, s13bytes, &bs13, &s13off)) ||
        (!arena_view(w2, w2bytes, &bw2, &w2off) && !view_of(w2, w2bytes, &bw2, &w2off)) ||
        (!arena_view(s2, s2bytes, &bs2, &s2off) && !view_of(s2, s2bytes, &bs2, &s2off))) {
        b->bad = 1; return 0;
    }
    size_t xoff, guoff, actoff, ooff;
    if (!cwick_ik_pair_reserve(&b->bx, &b->bx_cap, &b->bx_used,
                               (size_t)k * sizeof(float), &xoff) ||
        !cwick_ik_pair_reserve(&b->bgu, &b->bgu_cap, &b->bgu_used,
                               (size_t)cols * sizeof(float), &guoff) ||
        !cwick_ik_pair_reserve(&b->bact, &b->bact_cap, &b->bact_used,
                               (size_t)k2 * sizeof(float), &actoff) ||
        !cwick_ik_pair_reserve(&b->bo, &b->bo_cap, &b->bo_used,
                               (size_t)cols2 * sizeof(float), &ooff)) {
        b->bad = 1; return 0;
    }
    memcpy((uint8_t *)b->bx.contents + xoff, x, (size_t)k * sizeof(float));
    b->it[b->n] = (typeof(b->it[b->n])){
        .w13b = bw13, .s13b = bs13, .w2b = bw2, .s2b = bs2,
        .w13off = w13off, .s13off = s13off, .w2off = w2off, .s2off = s2off,
        .xoff = xoff, .guoff = guoff, .actoff = actoff, .ooff = ooff,
        .obytes = (size_t)cols2 * sizeof(float), .dst = out,
        .k = k, .cols = cols, .k2 = k2, .cols2 = cols2,
        .half = half, .format = format, .g13 = g13, .g2 = g2,
        .gamma = gamma, .gate_cap = gate_cap, .up_cap = up_cap};
    b->n++;
    return 1;
}

int cwick_metal_ik_pair_batch_end_bridge(void *vb) {
    struct cwick_ik_pair_batch_s *b = (struct cwick_ik_pair_batch_s *)vb;
    if (!b || b->bad || b->n == 0) return 0;
    if (!b->args || b->args_cap < (NSUInteger)b->n * 2u) {
        NSUInteger cap = b->args_cap ? b->args_cap : 32;
        while (cap < (NSUInteger)b->n * 2u) cap *= 2;
        b->args = [g_dev newBufferWithLength:(size_t)cap * CWICK_ARGS_STRIDE
                                      options:MTLResourceStorageModeShared];
        if (!b->args) { b->bad = 1; return 0; }
        b->args_cap = cap;
    }
    if (!b->gammas || b->gammas_cap < (NSUInteger)b->n) {
        NSUInteger cap = b->gammas_cap ? b->gammas_cap : 32;
        while (cap < (NSUInteger)b->n) cap *= 2;
        b->gammas = [g_dev newBufferWithLength:cap * sizeof(float)
                                         options:MTLResourceStorageModeShared];
        if (!b->gammas) { b->bad = 1; return 0; }
        b->gammas_cap = cap;
    }
    b->cb = [g_queue commandBuffer];
    if (!b->cb) { b->bad = 1; return 0; }
    for (int i = 0; i < b->n; i++) {
        cwick_metal_ik_packed_args *a13 = (cwick_metal_ik_packed_args *)((uint8_t *)b->args.contents + (size_t)(2 * i) * CWICK_ARGS_STRIDE);
        cwick_metal_ik_packed_args *a2 = (cwick_metal_ik_packed_args *)((uint8_t *)b->args.contents + (size_t)(2 * i + 1) * CWICK_ARGS_STRIDE);
        *a13 = (cwick_metal_ik_packed_args){b->it[i].k, b->it[i].cols, b->it[i].half, b->it[i].format, b->it[i].g13};
        *a2 = (cwick_metal_ik_packed_args){b->it[i].k2, b->it[i].cols2, 0, b->it[i].format, b->it[i].g2};
        ((float *)b->gammas.contents)[i] = b->it[i].gamma;
    }
    id<MTLComputeCommandEncoder> e = cwick_concurrent_encoder(b->cb);
    if (!e) { b->bad = 1; return 0; }
    for (int i = 0; i < b->n; i++) {
        [e setComputePipelineState:(b->it[i].format == 1u ? g_pso_ik_nvfp4 : g_pso_ik_mxfp8)];
        [e setBuffer:b->args offset:(NSUInteger)(2 * i) * CWICK_ARGS_STRIDE atIndex:0];
        [e setBuffer:b->it[i].w13b offset:b->it[i].w13off atIndex:1];
        [e setBuffer:b->it[i].s13b offset:b->it[i].s13off atIndex:2];
        [e setBuffer:b->bx offset:b->it[i].xoff atIndex:3];
        [e setBuffer:b->bgu offset:b->it[i].guoff atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(b->it[i].cols, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [e endEncoding];
    cwick_ik_situ_args sa = {b->it[0].k2, b->it[0].gate_cap, b->it[0].up_cap};
    e = [b->cb computeCommandEncoder];
    [e setComputePipelineState:g_pso_ik_situ];
    [e setBuffer:b->bgu offset:0 atIndex:0];
    [e setBuffer:b->gammas offset:0 atIndex:1];
    [e setBuffer:b->bact offset:0 atIndex:2];
    [e setBytes:&sa length:sizeof(sa) atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(((NSUInteger)b->n * b->it[0].k2 + 127u) / 128u, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
    e = cwick_concurrent_encoder(b->cb);
    if (!e) { b->bad = 1; return 0; }
    for (int i = 0; i < b->n; i++) {
        [e setComputePipelineState:(b->it[i].format == 1u ? g_pso_ik_nvfp4 : g_pso_ik_mxfp8)];
        [e setBuffer:b->args offset:(NSUInteger)(2 * i + 1) * CWICK_ARGS_STRIDE atIndex:0];
        [e setBuffer:b->it[i].w2b offset:b->it[i].w2off atIndex:1];
        [e setBuffer:b->it[i].s2b offset:b->it[i].s2off atIndex:2];
        [e setBuffer:b->bact offset:b->it[i].actoff atIndex:3];
        [e setBuffer:b->bo offset:b->it[i].ooff atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(b->it[i].cols2, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    [e endEncoding];
    [b->cb commit];
    [b->cb waitUntilCompleted];
    int ok = b->cb.status == MTLCommandBufferStatusCompleted && !b->cb.error;
    if (ok)
        for (int i = 0; i < b->n; i++)
            memcpy(b->it[i].dst, (uint8_t *)b->bo.contents + b->it[i].ooff, b->it[i].obytes);
    b->n = 0;
    return ok;
}

/* ------------------------------------------------------------------ */
/* DeepSeek block-scaled GEMV batches                                  */
/* ------------------------------------------------------------------ */
/* The DeepSeek backend has always done its arithmetic on the CPU pool: */
/* it was ported second, its weights are quantized differently from the  */
/* GLM checkpoint, and the CPU was fast enough to reach ~2.5 tok/s. The  */
/* consequence is that the GPU sits completely idle for its whole decode */
/* step, while the same memory system that feeds the CPU pool can serve  */
/* the GPU at roughly three times the rate.                              */
/*                                                                       */
/* These two batches hand part of every large GEMV to the GPU while the  */
/* CPU pool computes the rest, by splitting the output rows. Rows are    */
/* independent and each row's arithmetic is fixed by the CPU kernel, so  */
/* a split cannot change the answer -- only which engine produced which  */
/* row. That is what makes this safe to apply to every projection in the */
/* model at once.                                                        */
/*                                                                       */
/* The one thing the GPU cannot read is a weight that is not in a         */
/* Metal-visible allocation. The routed experts, the pinned dense tensors */
/* and the bf16 widening all come from cwick_shmem_alloc, so under        */
/* --backend metal they are already arena-backed and cost nothing to bind. */
/* Anything else (a test fixture on the stack, the mmap'd shard fallback) */
/* is refused and the caller keeps those rows on the CPU.                 */
#define CWICK_DS_BATCH_MAX   32
#define CWICK_DS_BATCH_SLOTS 2

typedef struct {
    uint32_t k, nb, n, row0, nsg, nbmax;
} cwick_ds_args;

struct cwick_ds_batch_s {
    id<MTLCommandBuffer>         cb;
    id<MTLComputeCommandEncoder> enc;
    id<MTLBuffer>                args;
    NSUInteger                   args_cap, args_n;
    id<MTLBuffer>                stg;      /* activation + output staging */
    size_t                       stg_cap, stg_used;
    int                          n, bad, kind, committed;
    double                       t_submit;
    struct {
        void  *dst;        /* caller's out + row0 */
        size_t ooff;       /* where this item's rows landed in stg */
        size_t obytes;
        size_t woff, swoff, aoff, asoff, rows;
        uint32_t nsg;
        size_t tgm;
        /* The views outlive the batch -- the arenas hold them for the life of
         * the process -- so an unretained reference is safe here. */
        __unsafe_unretained id<MTLBuffer> bw, bsw;
    } it[CWICK_DS_BATCH_MAX];
};

static struct cwick_ds_batch_s *g_ds_batch[CWICK_DS_BATCH_SLOTS];

void *cwick_metal_ds_batch_begin(int slot, int kind) {
    if (!g_queue || (kind == 0 ? !g_pso_ds_fp4 : !g_pso_ds_bf16)) return NULL;
    if (slot < 0) slot = 0;
    if (slot >= CWICK_DS_BATCH_SLOTS) slot = CWICK_DS_BATCH_SLOTS - 1;
    if (!g_ds_batch[slot]) {
        g_ds_batch[slot] = calloc(1, sizeof(struct cwick_ds_batch_s));
        if (!g_ds_batch[slot]) return NULL;
    }
    struct cwick_ds_batch_s *b = g_ds_batch[slot];
    b->cb = nil;
    b->enc = nil;
    b->args_n = 0;
    b->stg_used = 0;
    b->n = 0;
    b->bad = 0;
    b->kind = kind;
    b->committed = 0;
    return b;
}

static int ds_stg_reserve(struct cwick_ds_batch_s *b, size_t need, size_t *off) {
    *off = (b->stg_used + 63u) & ~(size_t)63u;
    size_t want = *off + need;
    if (!b->stg || b->stg_cap < want) {
        size_t cap = b->stg_cap ? b->stg_cap : (1u << 20);
        while (cap < want) cap *= 2;
        id<MTLBuffer> nb = [g_dev newBufferWithLength:cap
                                              options:MTLResourceStorageModeShared];
        if (!nb) return 0;
        b->stg = nb;
        b->stg_cap = cap;
    }
    b->stg_used = want;
    return 1;
}

int cwick_metal_ds_batch_gemv(void *vh, const void *w, const void *ws,
                              int64_t n, int64_t k, int64_t row0, int64_t row1,
                              const float *af, const float *asf, float *out) {
    struct cwick_ds_batch_s *b = (struct cwick_ds_batch_s *)vh;
    if (!b || b->bad || b->committed) return 0;
    if (!w || !ws || !af || !asf || !out) return 0;
    if (b->n >= CWICK_DS_BATCH_MAX) return 0;
    if (row0 < 0 || row1 > n || row0 >= row1) return 0;
    int nb = (int)(k / 32);
    if (nb <= 0 || k % 32) return 0;

    size_t wbytes = (b->kind == 0)
        ? (size_t)n * (size_t)(k / 2)
        : (size_t)n * (size_t)k * sizeof(uint16_t);
    size_t sbytes = (b->kind == 0)
        ? (size_t)n * (size_t)nb
        : (size_t)((n + 31) / 32) * (size_t)nb;

    id<MTLBuffer> bw = nil, bsw = nil;
    size_t woff = 0, swoff = 0;
    if (!arena_view(w, wbytes, &bw, &woff) && !view_of(w, wbytes, &bw, &woff)) {
        mdiag(b->kind == 0 ? "ds fp4 weights not GPU-visible"
                           : "ds bf16 weights not GPU-visible", w, wbytes);
        return 0;
    }
    if (!arena_view(ws, sbytes, &bsw, &swoff) && !view_of(ws, sbytes, &bsw, &swoff)) {
        mdiag("ds weight scales not GPU-visible", ws, sbytes);
        return 0;
    }

    size_t rows = (size_t)(row1 - row0);
    size_t aoff = 0, soff = 0, ooff = 0;
    if (!ds_stg_reserve(b, (size_t)k * sizeof(float), &aoff)) { b->bad = 1; return 0; }
    if (!ds_stg_reserve(b, (size_t)nb * sizeof(float), &soff)) { b->bad = 1; return 0; }
    if (!ds_stg_reserve(b, rows * sizeof(float), &ooff)) { b->bad = 1; return 0; }
    memcpy((uint8_t *)b->stg.contents + aoff, af, (size_t)k * sizeof(float));
    memcpy((uint8_t *)b->stg.contents + soff, asf, (size_t)nb * sizeof(float));

    int i = b->n++;
    b->it[i].dst = out + row0;
    b->it[i].ooff = ooff;
    b->it[i].obytes = rows * sizeof(float);
    /* One simdgroup per row, `nsg` of them per threadgroup, and one float of
     * threadgroup memory per block per row for the ordered fold. */
    uint32_t nsg = 8;
    uint32_t nbmax = (uint32_t)(((nb + 31) / 32) * 32);
    if ((size_t)nsg * nbmax * sizeof(float) > 16384) { b->bad = 1; return 0; }
    /* Per-item args live in a buffer rather than in setBytes: a concurrent
     * encoder replays dispatches in any order, and setBytes is only guaranteed
     * to be captured per dispatch on the serial path. */
    if (b->args_n + 1 > b->args_cap || !b->args) {
        NSUInteger cap = b->args_cap ? b->args_cap * 2 : 16;
        id<MTLBuffer> na = [g_dev newBufferWithLength:(size_t)cap * CWICK_ARGS_STRIDE
                                              options:MTLResourceStorageModeShared];
        if (!na) { b->bad = 1; return 0; }
        b->args = na;
        b->args_cap = cap;
        b->args_n = 0;
    }
    cwick_ds_args *ap = (cwick_ds_args *)((uint8_t *)b->args.contents +
                                          (size_t)b->args_n * CWICK_ARGS_STRIDE);
    ap->k = (uint32_t)k;
    ap->nb = (uint32_t)nb;
    ap->n = (uint32_t)row1;      /* stop row: threads past row1 must not write */
    ap->row0 = (uint32_t)row0;
    ap->nsg = nsg;
    ap->nbmax = nbmax;
    b->args_n++;
    b->it[i].nsg = nsg;
    b->it[i].tgm = (size_t)nsg * nbmax * sizeof(float);

    /* Keep the binding for the encode pass, which happens in commit(). */
    b->it[i].woff = woff;
    b->it[i].swoff = swoff;
    b->it[i].aoff = aoff;
    b->it[i].asoff = soff;
    b->it[i].bw = bw;
    b->it[i].bsw = bsw;
    b->it[i].rows = rows;
    return 1;
}

int cwick_metal_ds_batch_commit(void *vh) {
    struct cwick_ds_batch_s *b = (struct cwick_ds_batch_s *)vh;
    if (!b) return 0;
    if (b->bad) return 0;
    if (b->n == 0) { b->committed = 1; return 1; }
    b->cb = [g_queue commandBuffer];
    if (!b->cb) { b->bad = 1; return 0; }
    b->enc = cwick_concurrent_encoder(b->cb);
    if (!b->enc) { b->bad = 1; return 0; }
    [b->enc setComputePipelineState:(b->kind == 0 ? g_pso_ds_fp4 : g_pso_ds_bf16)];
    for (int i = 0; i < b->n; i++) {
        [b->enc setBuffer:b->args offset:(NSUInteger)i * CWICK_ARGS_STRIDE atIndex:0];
        [b->enc setBuffer:b->it[i].bw offset:b->it[i].woff atIndex:1];
        [b->enc setBuffer:b->it[i].bsw offset:b->it[i].swoff atIndex:2];
        [b->enc setBuffer:b->stg offset:b->it[i].aoff atIndex:3];
        [b->enc setBuffer:b->stg offset:b->it[i].asoff atIndex:4];
        [b->enc setBuffer:b->stg offset:b->it[i].ooff atIndex:5];
        [b->enc setThreadgroupMemoryLength:b->it[i].tgm atIndex:0];
        NSUInteger rows = b->it[i].rows;
        NSUInteger nsg = b->it[i].nsg;
        [b->enc dispatchThreadgroups:MTLSizeMake((rows + nsg - 1) / nsg, 1, 1)
               threadsPerThreadgroup:MTLSizeMake(nsg * 32, 1, 1)];
    }
    [b->enc endEncoding];
    b->enc = nil;
    b->t_submit = cwick_metal_now_s();
    [b->cb commit];
    b->committed = 1;
    return 1;
}

int cwick_metal_ds_batch_wait(void *vh) {
    struct cwick_ds_batch_s *b = (struct cwick_ds_batch_s *)vh;
    if (!b) return 0;
    int ok = 0;
    if (!b->bad && b->committed && b->n > 0 && b->cb) {
        [b->cb waitUntilCompleted];
        ok = (b->cb.status == MTLCommandBufferStatusCompleted && !b->cb.error);
        if (ok)
            for (int i = 0; i < b->n; i++)
                memcpy(b->it[i].dst, (uint8_t *)b->stg.contents + b->it[i].ooff,
                       b->it[i].obytes);
        if (getenv("CWICK_METAL_DS_TIME"))
            fprintf(stderr, "dsgpu n=%d gpu=%.1fms wall=%.1fms\n", b->n,
                    (cwick_cb_end(b->cb) - cwick_cb_start(b->cb)) * 1e3,
                    (cwick_metal_now_s() - b->t_submit) * 1e3);
    }
    b->n = 0;
    b->args_n = 0;
    b->committed = 0;
    b->stg_used = 0;
    b->cb = nil;
    return ok;
}

int cwick_metal_ds_ready(void) {
    return (g_queue && g_pso_ds_fp4 && g_pso_ds_bf16) ? 1 : 0;
}

/* Drop every arena and every no-copy weight view, releasing the MTLBuffers
 * they hold.
 *
 * Both live in malloc'd arrays of structs with an `id<MTLBuffer>` field, so
 * ARC retains them on assignment but cannot release them when the array is
 * freed -- `free(g_arenas)` left the buffers alive, wired, for the rest of the
 * process. After a warmed-up model that is tens of GiB: measured on the
 * DeepSeek -> GLM switch, the new model reported a 67.19 GiB warm-up footprint
 * against 14.49 GiB for the same model started fresh, and the miss then
 * cascaded into the ceiling check eviscerating the expert cache and growing
 * 7.9 GiB per decode step until the process was killed.
 *
 * The views matter for the same reason and one more: they are no-copy buffers
 * over the *mapped weights*, so holding them keeps the outgoing model's
 * mapping alive even after the spine is closed. Releasing them is what makes
 * the unmap actually give the pages back. */
static void arena_release_all(void) {
    for (int i = 0; i < g_arena_n; i++) {
        cwick_fb *f = g_arenas[i].freelist;
        while (f) { cwick_fb *d = f; f = f->next; free(d); }
        for (unsigned b = 0; b < CWICK_HOT_BINS; b++) {
            cwick_fb *h = g_arenas[i].hot[b];
            while (h) { cwick_fb *d = h; h = h->next; free(d); }
            g_arenas[i].hot[b] = NULL;
            g_arenas[i].hot_len[b] = 0;
        }
        g_arenas[i].freelist = NULL;
        g_arenas[i].base = NULL;
        g_arenas[i].bump = 0;
        g_arenas[i].buf = nil;      /* ARC releases the wired MTLBuffer */
    }
    free(g_arenas);
    g_arenas = NULL;
    g_arena_n = g_arena_cap = 0;
    g_hint = -1;
    g_arena_bytes = 0;
    g_wired_bytes = 0;
    g_wire_failed = 0;
}

static void views_release_all(void) {
    for (int i = 0; i < g_view_n; i++) g_views[i].buf = nil;
    free(g_views);
    g_views = NULL;
    g_view_n = g_view_cap = 0;
    g_view_hint = -1;
}

/* Release only the no-copy views, leaving the arenas alive.
 *
 * The views wrap the model's *mapped* weights, so they have to go before the
 * mapping does: `unmap_weights` in the loader unmaps the shards, and a no-copy
 * MTLBuffer left pointing into that range is a view of address space that no
 * longer exists. Called from cwick_engine_free before cwick_spine_close. */
void cwick_metal_views_release(void) {
    pthread_mutex_lock(&g_arena_mtx);
    views_release_all();
    pthread_mutex_unlock(&g_arena_mtx);
}

/* Release one model's GPU-visible memory without tearing the device down.
 *
 * The device, queue and pipeline states are model-independent and cost a
 * shader compile to rebuild, so a model *switch* needs only this: it gives
 * back the outgoing model's expert arenas and the no-copy views over its
 * weights, and leaves the next model on the GPU. cwick_metal_cleanup is the
 * shutdown case and additionally drops everything the device owns. */
void cwick_metal_arena_release(void) {
    pthread_mutex_lock(&g_arena_mtx);
    arena_release_all();
    views_release_all();
    pthread_mutex_unlock(&g_arena_mtx);
}

void cwick_metal_bridge_cleanup(void) {
    pthread_mutex_lock(&g_arena_mtx);
    arena_release_all();
    views_release_all();
    pthread_mutex_unlock(&g_arena_mtx);
    g_scratch_w = g_scratch_s = g_bx = g_bo = nil;
    g_scratch_w_cap = g_scratch_s_cap = g_bx_cap = g_bo_cap = 0;
    g_f32_x = g_f32_o = nil;
    g_f32_x_cap = g_f32_o_cap = 0;
    g_pso = nil;
    g_pso_bf16 = nil;
    g_pso_ik_nvfp4 = nil;
    g_pso_ik_mxfp8 = nil;
    g_pso_ik_situ = nil;
    g_pso_f32_gemm = nil;
    g_pso_bf16_mma = nil;
    g_pso_bf16_mma_h64 = nil;
    g_pso_bf16_mma_h128 = nil;
    g_pso_mg_bfround = nil;
    g_pso_mg_silumul = nil;
    g_pso_ds_fp4 = nil;
    g_pso_ds_bf16 = nil;
    for (int i = 0; i < CWICK_IK_BATCH_SLOTS; i++) {
        if (g_ik_batch[i]) {
            g_ik_batch[i]->cb = nil; g_ik_batch[i]->enc = nil;
            g_ik_batch[i]->args = nil; g_ik_batch[i]->bx = nil; g_ik_batch[i]->bo = nil;
        }
        free(g_ik_batch[i]);
        g_ik_batch[i] = NULL;
    }
    for (int i = 0; i < CWICK_IK_PAIR_SLOTS; i++) {
        if (g_ik_pair[i]) {
            g_ik_pair[i]->cb = nil; g_ik_pair[i]->args = nil;
            g_ik_pair[i]->bx = g_ik_pair[i]->bgu = nil;
            g_ik_pair[i]->bact = g_ik_pair[i]->bo = nil;
            g_ik_pair[i]->gammas = nil;
        }
        free(g_ik_pair[i]);
        g_ik_pair[i] = NULL;
    }
    for (int i = 0; i < CWICK_DS_BATCH_SLOTS; i++) {
        if (g_ds_batch[i]) { g_ds_batch[i]->stg = nil; g_ds_batch[i]->args = nil; }
        free(g_ds_batch[i]);
        g_ds_batch[i] = NULL;
    }
    g_queue = nil;
    g_dev = nil;
}

int cwick_metal_init(void) {
    const char *nw = getenv("CWICK_METAL_NOWIRE");
    g_nowire = (nw && (strcmp(nw, "1") == 0 || strcasecmp(nw, "yes") == 0 ||
                       strcasecmp(nw, "on") == 0)) ? 1 : 0;
    int ok = cwick_metal_compile();
    if (ok && cwick_metal_batch_timing())
        fprintf(stderr, "metal: GPU-visible arena wiring %s\n",
                g_nowire ? "OFF (CWICK_METAL_NOWIRE)" : "ON");
    return ok;
}

/* Bytes of GPU-visible memory currently held wired (incompressible, never
 * swapped). Reported at startup so "the memory budget said 47.9 GiB and the
 * process only shows 17 GiB of RSS" has an explanation. */
size_t cwick_metal_wired_bytes(void) { return g_wired_bytes; }
