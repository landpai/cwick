/* h3_gpu.m — Metal device, pipelines and the one kernel the image
 * transformer needs.
 *
 * The kernel is a 64x64 output tile per threadgroup: four simdgroups in a 2x2
 * arrangement, each owning a 32x32 block built from 8x8 matrix fragments. The
 * weight tile is staged into threadgroup memory in the checkpoint's own [n][k]
 * order and loaded with the transpose flag, so nothing on the host has to
 * rearrange 61 GiB of weights.
 *
 * Activation and weight blocks are adopted as no-copy buffers over the pages
 * they already occupy. A no-copy buffer only works if the pages are mapped into
 * the GPU's page table, which happens when something touches them: the resolve
 * below reads one byte per page first, otherwise the kernel faults rather than
 * reporting an error.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdlib.h>
#include <math.h>
#include <string.h>

#include "h3_gpu.h"

int h3m_attention(const float *q, const float *k, const float *v, float *o,
                  int seq, int ld, int heads);

const char *h3m_shader_source(void);

#define H3_GPU_TG 128

/* Same kernel as the standalone probe, with the strides carried in the
 * argument block so a per-head slice of a packed activation can be read
 * without copying it out first. */
static const char *H3_MSL =     "\n"
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "#define TG_M 64\n"
    "#define TG_N 64\n"
    "#define TG_K 16\n"
    "#define AM 64\n"
    "#define AK 16\n"
    "\n"
    "struct gargs { int rows, k, cols, lda, ldc; long woff; };\n"
    "\n"
    "kernel void gemm_bf16(device const float *A [[buffer(0)]],\n"
    "                      device const bfloat *Wr [[buffer(1)]],\n"
    "                      device float *C [[buffer(2)]],\n"
    "                      constant gargs &a [[buffer(3)]],\n"
    "                      uint2 tg [[threadgroup_position_in_grid]],\n"
    "                      uint2 lid [[thread_position_in_threadgroup]],\n"
    "                      uint sgi [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup float tC[TG_M][TG_N];\n"
    "    threadgroup bfloat tA[TG_M][TG_K];\n"
    "    threadgroup bfloat tB[TG_N][TG_K];\n"
    "\n"
    "    /* A projection points into a shard this kernel already holds as one\n"
    "     * buffer, so the tensor's byte offset arrives as an argument rather than\n"
    "     * as a buffer offset: safetensors offsets are only 8-byte aligned and a\n"
    "     * buffer offset has to stay on a page boundary. */\n"
    "    device const bfloat *W = (device const bfloat *)((device const char *)Wr + a.woff);\n"
    "\n"
    "    int m0 = (int)tg.y * TG_M, n0 = (int)tg.x * TG_N;\n"
    "    int mg = (int)(sgi >> 1) * 32, ng = (int)(sgi & 1) * 32;\n"
    "    int lin = (int)lid.x;\n"
    "\n"
    "    simdgroup_float8x8 acc[4][4];\n"
    "    for (int i = 0; i < 4; i++)\n"
    "        for (int j = 0; j < 4; j++)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (int k0 = 0; k0 < a.k; k0 += TG_K) {\n"
    "        for (int pass = 0; pass < 8; pass++) {\n"
    "            int idx = pass * 128 + lin;\n"
    "            int r = idx / TG_K, c = idx % TG_K;\n"
    "            int gm = m0 + r, gn = n0 + r, gk = k0 + c;\n"
    "            tA[r][c] = (gm < a.rows) ? bfloat(A[(long)gm * a.lda + gk]) : bfloat(0.0f);\n"
    "            tB[r][c] = (gn < a.cols) ? W[(long)gn * a.k + gk] : bfloat(0.0f);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kf = 0; kf < TG_K / 8; kf++) {\n"
    "            simdgroup_bfloat8x8 af[4], bf[4];\n"
    "            for (int mi = 0; mi < 4; mi++)\n"
    "                simdgroup_load(af[mi], &tA[mg + mi * 8][kf * 8], TG_K);\n"
    "            for (int ni = 0; ni < 4; ni++)\n"
    "                simdgroup_load(bf[ni], &tB[ng + ni * 8][kf * 8], TG_K,\n"
    "                               ulong2(0, 0), true);\n"
    "            for (int mi = 0; mi < 4; mi++)\n"
    "                for (int ni = 0; ni < 4; ni++)\n"
    "                    simdgroup_multiply_accumulate(acc[mi][ni], af[mi], bf[ni],\n"
    "                                                  acc[mi][ni]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (int mi = 0; mi < 4; mi++)\n"
    "        for (int ni = 0; ni < 4; ni++)\n"
    "            simdgroup_store(acc[mi][ni], &tC[mg + mi * 8][ng + ni * 8], TG_N);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (int pass = 0; pass < 32; pass++) {\n"
    "        int idx = pass * 128 + lin;\n"
    "        int r = idx / TG_N, c = idx % TG_N;\n"
    "        int gm = m0 + r, gn = n0 + c;\n"
    "        if (gm < a.rows && gn < a.cols) C[(long)gm * a.ldc + gn] = tC[r][c];\n"
    "    }\n"
    "}\n"
    "\n"
    "/* Attention over the packed sequence, one threadgroup per (row block, head).\n"
    " *\n"
    " * The CPU version tiles the score matrix and calls cblas twice per tile, which\n"
    " * is fine at a few hundred rows and hopeless at sixteen thousand: the cost is\n"
    " * quadratic in the sequence, and it is the larger half of an edit step. This is\n"
    " * the streaming form instead — the key range is walked in 16-key blocks, no\n"
    " * score matrix is ever materialised beyond one block, and 64 query rows share\n"
    " * each pass over the keys.\n"
    " *\n"
    " * The score block goes through threadgroup memory rather than staying in\n"
    " * fragments because the softmax needs a row-wise reduction: one thread owns one\n"
    " * row of 16 scores, which is cheaper than reducing across fragment lanes and\n"
    " * does not depend on how the compiler lays a fragment out.\n"
    " *\n"
    " * The key range is walked twice. The first pass takes the row maximum, the\n"
    " * second exponentiates against it and accumulates. A single streaming pass\n"
    " * would need the running maximum, and applying its correction means rescaling\n"
    " * the output accumulator — which is exactly what a set of matrix fragments\n"
    " * cannot do element-wise.\n"
    " */\n"
    "struct aargs { int seq, ld, hoff; float scale; };\n"
    "\n"
    "kernel void attn_fa(device const float *Q [[buffer(0)]],\n"
    "                    device const float *Kb [[buffer(1)]],\n"
    "                    device const float *Vb [[buffer(2)]],\n"
    "                    device float *Ob [[buffer(3)]],\n"
    "                    constant aargs &a [[buffer(4)]],\n"
    "                    uint2 tg [[threadgroup_position_in_grid]],\n"
    "                    uint2 lid [[thread_position_in_threadgroup]],\n"
    "                    uint sgi [[simdgroup_index_in_threadgroup]],\n"
    "                    uint slane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup bfloat tQ[AM][128];\n"
    "    threadgroup bfloat tK[AK][128];\n"
    "    threadgroup bfloat tV[AK][128];\n"
    "    /* The score block is dead by the time a straddling block is stored, so the\n"
    "     * same 4 KiB carries the staged 8x128 output block. */\n"
    "    threadgroup union { float s[AM][AK]; float o[8][128]; } u;\n"
    "    threadgroup bfloat tP[AM][AK];\n"
    "    threadgroup float tSum[AM];\n"
    "    threadgroup float tMax[AM];\n"
    "\n"
    "    const int lin = (int)lid.x;\n"
    "    const int m0 = (int)tg.x * AM;\n"
    "    const int hoff = (int)tg.y * a.hoff;\n"
    "\n"
    "    if (lin < AM) { tSum[lin] = 0.0f; tMax[lin] = -INFINITY; }\n"
    "    {\n"
    "        int r = lin >> 2, seg = (lin & 3) * 32;      /* 64 rows x 4 spans of 32 */\n"
    "        int gm = m0 + r;\n"
    "        for (int i = 0; i < 32; i += 4) {\n"
    "            float4 f = float4(0.0f);\n"
    "            if (gm < a.seq)\n"
    "                f = *(const device float4 *)(Q + (long)gm * a.ld + hoff + seg + i);\n"
    "            tQ[r][seg + i + 0] = bfloat(f.x);\n"
    "            tQ[r][seg + i + 1] = bfloat(f.y);\n"
    "            tQ[r][seg + i + 2] = bfloat(f.z);\n"
    "            tQ[r][seg + i + 3] = bfloat(f.w);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    /* First pass: the row maximum over the whole key range.\n"
    "     *\n"
    "     * The exponent is taken as exp(score - row_max). Skipping the subtraction\n"
    "     * is only safe if scores are small, and in this checkpoint they are not:\n"
    "     * the residual stream reaches four digits by the end of the first block, so\n"
    "     * a score of a few times 10^4 overflows fp32 and every later stage turns\n"
    "     * into NaN. A row's maximum cannot be known before its last key, and the\n"
    "     * output accumulator is a set of matrix fragments that cannot be rescaled\n"
    "     * element-wise, so the maximum is collected here first. Only the score\n"
    "     * product runs in this pass — no values, no exponentiation. */\n"
    "    for (int j0 = 0; j0 < a.seq; j0 += AK) {\n"
    "        int r = lin >> 4, seg = (lin & 15) * 8;\n"
    "        int gn = j0 + r;\n"
    "        for (int i = 0; i < 8; i += 4) {\n"
    "            float4 f = float4(0.0f);\n"
    "            if (gn < a.seq)\n"
    "                f = *(const device float4 *)(Kb + (long)gn * a.ld + hoff + seg + i);\n"
    "            tK[r][seg + i + 0] = bfloat(f.x);\n"
    "            tK[r][seg + i + 1] = bfloat(f.y);\n"
    "            tK[r][seg + i + 2] = bfloat(f.z);\n"
    "            tK[r][seg + i + 3] = bfloat(f.w);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_float8x8 S[AK / 8];\n"
    "        for (int i = 0; i < AK / 8; i++)\n"
    "            S[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        for (int kf = 0; kf < 16; kf++) {\n"
    "            simdgroup_bfloat8x8 qf;\n"
    "            simdgroup_load(qf, &tQ[sgi * 8][kf * 8], 128);\n"
    "            for (int ni = 0; ni < AK / 8; ni++) {\n"
    "                simdgroup_bfloat8x8 kf8;\n"
    "                simdgroup_load(kf8, &tK[ni * 8][kf * 8], 128, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(S[ni], qf, kf8, S[ni]);\n"
    "            }\n"
    "        }\n"
    "        for (int ni = 0; ni < AK / 8; ni++)\n"
    "            simdgroup_store(S[ni], &u.s[sgi * 8][ni * 8], AK);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (lin < AM) {\n"
    "            float bm = tMax[lin];\n"
    "            for (int c = 0; c < AK; c++)\n"
    "                if (j0 + c < a.seq) {\n"
    "                    float v = u.s[lin][c] * a.scale;\n"
    "                    if (v > bm) bm = v;\n"
    "                }\n"
    "            tMax[lin] = bm;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    simdgroup_float8x8 O[16];\n"
    "    for (int i = 0; i < 16; i++)\n"
    "        O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (int j0 = 0; j0 < a.seq; j0 += AK) {\n"
    "        int r = lin >> 4, seg = (lin & 15) * 8;      /* AK rows x 16 spans of 8 */\n"
    "        int gn = j0 + r;\n"
    "        for (int i = 0; i < 8; i += 4) {\n"
    "            float4 f = float4(0.0f), g = float4(0.0f);\n"
    "            if (gn < a.seq) {\n"
    "                f = *(const device float4 *)(Kb + (long)gn * a.ld + hoff + seg + i);\n"
    "                g = *(const device float4 *)(Vb + (long)gn * a.ld + hoff + seg + i);\n"
    "            }\n"
    "            tK[r][seg + i + 0] = bfloat(f.x);\n"
    "            tK[r][seg + i + 1] = bfloat(f.y);\n"
    "            tK[r][seg + i + 2] = bfloat(f.z);\n"
    "            tK[r][seg + i + 3] = bfloat(f.w);\n"
    "            tV[r][seg + i + 0] = bfloat(g.x);\n"
    "            tV[r][seg + i + 1] = bfloat(g.y);\n"
    "            tV[r][seg + i + 2] = bfloat(g.z);\n"
    "            tV[r][seg + i + 3] = bfloat(g.w);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_float8x8 S[AK / 8];\n"
    "        for (int i = 0; i < AK / 8; i++)\n"
    "            S[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        for (int kf = 0; kf < 16; kf++) {\n"
    "            simdgroup_bfloat8x8 qf;\n"
    "            simdgroup_load(qf, &tQ[sgi * 8][kf * 8], 128);\n"
    "            for (int ni = 0; ni < AK / 8; ni++) {\n"
    "                simdgroup_bfloat8x8 kf8;\n"
    "                simdgroup_load(kf8, &tK[ni * 8][kf * 8], 128, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(S[ni], qf, kf8, S[ni]);\n"
    "            }\n"
    "        }\n"
    "        for (int ni = 0; ni < AK / 8; ni++)\n"
    "            simdgroup_store(S[ni], &u.s[sgi * 8][ni * 8], AK);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        /* One thread per row: exponentiate against the row maximum found in\n"
    "         * the first pass, accumulate the denominator, and hand the block back\n"
    "         * as the bf16 operand of the value product. */\n"
    "        if (lin < AM) {\n"
    "            const float mn = tMax[lin];\n"
    "            float sum = 0.0f;\n"
    "            for (int c = 0; c < AK; c++) {\n"
    "                float p = (j0 + c < a.seq) ? exp(u.s[lin][c] * a.scale - mn) : 0.0f;\n"
    "                sum += p;\n"
    "                tP[lin][c] = bfloat(p);\n"
    "            }\n"
    "            tSum[lin] += sum;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        for (int ni = 0; ni < AK / 8; ni++) {\n"
    "            simdgroup_bfloat8x8 pf;\n"
    "            simdgroup_load(pf, &tP[sgi * 8][ni * 8], AK);\n"
    "            for (int nf = 0; nf < 16; nf++) {\n"
    "                simdgroup_bfloat8x8 vf;\n"
    "                simdgroup_load(vf, &tV[ni * 8][nf * 8], 128);\n"
    "                simdgroup_multiply_accumulate(O[nf], pf, vf, O[nf]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    const int base = m0 + (int)sgi * 8;\n"
    "    const int er = (int)slane >> 2, ec = (int)(slane & 3) * 32;\n"
    "    const int eg = base + er;\n"
    "    const float den = tSum[er + (int)sgi * 8] > 0.0f ? 1.0f / tSum[er + (int)sgi * 8] : 0.0f;\n"
    "    if (base + 8 <= a.seq) {\n"
    "        for (int nf = 0; nf < 16; nf++)\n"
    "            simdgroup_store(O[nf], Ob + (long)base * a.ld + hoff + nf * 8, a.ld);\n"
    "        /* The store writes through lanes chosen by the hardware; the scaling\n"
    "         * below reads different columns of the same rows. */\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (eg < a.seq)\n"
    "            for (int i = 0; i < 32; i++)\n"
    "                Ob[(long)eg * a.ld + hoff + ec + i] *= den;\n"
    "    } else if (base < a.seq) {\n"
    "        /* Rows that run past the end share one staging block, then this\n"
    "         * simdgroup's own lanes carry them out already scaled: every lane\n"
    "         * writes the same columns it scales, so no cross-lane hand-off. */\n"
    "        for (int nf = 0; nf < 16; nf++)\n"
    "            simdgroup_store(O[nf], &u.o[0][nf * 8], 128);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (eg < a.seq)\n"
    "            for (int i = 0; i < 32; i++)\n"
    "                Ob[(long)eg * a.ld + hoff + ec + i] = u.o[er][ec + i] * den;\n"
    "    }\n"
    "}\n";

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_q;
static id<MTLComputePipelineState> g_gemm;
static id<MTLComputePipelineState> g_attn;
static NSMutableArray<id<MTLBuffer>> *g_keep;   /* sparse adoptions: live for the process */
static int g_bad;

/* Shards adopted whole, so a projection inside one costs no view at all.
 * `buf` is nil for a mapping that could not be adopted; those fall back to the
 * per-call path. */
#define H3M_SPANS 32
typedef struct {
    const char *base;
    size_t len;
    id<MTLBuffer> buf;
} h3m_span;
static h3m_span g_span[H3M_SPANS];
static int g_spans;

/* Adopt `len` bytes at `p` as a no-copy buffer and report the page-aligned
 * lead the kernel has to skip. `keep` decides whether the handle survives the
 * call: weight mappings do, activations are released with the command buffer. */
static id<MTLBuffer> h3m_wrap(const void *p, size_t len, NSUInteger *off, int keep) {
    const uintptr_t page = 4096u;
    uintptr_t raw = (uintptr_t)p;
    uintptr_t base = raw & ~(page - 1u);
    size_t lead = (size_t)(raw - base);
    size_t need = ((len + lead + page - 1u) / page) * page;
    volatile const unsigned char *vp = (volatile const unsigned char *)base;
    unsigned char sink = 0;
    for (size_t o = 0; o < need; o += page) sink |= vp[o];
    if (sink == 0xff) { /* keeps the walk alive under -O2 */ }
    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)base
                                              length:need
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
    if (!b) return nil;
    if (keep) [g_keep addObject:b];
    *off = lead;
    return b;
}

/* One view over a whole shard. The page walk still happens, but once per
 * process instead of once per projection: at 66 GB of weights per sampling
 * step the per-call form faults sixteen million pages a step and keeps a
 * handle for each, so step time grew with the number of steps taken. */
int h3m_adopt(const void *base, size_t len) {
    if (!g_dev || g_spans >= H3M_SPANS) return 0;
    if (!base || !len) return 0;
    for (int i = 0; i < g_spans; i++)
        if (g_span[i].base == (const char *)base) return 1;
    NSUInteger off = 0;
    id<MTLBuffer> b = h3m_wrap(base, len, &off, 1);
    if (!b || off != 0) return 0;   /* an mmap starts on a page boundary */
    g_span[g_spans].base = (const char *)base;
    g_span[g_spans].len = len;
    g_span[g_spans].buf = b;
    g_spans++;
    return 1;
}

/* Index of the adopted shard holding [p, p+n), or -1. */
static int h3m_span_idx(const void *p, size_t n) {
    uintptr_t q = (uintptr_t)p;
    for (int i = 0; i < g_spans; i++) {
        uintptr_t lo = (uintptr_t)g_span[i].base;
        if (q >= lo && q + n <= lo + g_span[i].len) return i;
    }
    return -1;
}

int h3m_init(void) {
    if (g_bad) return 0;
    if (g_dev) return 1;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { g_bad = 1; return 0; }
        g_q = [g_dev newCommandQueue];
        g_keep = [NSMutableArray array];
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
#if defined(__MAC_12_0)
        opt.languageVersion = MTLLanguageVersion3_1;
#endif
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:
                                 [NSString stringWithUTF8String:h3m_shader_source()]
                                                 options:opt error:&err];
        if (!lib) {
            fprintf(stderr, "h3 gpu: shader compile failed: %s\n",
                    [[err localizedDescription] UTF8String]);
            g_bad = 1;
            return 0;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"gemm_bf16"];
        id<MTLFunction> fa = [lib newFunctionWithName:@"attn_fa"];
        if (!fn || !fa) { fprintf(stderr, "h3 gpu: kernel missing\n"); g_bad = 1; return 0; }
        g_attn = [g_dev newComputePipelineStateWithFunction:fa error:&err];
        g_gemm = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_gemm) {
            fprintf(stderr, "h3 gpu: pipeline failed: %s\n",
                    [[err localizedDescription] UTF8String]);
            g_bad = 1;
            return 0;
        }
    }
    return 1;
}

const char *h3m_shader_source(void) { return H3_MSL; }

void h3m_shutdown(void) {
    @autoreleasepool {
        g_gemm = nil;
        g_attn = nil;
        g_q = nil;
        for (int i = 0; i < g_spans; i++) { g_span[i].buf = nil; g_span[i].base = NULL; }
        g_spans = 0;
        [g_keep removeAllObjects];
        g_keep = nil;
        g_dev = nil;
    }
}

typedef struct { int rows, k, cols, lda, ldc; int64_t woff; } h3m_args;

int h3m_gemm(const float *a, const void *w, float *c,
             int rows, int k, int cols, int lda, int ldc) {
    if (!g_dev || !g_gemm) return 0;
    @autoreleasepool {
        NSUInteger ao = 0, wo = 0, co = 0;
        size_t wb = (size_t)k * (size_t)cols * sizeof(uint16_t);
        int si = h3m_span_idx(w, wb);
        long woff = 0;
        id<MTLBuffer> bw;
        if (si >= 0) {
            bw = g_span[si].buf;
            woff = (long)((uintptr_t)w - (uintptr_t)g_span[si].base);
        } else {
            bw = h3m_wrap(w, wb, &wo, 0);
        }
        if (!bw) return 0;
        id<MTLBuffer> ba = h3m_wrap(a, (size_t)lda * (size_t)rows * sizeof(float), &ao, 0);
        id<MTLBuffer> bc = h3m_wrap(c, (size_t)ldc * (size_t)rows * sizeof(float), &co, 0);
        if (!ba || !bc) return 0;

        h3m_args ar = {rows, k, cols, lda, ldc, woff};
        MTLSize grid = MTLSizeMake((NSUInteger)((cols + 63) / 64),
                                   (NSUInteger)((rows + 63) / 64), 1);
        MTLSize tgs = MTLSizeMake(H3_GPU_TG, 1, 1);
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_gemm];
        [e setBuffer:ba offset:ao atIndex:0];
        [e setBuffer:bw offset:wo atIndex:1];
        [e setBuffer:bc offset:co atIndex:2];
        [e setBytes:&ar length:sizeof(ar) atIndex:3];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        int ok = [cb status] == MTLCommandBufferStatusCompleted;
        /* The activation and output handles alias pages the caller owns;
         * dropping them before it frees those pages is the whole contract. */
        ba = nil; bc = nil;
        return ok;
    }
}


typedef struct { int seq, ld, hoff; float scale; } h3a_args;

int h3m_attention(const float *q, const float *k, const float *v, float *o,
                  int seq, int ld, int heads) {
    if (!g_dev || !g_attn) return 0;
    @autoreleasepool {
        NSUInteger qo = 0, ko = 0, vo = 0, oo = 0;
        id<MTLBuffer> bq = h3m_wrap(q, (size_t)ld * (size_t)seq * sizeof(float), &qo, 0);
        id<MTLBuffer> bk = h3m_wrap(k, (size_t)ld * (size_t)seq * sizeof(float), &ko, 0);
        id<MTLBuffer> bv = h3m_wrap(v, (size_t)ld * (size_t)seq * sizeof(float), &vo, 0);
        id<MTLBuffer> bo = h3m_wrap(o, (size_t)ld * (size_t)seq * sizeof(float), &oo, 0);
        if (!bq || !bk || !bv || !bo) return 0;

        h3a_args ar = {seq, ld, 128, 1.0f / sqrtf(128.0f)};
        MTLSize grid = MTLSizeMake((NSUInteger)((seq + 63) / 64), (NSUInteger)heads, 1);
        MTLSize tgs = MTLSizeMake(256, 1, 1);
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_attn];
        [e setBuffer:bq offset:qo atIndex:0];
        [e setBuffer:bk offset:ko atIndex:1];
        [e setBuffer:bv offset:vo atIndex:2];
        [e setBuffer:bo offset:oo atIndex:3];
        [e setBytes:&ar length:sizeof(ar) atIndex:4];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:tgs];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}
