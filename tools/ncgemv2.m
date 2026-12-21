/* ncgemv2 — BF16 GEMV kernel variants on the NemoChonk decode shapes.
 * Standalone probe (Metal + Foundation only). Measures one-dispatch-per-commit
 * and a batched chain in one command buffer. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static const char *SRC =
"using namespace metal;\n"
"typedef struct { uint k; uint cols; uint rows_per_tg; uint pad; } gargs;\n"
"static inline float bf(uint h) { return as_type<float>((uint)h << 16u); }\n"
"// A: uint2 weights, f32 x, 4/lane, stride 128\n"
"kernel void gemv_a(constant gargs &a [[buffer(0)]], device const ushort *w [[buffer(1)]],\n"
" device const float *x [[buffer(2)]], device float *o [[buffer(3)]],\n"
" uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
" ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
" const uint c = gid.y * a.rows_per_tg + sg; if (c >= a.cols) return;\n"
" device const ushort *row = w + (ulong)c * a.k; float sum = 0.f;\n"
" for (uint j = lane * 4u; j < a.k; j += 128u) {\n"
"  uint2 p = *(device const uint2 *)(row + j);\n"
"  float2 xa = *(device const float2 *)(x + j); float2 xb = *(device const float2 *)(x + j + 2u);\n"
"  sum = fma(bf(p.x & 0xffffu), xa.x, sum); sum = fma(bf(p.x >> 16u), xa.y, sum);\n"
"  sum = fma(bf(p.y & 0xffffu), xb.x, sum); sum = fma(bf(p.y >> 16u), xb.y, sum); }\n"
" if (lane == 0) o[c] = simd_sum(sum); }\n"
"// B: uint4 weights, f32 x, 8/lane, stride 256\n"
"kernel void gemv_b(constant gargs &a [[buffer(0)]], device const ushort *w [[buffer(1)]],\n"
" device const float *x [[buffer(2)]], device float *o [[buffer(3)]],\n"
" uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
" ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
" const uint c = gid.y * a.rows_per_tg + sg; if (c >= a.cols) return;\n"
" device const ushort *row = w + (ulong)c * a.k; float sum = 0.f;\n"
" for (uint j = lane * 8u; j < a.k; j += 256u) {\n"
"  uint4 p = *(device const uint4 *)(row + j);\n"
"  float4 xa = *(device const float4 *)(x + j); float4 xb = *(device const float4 *)(x + j + 4u);\n"
"  sum = fma(bf(p.x & 0xffffu), xa.x, sum); sum = fma(bf(p.x >> 16u), xa.y, sum);\n"
"  sum = fma(bf(p.y & 0xffffu), xa.z, sum); sum = fma(bf(p.y >> 16u), xa.w, sum);\n"
"  sum = fma(bf(p.z & 0xffffu), xb.x, sum); sum = fma(bf(p.z >> 16u), xb.y, sum);\n"
"  sum = fma(bf(p.w & 0xffffu), xb.z, sum); sum = fma(bf(p.w >> 16u), xb.w, sum); }\n"
" if (lane == 0) o[c] = simd_sum(sum); }\n"
"// C: uint4 weights, bf16 x, 8/lane, stride 256\n"
"kernel void gemv_c(constant gargs &a [[buffer(0)]], device const ushort *w [[buffer(1)]],\n"
" device const ushort *x [[buffer(2)]], device float *o [[buffer(3)]],\n"
" uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
" ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
" const uint c = gid.y * a.rows_per_tg + sg; if (c >= a.cols) return;\n"
" device const ushort *row = w + (ulong)c * a.k; float sum = 0.f;\n"
" for (uint j = lane * 8u; j < a.k; j += 256u) {\n"
"  uint4 p = *(device const uint4 *)(row + j);\n"
"  uint4 q = *(device const uint4 *)(x + j);\n"
"  sum = fma(bf(p.x & 0xffffu), bf(q.x & 0xffffu), sum); sum = fma(bf(p.x >> 16u), bf(q.x >> 16u), sum);\n"
"  sum = fma(bf(p.y & 0xffffu), bf(q.y & 0xffffu), sum); sum = fma(bf(p.y >> 16u), bf(q.y >> 16u), sum);\n"
"  sum = fma(bf(p.z & 0xffffu), bf(q.z & 0xffffu), sum); sum = fma(bf(p.z >> 16u), bf(q.z >> 16u), sum);\n"
"  sum = fma(bf(p.w & 0xffffu), bf(q.w & 0xffffu), sum); sum = fma(bf(p.w >> 16u), bf(q.w >> 16u), sum); }\n"
" if (lane == 0) o[c] = simd_sum(sum); }\n"
"// D: uint4 weights, bf16 x, rp=2 rows/simdgroup\n"
"kernel void gemv_d(constant gargs &a [[buffer(0)]], device const ushort *w [[buffer(1)]],\n"
" device const ushort *x [[buffer(2)]], device float *o [[buffer(3)]],\n"
" uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
" ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
" const uint c = (gid.y * a.rows_per_tg + sg) * 2u; if (c >= a.cols) return;\n"
" const bool has1 = c + 1u < a.cols;\n"
" device const ushort *r0 = w + (ulong)c * a.k; device const ushort *r1 = r0 + a.k;\n"
" float s0 = 0.f, s1 = 0.f;\n"
" for (uint j = lane * 8u; j < a.k; j += 256u) {\n"
"  uint4 p = *(device const uint4 *)(r0 + j); uint4 q = *(device const uint4 *)(x + j);\n"
"  float x0 = bf(q.x & 0xffffu), x1 = bf(q.x >> 16u), x2 = bf(q.y & 0xffffu), x3 = bf(q.y >> 16u);\n"
"  float x4 = bf(q.z & 0xffffu), x5 = bf(q.z >> 16u), x6 = bf(q.w & 0xffffu), x7 = bf(q.w >> 16u);\n"
"  s0 = fma(bf(p.x & 0xffffu), x0, s0); s0 = fma(bf(p.x >> 16u), x1, s0);\n"
"  s0 = fma(bf(p.y & 0xffffu), x2, s0); s0 = fma(bf(p.y >> 16u), x3, s0);\n"
"  s0 = fma(bf(p.z & 0xffffu), x4, s0); s0 = fma(bf(p.z >> 16u), x5, s0);\n"
"  s0 = fma(bf(p.w & 0xffffu), x6, s0); s0 = fma(bf(p.w >> 16u), x7, s0);\n"
"  if (has1) { uint4 u = *(device const uint4 *)(r1 + j);\n"
"   s1 = fma(bf(u.x & 0xffffu), x0, s1); s1 = fma(bf(u.x >> 16u), x1, s1);\n"
"   s1 = fma(bf(u.y & 0xffffu), x2, s1); s1 = fma(bf(u.y >> 16u), x3, s1);\n"
"   s1 = fma(bf(u.z & 0xffffu), x4, s1); s1 = fma(bf(u.z >> 16u), x5, s1);\n"
"   s1 = fma(bf(u.w & 0xffffu), x6, s1); s1 = fma(bf(u.w >> 16u), x7, s1); } }\n"
" if (lane == 0) { o[c] = simd_sum(s0); if (has1) o[c+1] = simd_sum(s1); } }\n"
"// E: uint4 weights, f32 x, rp=2\n"
"kernel void gemv_e(constant gargs &a [[buffer(0)]], device const ushort *w [[buffer(1)]],\n"
" device const float *x [[buffer(2)]], device float *o [[buffer(3)]],\n"
" uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
" ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
" const uint c = (gid.y * a.rows_per_tg + sg) * 2u; if (c >= a.cols) return;\n"
" const bool has1 = c + 1u < a.cols;\n"
" device const ushort *r0 = w + (ulong)c * a.k; device const ushort *r1 = r0 + a.k;\n"
" float s0 = 0.f, s1 = 0.f;\n"
" for (uint j = lane * 8u; j < a.k; j += 256u) {\n"
"  uint4 p = *(device const uint4 *)(r0 + j);\n"
"  float4 xa = *(device const float4 *)(x + j); float4 xb = *(device const float4 *)(x + j + 4u);\n"
"  s0 = fma(bf(p.x & 0xffffu), xa.x, s0); s0 = fma(bf(p.x >> 16u), xa.y, s0);\n"
"  s0 = fma(bf(p.y & 0xffffu), xa.z, s0); s0 = fma(bf(p.y >> 16u), xa.w, s0);\n"
"  s0 = fma(bf(p.z & 0xffffu), xb.x, s0); s0 = fma(bf(p.z >> 16u), xb.y, s0);\n"
"  s0 = fma(bf(p.w & 0xffffu), xb.z, s0); s0 = fma(bf(p.w >> 16u), xb.w, s0);\n"
"  if (has1) { uint4 u = *(device const uint4 *)(r1 + j);\n"
"   s1 = fma(bf(u.x & 0xffffu), xa.x, s1); s1 = fma(bf(u.x >> 16u), xa.y, s1);\n"
"   s1 = fma(bf(u.y & 0xffffu), xa.z, s1); s1 = fma(bf(u.y >> 16u), xa.w, s1);\n"
"   s1 = fma(bf(u.z & 0xffffu), xb.x, s1); s1 = fma(bf(u.z >> 16u), xb.y, s1);\n"
"   s1 = fma(bf(u.w & 0xffffu), xb.z, s1); s1 = fma(bf(u.w >> 16u), xb.w, s1); } }\n"
" if (lane == 0) { o[c] = simd_sum(s0); if (has1) o[c+1] = simd_sum(s1); } }\n"
"// F: float4 weight loads (16B) + float4 x, plain f32 accumulate (upper bound)\n"
"kernel void gemv_f(constant gargs &a [[buffer(0)]], device const ushort *w [[buffer(1)]],\n"
" device const float *x [[buffer(2)]], device float *o [[buffer(3)]],\n"
" uint2 gid [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
" ushort sg [[simdgroup_index_in_threadgroup]]) {\n"
" const uint c = gid.y * a.rows_per_tg + sg; if (c >= a.cols) return;\n"
" device const ushort *row = w + (ulong)c * a.k; float sum = 0.f;\n"
" for (uint j = lane * 4u; j < a.k; j += 128u) {\n"
"  uint2 p = *(device const uint2 *)(row + j);\n"
"  float4 xq = *(device const float4 *)(x + j);\n"
"  sum = fma(bf(p.x & 0xffffu), xq.x, sum); sum = fma(bf(p.x >> 16u), xq.y, sum);\n"
"  sum = fma(bf(p.y & 0xffffu), xq.z, sum); sum = fma(bf(p.y >> 16u), xq.w, sum); }\n"
" if (lane == 0) o[c] = simd_sum(sum); }\n";

typedef struct { uint k; uint cols; uint rows_per_tg; uint pad; } gargs;

int main(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("no device\n"); return 1; }
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:SRC]
                                              options:nil error:&err];
        if (!lib) { printf("compile failed: %s\n",
                           err ? err.localizedDescription.UTF8String : "?"); return 1; }
        const char *names[] = {"gemv_a","gemv_b","gemv_c","gemv_d","gemv_e","gemv_f"};
        id<MTLComputePipelineState> pso[6];
        for (int i = 0; i < 6; i++) {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
            pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
            if (!pso[i]) { printf("pso %s failed\n", names[i]); return 1; }
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];

        /* one 64 MiB weight region reused at different shapes */
        size_t wbytes = 64ull << 20;
        void *wp = NULL;
        if (posix_memalign(&wp, 4096, wbytes)) return 1;
        memset(wp, 0x3c, wbytes);
        id<MTLBuffer> wb = [dev newBufferWithBytesNoCopy:wp length:wbytes
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (!wb) { printf("no shared buffer\n"); return 1; }
        id<MTLBuffer> xb = [dev newBufferWithLength:16384 * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob = [dev newBufferWithLength:262144 * 4 options:MTLResourceStorageModeShared];
        memset(xb.contents, 0x3c, 16384 * 4);

        struct { const char *name; int k, cols; } shapes[] = {
            {"wq 3072x3072", 3072, 3072},
            {"wk 3072x9216", 3072, 9216},
            {"o  4608x3072", 4608, 3072},
            {"dense w1 3072x12288", 3072, 12288},
        };
        for (size_t si = 0; si < sizeof(shapes)/sizeof(shapes[0]); si++) {
            int k = shapes[si].k, cols = shapes[si].cols;
            double bytes = (double)k * cols * 2.0;
            printf("== %s (%.1f MB)\n", shapes[si].name, bytes / 1e6);
            for (int vi = 0; vi < 6; vi++) {
                for (int tg = 0; tg < 3; tg++) {
                    int rpt = (vi == 3 || vi == 4) ? (tg == 0 ? 4 : (tg == 1 ? 8 : 2))
                                                   : (tg == 0 ? 4 : (tg == 1 ? 8 : 16));
                    gargs a = { (uint)k, (uint)cols, (uint)rpt, 0 };
                    int N = 20;
                    /* warm */
                    for (int it = 0; it < 3; it++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:pso[vi]];
                        [e setBytes:&a length:sizeof(a) atIndex:0];
                        [e setBuffer:wb offset:0 atIndex:1];
                        [e setBuffer:xb offset:0 atIndex:2];
                        [e setBuffer:ob offset:0 atIndex:3];
                        int rows_per_group = rpt * ((vi == 3 || vi == 4) ? 2 : 1);
                        [e dispatchThreadgroups:MTLSizeMake(1, (cols + rows_per_group - 1) / rows_per_group, 1)
                            threadsPerThreadgroup:MTLSizeMake(rpt * 32, 1, 1)];
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    }
                    double gpu_ms = 0;
                    for (int it = 0; it < N; it++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        [e setComputePipelineState:pso[vi]];
                        [e setBytes:&a length:sizeof(a) atIndex:0];
                        [e setBuffer:wb offset:0 atIndex:1];
                        [e setBuffer:xb offset:0 atIndex:2];
                        [e setBuffer:ob offset:0 atIndex:3];
                        int rows_per_group = rpt * ((vi == 3 || vi == 4) ? 2 : 1);
                        [e dispatchThreadgroups:MTLSizeMake(1, (cols + rows_per_group - 1) / rows_per_group, 1)
                            threadsPerThreadgroup:MTLSizeMake(rpt * 32, 1, 1)];
                        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                    }
                    gpu_ms /= N;
                    printf("  %s rpt=%2d: gpu %6.3f ms %6.1f GB/s\n",
                           names[vi], rpt, gpu_ms, cols * (double)k * 2.0 / (gpu_ms * 1e6));
                }
            }
        }
        /* head-size single dispatch (262144 x 3072) on a 1.6 GiB buffer */
        {
            int k = 3072, cols = 262144;
            size_t hb = (size_t)k * cols * 2;
            void *hp = NULL;
            if (posix_memalign(&hp, 4096, hb) == 0) {
                memset(hp, 0x3c, hb);
                id<MTLBuffer> hbuf = [dev newBufferWithBytesNoCopy:hp length:hb
                                                           options:MTLResourceStorageModeShared
                                                       deallocator:nil];
                if (hbuf) {
                    printf("== head 3072x262144 (%.1f MB)\n", hb / 1e6);
                    for (int vi = 0; vi < 6; vi++) {
                        for (int tg = 0; tg < 3; tg++) {
                            int rpt = (vi == 3 || vi == 4) ? (tg == 0 ? 4 : (tg == 1 ? 8 : 2))
                                                           : (tg == 0 ? 4 : (tg == 1 ? 8 : 16));
                            gargs a = { (uint)k, (uint)cols, (uint)rpt, 0 };
                            int N = 5;
                            double gpu_ms = 0;
                            for (int it = 0; it < N; it++) {
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                                [e setComputePipelineState:pso[vi]];
                                [e setBytes:&a length:sizeof(a) atIndex:0];
                                [e setBuffer:hbuf offset:0 atIndex:1];
                                [e setBuffer:xb offset:0 atIndex:2];
                                [e setBuffer:ob offset:0 atIndex:3];
                                int rpg = rpt * ((vi == 3 || vi == 4) ? 2 : 1);
                                [e dispatchThreadgroups:MTLSizeMake(1, (cols + rpg - 1) / rpg, 1)
                                    threadsPerThreadgroup:MTLSizeMake(rpt * 32, 1, 1)];
                                [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
                                gpu_ms += (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
                            }
                            gpu_ms /= N;
                            printf("  %s rpt=%2d: gpu %6.3f ms %6.1f GB/s\n",
                                   names[vi], rpt, gpu_ms, (double)hb / (gpu_ms * 1e6));
                        }
                    }
                }
            }
        }
    }
    return 0;
}
