// o2_ksplit_half4: llama.cpp's K-split (idea I1, ggml-org/llama.cpp mul_mv.metal) on top of our
// half4 lanes: 4 SIMD-groups (128 lanes) share each row's K, every lane busy:
// K=576 -> 144 half4 -> 1-2 loads per lane per row; 4 rows per threadgroup, so x loaded
// per lane is reused for 4 rows. Partial sums go through threadgroup memory.
// MV threads=128 rows=4
#include <metal_stdlib>
using namespace metal;
#define NR 4
#define NSG 4

template <uint K4>
inline void rows4(device const half* W, uint K, uint r0, device const float4* x4, uint t, thread float* acc) {
#pragma unroll
    for (uint i = 0; i < (K4 + 127) / 128; i++) {
        uint k = t + 128 * i;
        if (k < K4) {
            float4 xv = x4[k];
#pragma unroll
            for (uint r = 0; r < NR; r++)
                acc[r] += dot(float4(((device const half4*)(W + (ulong)(r0 + r) * K))[k]), xv);
        }
    }
}
kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup float part[NR][NSG];
    uint r0 = tg * NR;
    device const float4* x4 = (device const float4*)x;
    float acc[NR] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (K == 576) rows4<144>(W, K, r0, x4, t, acc);
    else if (K == 1536) rows4<384>(W, K, r0, x4, t, acc);
    else for (uint k = t; k < K / 4; k += 128) for (uint r = 0; r < NR; r++)
        acc[r] += dot(float4(((device const half4*)(W + (ulong)(r0 + r) * K))[k]), x4[k]);
    for (uint r = 0; r < NR; r++) {
        float s = simd_sum(acc[r]);
        if (ln == 0) part[r][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && ln < NR && r0 + ln < N)
        y[r0 + ln] = part[ln][0] + part[ln][1] + part[ln][2] + part[ln][3];
}
