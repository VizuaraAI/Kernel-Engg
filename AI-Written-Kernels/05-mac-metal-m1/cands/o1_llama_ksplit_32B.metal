// o1_llama_ksplit_32B: the llama.cpp f16 matvec layout, rewritten for our contract.
// Ideas from ggml-org/llama.cpp ggml-metal/kernels/mul_mv.metal (kernel_mul_mv_t_t_4_impl):
//  - 2 rows per threadgroup (nr0=2), 4 SIMD-groups split the K dimension of those rows,
//  - each lane reads 16 contiguous weights (4 x half4 = 32 bytes) per step; x is loaded once
//    into registers and reused for both rows,
//  - partial sums: simd_sum, then across SIMD-groups through threadgroup memory.
// MV threads=128 rows=2
#include <metal_stdlib>
using namespace metal;
#define NR 2
#define NSG 4

kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup float part[NR][NSG];
    uint r0 = tg * NR;
    uint nchunk = K / 16;                       // 16-weight chunks per row (576 -> 36, 1536 -> 96)
    device const float4* x4 = (device const float4*)x;
    float acc[NR] = {0.0f, 0.0f};
    for (uint c = sg * 32 + ln; c < nchunk; c += NSG * 32) {
        float4 xv0 = x4[4 * c], xv1 = x4[4 * c + 1], xv2 = x4[4 * c + 2], xv3 = x4[4 * c + 3];
        for (uint r = 0; r < NR; r++) {
            device const half4* w = (device const half4*)(W + (ulong)(r0 + r) * K) + 4 * c;
            acc[r] += dot(float4(w[0]), xv0) + dot(float4(w[1]), xv1) + dot(float4(w[2]), xv2) + dot(float4(w[3]), xv3);
        }
    }
    for (uint r = 0; r < NR; r++) {
        float s = simd_sum(acc[r]);
        if (ln == 0) part[r][sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && ln < NR && r0 + ln < N)
        y[r0 + ln] = part[ln][0] + part[ln][1] + part[ln][2] + part[ln][3];
}
