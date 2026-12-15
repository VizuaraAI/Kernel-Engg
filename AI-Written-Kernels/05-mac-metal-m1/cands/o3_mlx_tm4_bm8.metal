// o3_mlx_tm4_bm8: MLX's non-transposed gemv shape (idea I3, ml-explore/mlx kernels/gemv.h and
// matmul.cpp gemv_axbpy): each thread handles TM=4 rows x TN=4 columns, 32 lanes run along K,
// bm SIMD-groups per threadgroup with bm=8 when N >= 4096 (the LM head) and bm=4 otherwise.
// Launch geometry is fixed per file, so this uses 8 SIMD-groups (32 rows) for every shape;
// the loop over K is unrolled for K=576/1536 as in k03.
// MV threads=256 rows=32
#include <metal_stdlib>
using namespace metal;
#define TM 4

template <uint K4>
inline void tile(device const half* W, uint K, uint r0, device const float4* x4, uint ln, thread float* acc) {
#pragma unroll
    for (uint i = 0; i < (K4 + 31) / 32; i++) {
        uint k = ln + 32 * i;
        if (k < K4) {
            float4 xv = x4[k];
#pragma unroll
            for (uint r = 0; r < TM; r++)
                acc[r] += dot(float4(((device const half4*)(W + (ulong)(r0 + r) * K))[k]), xv);
        }
    }
}
kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint r0 = tg * 32 + sg * TM;
    if (r0 >= N) return;
    device const float4* x4 = (device const float4*)x;
    float acc[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (K == 576) tile<144>(W, K, r0, x4, ln, acc);
    else if (K == 1536) tile<384>(W, K, r0, x4, ln, acc);
    else for (uint k = ln; k < K / 4; k += 32) for (uint r = 0; r < TM; r++)
        acc[r] += dot(float4(((device const half4*)(W + (ulong)(r0 + r) * K))[k]), x4[k]);
    for (uint r = 0; r < TM; r++) {
        float s = simd_sum(acc[r]);
        if (ln == 0) y[r0 + r] = s;
    }
}
