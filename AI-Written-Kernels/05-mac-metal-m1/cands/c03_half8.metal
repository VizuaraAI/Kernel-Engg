// c03_half8: one SIMD-group per row, 4 rows per threadgroup; each lane loads 8 weights
// (16 bytes, two half4) per step, so one SIMD-group step covers 256 weights.
// K must be a multiple of 8.
// MV threads=128 rows=4
#include <metal_stdlib>
using namespace metal;

kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint row = tg * 4 + sg;
    if (row >= N) return;
    device const half4* w = (device const half4*)(W + (ulong)row * K);
    device const float4* x4 = (device const float4*)x;
    uint K8 = K / 8;
    float acc = 0.0f;
    for (uint k = ln; k < K8; k += 32) {
        acc += dot(float4(w[2 * k]), x4[2 * k]);
        acc += dot(float4(w[2 * k + 1]), x4[2 * k + 1]);
    }
    acc = simd_sum(acc);
    if (ln == 0) y[row] = acc;
}
