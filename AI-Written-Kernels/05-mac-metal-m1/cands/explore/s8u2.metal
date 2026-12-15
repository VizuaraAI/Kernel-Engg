// explore: half4 lanes, one row per SIMD-group, 8 SIMD-groups per threadgroup, unroll 2
// MV threads=256 rows=8
#include <metal_stdlib>
using namespace metal;
kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint row = tg * 8 + sg;
    if (row >= N) return;
    device const half4* w = (device const half4*)(W + (ulong)row * K);
    device const float4* x4 = (device const float4*)x;
    uint K4 = K / 4;
    float a0 = 0.0f, a1 = 0.0f;
    uint k = ln;
    for (; k + 32 < K4; k += 64) { a0 += dot(float4(w[k]), x4[k]); a1 += dot(float4(w[k + 32]), x4[k + 32]); }
    if (k < K4) a0 += dot(float4(w[k]), x4[k]);
    float acc = simd_sum(a0 + a1);
    if (ln == 0) y[row] = acc;
}
