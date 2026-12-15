// c02_half4: as c01 (one SIMD-group per row, 4 rows per threadgroup) but every lane loads
// 4 weights at once as a half4 (8 bytes) and the matching float4 of x.
// K must be a multiple of 4 (576 and 1536 are).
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
    uint K4 = K / 4;
    float acc = 0.0f;
    for (uint k = ln; k < K4; k += 32) acc += dot(float4(w[k]), x4[k]);
    acc = simd_sum(acc);
    if (ln == 0) y[row] = acc;
}
