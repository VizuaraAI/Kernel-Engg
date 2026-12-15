// explore: 16 lanes per row (2 rows per SIMD-group), half4 loads; 8 rows per threadgroup.
// K=576 -> 9 steps per lane with no idle lanes.
// MV threads=128 rows=8
#include <metal_stdlib>
using namespace metal;
kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint row = tg * 8 + sg * 2 + (ln >> 4);
    uint l = ln & 15;
    row = min(row, N - 1);
    device const half4* w = (device const half4*)(W + (ulong)row * K);
    device const float4* x4 = (device const float4*)x;
    uint K4 = K / 4;
    float acc = 0.0f;
    for (uint k = l; k < K4; k += 16) acc += dot(float4(w[k]), x4[k]);
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (l == 0 && tg * 8 + sg * 2 + (ln >> 4) < N) y[row] = acc;
}
