// c07_16lanes_unrolled: 16 lanes per row (2 rows per SIMD-group, 8 rows per threadgroup), fully unrolled:
// K=576 -> exactly 9 half4 loads per lane, K=1536 -> 24, no idle lanes.
// MV threads=128 rows=8
#include <metal_stdlib>
using namespace metal;
template <uint K4>
inline float rowdot16(device const half4* w, device const float4* x4, uint l) {
    float a[K4 / 16];
#pragma unroll
    for (uint i = 0; i < K4 / 16; i++) a[i] = dot(float4(w[l + 16 * i]), x4[l + 16 * i]);
    float s = 0.0f;
#pragma unroll
    for (uint i = 0; i < K4 / 16; i++) s += a[i];
    return s;
}
kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint r = tg * 8 + sg * 2 + (ln >> 4), l = ln & 15;
    uint row = min(r, N - 1);
    device const half4* w = (device const half4*)(W + (ulong)row * K);
    device const float4* x4 = (device const float4*)x;
    float acc = (K == 576) ? rowdot16<144>(w, x4, l) : rowdot16<384>(w, x4, l);
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (l == 0 && r < N) y[row] = acc;
}
