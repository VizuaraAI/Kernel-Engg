// c08_x_in_tg: as k03 (unrolled half4 rows) but x is first copied into threadgroup memory (one barrier), and all
// SIMD-groups read x from there.
// MV threads=128 rows=4
#include <metal_stdlib>
using namespace metal;
template <uint K4>
inline float rowdot(device const half4* w, threadgroup const float4* x4, uint ln) {
    float a[(K4 + 31) / 32];
#pragma unroll
    for (uint i = 0; i < (K4 + 31) / 32; i++) {
        uint k = ln + 32 * i;
        a[i] = (k < K4) ? dot(float4(w[k]), x4[k]) : 0.0f;
    }
    float s = 0.0f;
#pragma unroll
    for (uint i = 0; i < (K4 + 31) / 32; i++) s += a[i];
    return s;
}
kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup float4 xs[384];
    device const float4* x4 = (device const float4*)x;
    for (uint k = t; k < K / 4; k += 128) xs[k] = x4[k];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = min(tg * 4 + sg, N - 1);
    device const half4* w = (device const half4*)(W + (ulong)row * K);
    float acc;
    if (K == 576) acc = rowdot<144>(w, xs, ln);
    else acc = rowdot<384>(w, xs, ln);
    acc = simd_sum(acc);
    if (ln == 0 && tg * 4 + sg < N) y[row] = acc;
}
