// c06_2rows_per_tg: as k03 (unrolled half4 rows) but 2 SIMD-groups (2 rows) per threadgroup
// instead of 4: more, smaller threadgroups to spread over the 7 GPU cores. (k03 header follows:)
// k03: half4 lanes, one row per SIMD-group, 4 rows per threadgroup (as k02), but the
// loop is fully unrolled for the two K values the model uses (576, 1536), so each lane issues
// all of its weight loads before the first add instead of one load per loop trip.
// MV threads=64 rows=2
#include <metal_stdlib>
using namespace metal;
template <uint K4>
inline float rowdot(device const half4* w, device const float4* x4, uint ln) {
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
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint row = tg * 2 + sg;
    if (row >= N) return;
    device const half4* w = (device const half4*)(W + (ulong)row * K);
    device const float4* x4 = (device const float4*)x;
    float acc;
    if (K == 576) acc = rowdot<144>(w, x4, ln);
    else if (K == 1536) acc = rowdot<384>(w, x4, ln);
    else { acc = 0.0f; for (uint k = ln; k < K / 4; k += 32) acc += dot(float4(w[k]), x4[k]); }
    acc = simd_sum(acc);
    if (ln == 0) y[row] = acc;
}
