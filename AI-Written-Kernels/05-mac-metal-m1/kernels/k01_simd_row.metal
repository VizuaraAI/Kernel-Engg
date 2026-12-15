// c01_simd_row: one SIMD-group (32 threads) per output row. Lanes read neighbouring
// elements (coalesced), each keeps a partial sum, simd_sum() adds the 32 partials.
// 4 SIMD-groups per threadgroup -> 4 rows per threadgroup.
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
    device const half* w = W + (ulong)row * K;
    float acc = 0.0f;
    for (uint k = ln; k < K; k += 32) acc += float(w[k]) * x[k];
    acc = simd_sum(acc);
    if (ln == 0) y[row] = acc;
}
