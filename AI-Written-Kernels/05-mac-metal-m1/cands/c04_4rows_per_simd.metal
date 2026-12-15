// c04_4rows_per_simd: each SIMD-group computes 4 rows at once. A lane loads one float4 of x
// and reuses it against the 4 rows' half4 weights, so every lane has 4 independent loads in
// flight per step. 2 SIMD-groups per threadgroup -> 8 rows per threadgroup.
// MV threads=64 rows=8
#include <metal_stdlib>
using namespace metal;
#define R 4

kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint row0 = (tg * 2 + sg) * R;
    if (row0 >= N) return;
    device const float4* x4 = (device const float4*)x;
    uint K4 = K / 4;
    float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = ln; k < K4; k += 32) {
        float4 xv = x4[k];
        for (uint r = 0; r < R; r++) {
            uint row = min(row0 + r, N - 1);
            acc[r] += dot(float4(((device const half4*)(W + (ulong)row * K))[k]), xv);
        }
    }
    for (uint r = 0; r < R; r++) {
        float s = simd_sum(acc[r]);
        if (ln == 0 && row0 + r < N) y[row0 + r] = s;
    }
}
