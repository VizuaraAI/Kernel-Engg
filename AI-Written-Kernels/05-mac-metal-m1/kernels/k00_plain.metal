// k00_plain: deliberately plain matvec. One thread per output row, scalar half loads.
// Contract (fixed by the judge): y[N] = W[N][K] (row-major fp16) . x[K] (fp32), fp32 out.
// buffer(0)=W, buffer(1)=x, buffer(2)=y, buffer(3)=K, buffer(4)=N.
// The line below tells the host how to launch it: threadgroups = ceil(N/rows), threads per group.
// MV threads=64 rows=64
#include <metal_stdlib>
using namespace metal;

kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    if (row >= N) return;
    device const half* w = W + (ulong)row * K;
    float acc = 0.0f;
    for (uint k = 0; k < K; k++) acc += float(w[k]) * x[k];
    y[row] = acc;
}
