// explore: dispatch-overhead floor. Writes one value per row, reads no weights. (Wrong on purpose.)
// MV threads=128 rows=4
#include <metal_stdlib>
using namespace metal;
kernel void matvec(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                   device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                   constant uint& N [[buffer(4)]],
                   uint tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint row = tg * 4 + sg;
    if (row < N && ln == 0) y[row] = x[0];
}
