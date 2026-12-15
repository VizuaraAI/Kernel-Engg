// bw.m - achievable GPU memory bandwidth on this Mac: a copy kernel and a read-only kernel,
// timed with command-buffer GPU timestamps, median of many reps.
// Build: clang -O2 -fobjc-arc -framework Metal -framework Foundation -framework CoreGraphics tools/bw.m -o bench/bw
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
static int cmpd(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }
int main(int argc, char** argv) { @autoreleasepool {
    size_t MB = argc > 1 ? atoi(argv[1]) : 128, n4 = MB * 1024 * 1024 / 16; int reps = 25;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    NSString* src = @"#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void copy4(device const float4* a [[buffer(0)]], device float4* b [[buffer(1)]], uint i [[thread_position_in_grid]]) { b[i] = a[i]; }\n"
      "kernel void read4(device const float4* a [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n [[buffer(2)]],\n"
      "  uint i [[thread_position_in_grid]], uint g [[threads_per_grid]]) { float4 s = 0; for (uint j = i; j < n; j += g) s += a[j];\n"
      "  if (s.x + s.y + s.z + s.w == 12345.678f) out[i] = 1; }\n";
    NSError* e = nil; id<MTLLibrary> lib = [d newLibraryWithSource:src options:nil error:&e];
    if (!lib) { printf("%s\n", e.description.UTF8String); return 1; }
    id<MTLComputePipelineState> pc = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"copy4"] error:&e];
    id<MTLComputePipelineState> pr = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"read4"] error:&e];
    id<MTLBuffer> a = [d newBufferWithLength:n4 * 16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> b = [d newBufferWithLength:n4 * 16 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> o = [d newBufferWithLength:4 * 1024 * 1024 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [d newCommandQueue];
    double tc[64], tr[64]; uint32_t n32 = (uint32_t)n4;
    for (int r = -3; r < reps; r++) {
        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
        [en setComputePipelineState:pc]; [en setBuffer:a offset:0 atIndex:0]; [en setBuffer:b offset:0 atIndex:1];
        [en dispatchThreads:MTLSizeMake(n4, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (r >= 0) tc[r] = cb.GPUEndTime - cb.GPUStartTime;
        cb = [q commandBuffer]; en = [cb computeCommandEncoder];
        [en setComputePipelineState:pr]; [en setBuffer:a offset:0 atIndex:0]; [en setBuffer:o offset:0 atIndex:1];
        [en setBytes:&n32 length:4 atIndex:2];
        [en dispatchThreads:MTLSizeMake(7 * 1024 * 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (r >= 0) tr[r] = cb.GPUEndTime - cb.GPUStartTime;
    }
    qsort(tc, reps, sizeof(double), cmpd); qsort(tr, reps, sizeof(double), cmpd);
    double bytes = (double)n4 * 16;
    printf("{\"buffer_MB\":%zu,\"reps\":%d,\"copy_GBps_median\":%.2f,\"copy_GBps_best\":%.2f,"
           "\"read_GBps_median\":%.2f,\"read_GBps_best\":%.2f}\n", MB, reps,
           2 * bytes / tc[reps / 2] / 1e9, 2 * bytes / tc[0] / 1e9, bytes / tr[reps / 2] / 1e9, bytes / tr[0] / 1e9);
}}
