# okc: problem=muse_bf16_proj
"""Rung 2. Chapter 4's kernel 2: the same plan, with neighbouring threads reading neighbouring bytes.

prepare() stores every weight transposed, W^T [K, N], once and untimed. Thread (m, n) still owns one
output, but now the 32 threads of a warp read W^T[k][n .. n+31]: 64 neighbouring bytes, two crates,
instead of 32 crates."""

import os

import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = "torch::Tensor proj(torch::Tensor x, torch::Tensor w, int64_t n);"

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float as_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float as_float(float v) { return v; }
__device__ __forceinline__ void put(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
__device__ __forceinline__ void put(float* p, float v) { *p = v; }

template <typename WT>
__global__ void proj_coalesced(const __nv_bfloat16* __restrict__ x, const WT* __restrict__ wt,
                               WT* __restrict__ out, int M, int N, int K, int ldw) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;   // neighbouring threads: neighbouring COLUMNS of W^T
    int m = blockIdx.y;
    if (n >= N) return;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
        sum += as_float(x[(size_t)m * K + k]) * as_float(wt[(size_t)k * ldw + n]);
    put(&out[(size_t)m * N + n], sum);
}

torch::Tensor proj(torch::Tensor x, torch::Tensor wt, int64_t n) {
    const int M = x.size(0), K = x.size(1), N = (int)n, ldw = wt.size(1);
    auto out = torch::empty({M, N}, x.options().dtype(wt.scalar_type()));
    dim3 block(256), grid((N + 255) / 256, M);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto xp = (const __nv_bfloat16*)x.data_ptr();
    if (wt.scalar_type() == torch::kFloat32)
        proj_coalesced<float><<<grid, block, 0, stream>>>(xp, wt.data_ptr<float>(), out.data_ptr<float>(), M, N, K, ldw);
    else
        proj_coalesced<__nv_bfloat16><<<grid, block, 0, stream>>>(
            xp, (const __nv_bfloat16*)wt.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, ldw);
    return out;
}
"""

_ext = load_inline("okc_r02_coalesced", CPP, cuda_sources=CUDA, functions=["proj"],
                   extra_cuda_cflags=["-O3"], verbose=False)


def prepare(weights):
    # W [N, K] -> W^T [K, N]: same values, same precision, stored the other way round.
    return {name: w.t().contiguous() for name, w in weights.items()}


def kernel_fn(data, state):
    cfg = data["config"]
    return _ext.proj(data["x"], state[cfg["layer"]], cfg["n"])
