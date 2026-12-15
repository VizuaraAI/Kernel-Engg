# okc: problem=muse_bf16_proj
"""Rung 1. Chapter 4's kernel 1: one thread for each output element.

Thread (m, n) walks row n of W and row m of x, one multiply-add at a time. Neighbouring threads
take neighbouring rows of W, which sit K elements apart in memory, so a warp's 32 reads of W land
in 32 different 32-byte crates."""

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
__global__ void proj_naive(const __nv_bfloat16* __restrict__ x, const WT* __restrict__ w,
                           WT* __restrict__ out, int M, int N, int K) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;   // neighbouring threads: neighbouring ROWS of W
    int m = blockIdx.y;
    if (n >= N) return;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k)
        sum += as_float(x[(size_t)m * K + k]) * as_float(w[(size_t)n * K + k]);
    put(&out[(size_t)m * N + n], sum);
}

torch::Tensor proj(torch::Tensor x, torch::Tensor w, int64_t n) {
    const int M = x.size(0), K = x.size(1), N = (int)n;
    auto out = torch::empty({M, N}, x.options().dtype(w.scalar_type()));
    dim3 block(256), grid((N + 255) / 256, M);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto xp = (const __nv_bfloat16*)x.data_ptr();
    if (w.scalar_type() == torch::kFloat32)
        proj_naive<float><<<grid, block, 0, stream>>>(xp, w.data_ptr<float>(), out.data_ptr<float>(), M, N, K);
    else
        proj_naive<__nv_bfloat16><<<grid, block, 0, stream>>>(
            xp, (const __nv_bfloat16*)w.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K);
    return out;
}
"""

_ext = load_inline("okc_r01_naive", CPP, cuda_sources=CUDA, functions=["proj"],
                   extra_cuda_cflags=["-O3"], verbose=False)


def prepare(weights):
    return {name: w.contiguous() for name, w in weights.items()}


def kernel_fn(data, state):
    cfg = data["config"]
    return _ext.proj(data["x"], state[cfg["layer"]], cfg["n"])
