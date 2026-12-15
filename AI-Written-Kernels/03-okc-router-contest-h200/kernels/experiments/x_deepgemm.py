# okc: problem=muse_bf16_proj
"""Experiment: DeepGEMM's Hopper BF16 GEMM (wgmma + TMA, JIT-compiled per shape) against cuBLAS.

bf16_gemm_nt(a, b, d, c=None) computes d = a @ b^T (+ c): the same NT layout as x @ W^T. The router
runs it twice into one FP32 output, hi then lo with c = the hi result."""

import os

import torch
import torch.nn.functional as F
import deep_gemm as dg


def prepare(weights):
    state = {"w": {}}
    for name, w in weights.items():
        if w.dtype == torch.float32:
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["w"][name] = (hi.contiguous(), lo.contiguous(), w.contiguous())
        else:
            state["w"][name] = (w.contiguous(), None, None)
    return state


def run(data, state, cfg):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    w, lo, w32 = state["w"][layer]
    m = x.shape[0]
    path = cfg["path"]
    if path == "cublas":                           # the call SGLang makes
        if lo is None:
            return F.linear(x, w[:n])
        if m <= 8:
            return F.linear(x.float(), w32)
        return torch.mm(x, w.t(), out_dtype=torch.float32) + torch.mm(x, lo.t(), out_dtype=torch.float32)
    if path == "deepgemm":
        if lo is None:
            out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
            dg.bf16_gemm_nt(x, w[:n], out)
            return out
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)
        dg.bf16_gemm_nt(x, w, out)
        dg.bf16_gemm_nt(x, lo, out, c=out)
        return out
    if path == "cublaslt":
        if lo is None:
            out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
            dg.cublaslt_gemm_nt(x, w[:n], out)
            return out
        out = torch.empty((m, n), device=x.device, dtype=torch.float32)
        dg.cublaslt_gemm_nt(x, w, out)
        dg.cublaslt_gemm_nt(x, lo, out, c=out)
        return out
    raise ValueError(path)


def configs_for(m, layer):
    return [{"path": "cublas"}, {"path": "deepgemm"}, {"path": "cublaslt"}]


def kernel_fn(data, state):
    return run(data, state, {"path": "deepgemm"})
