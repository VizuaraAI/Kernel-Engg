"""First-data latency after the judge's gate: what sets it (coordinator, 29 Oct 17:00).

    MODAL_PROFILE=rajatdandekar python3 kernels/lab/measure/fdl.py [--reps 24]

gemm (17:02) saw the router's first group land 2.3-2.6 us after its first CTA started, whether the requests went out by
TMA or cp.async; skinny (16:40) saw xsq's first multiply at ~3.3 us. One DRAM round trip is ~0.35 us (28 Oct 14:10).
Kernel fdl_k<L> (module okc_measure_fdl_v1): G CTAs of T threads; CTA i's region starts at base[i % n] + (i / n) x
stride, where up to 64 bases come in the kernel's parameters (no load before the first data load). Every thread issues
L 16-byte-apart ld.global.cg loads at once (a CTA requests L x T x 16 bytes), then thread 0 stamps clock64 when its first
load's value is in a register (first data) and when its last one is; then __syncthreads and a last stamp.
Per launch: [the state's setup] -> the 1 GiB torch.sum gate (judge2's) -> fdl_k (plain launches; pointers change).
Memory states (one 2 MiB page per CTA region unless "dense"):
  warm       read in full again right after the gate (lines in L2, translations warm): the floor
  touched    read in full just before the gate (the gate evicts the lines)
  pagetouch  one line at the end of each 2 MiB page read before the gate; the timed loads read the page's start
  fresh      never touched since allocation (a new slice of a 40 GiB pool each launch)
  rot4       four regions in turn, so a region was last read ~4 x 35 launches (and gates) earlier
  st61       touched, but CTA i reads storage i % 61 of 61 separate allocations (r18af's state has 61 storages)
  dense      touched, all CTAs in one contiguous span (stride = a CTA's own bytes)
Sizes (G, T, L): one line on one SM; one line on each of 132 SMs; 16 KB, 64 KB and 256 KB a CTA on 132 SMs (the last is
34.6 MB requested at once). Writes results/fdl_<stamp>.json.
"""
import json
import os
import random
import statistics
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
IMAGE = "lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a"   # judge.py's
image = modal.Image.from_registry(IMAGE).env({"TORCH_EXTENSIONS_DIR": "/cache/torch_ext", "TORCH_CUDA_ARCH_LIST": "9.0"})
app = modal.App("okc-bf16-fdl", image=image)
cache = modal.Volume.from_name("okc-bf16-cache", create_if_missing=True)

CPP = ("void fdl(std::vector<int64_t> bases, int64_t stride, int64_t G, int64_t T, int64_t L, torch::Tensor out, "
       "torch::Tensor sink);")
CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
#include <vector>

namespace okc_fdl {
struct Bases { const char* p[64]; int n; };

template <int L>
__global__ void fdl_k(const Bases b, long long stride, unsigned long long* __restrict__ out, unsigned* __restrict__ sink) {
    long long c0; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c0) :: "memory");
    const char* p = b.p[blockIdx.x % b.n] + (long long)(blockIdx.x / b.n) * stride + (long long)threadIdx.x * 16;
    unsigned v[L];
#pragma unroll
    for (int l = 0; l < L; ++l)
        asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v[l]) : "l"(p + (long long)l * blockDim.x * 16) : "memory");
    unsigned acc;
    asm volatile("add.u32 %0, %1, 1;" : "=r"(acc) : "r"(v[0]));              // waits for the first load only
    long long c1; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c1) : "r"(acc) : "memory");
#pragma unroll
    for (int l = 1; l < L; ++l) asm volatile("add.u32 %0, %0, %1;" : "+r"(acc) : "r"(v[l]));
    long long c2; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c2) : "r"(acc) : "memory");
    __syncthreads();
    long long c3; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c3) :: "memory");
    unsigned long long g3; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g3) :: "memory");
    if (threadIdx.x == 0) {
        unsigned sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
        unsigned long long* o = out + (long long)blockIdx.x * 6;
        o[0] = sm; o[1] = (unsigned long long)c0; o[2] = (unsigned long long)c1; o[3] = (unsigned long long)c2;
        o[4] = (unsigned long long)c3; o[5] = g3;
    }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}
}  // namespace okc_fdl

void fdl(std::vector<int64_t> bases, int64_t stride, int64_t G, int64_t T, int64_t L, torch::Tensor out,
         torch::Tensor sink) {
    okc_fdl::Bases b;
    TORCH_CHECK(bases.size() >= 1 && bases.size() <= 64);
    b.n = (int)bases.size();
    for (int i = 0; i < b.n; ++i) b.p[i] = reinterpret_cast<const char*>(bases[i]);
    auto st = c10::cuda::getCurrentCUDAStream();
    unsigned long long* o = reinterpret_cast<unsigned long long*>(out.data_ptr());
    unsigned* s = reinterpret_cast<unsigned*>(sink.data_ptr());
    switch (L) {
        case 1: okc_fdl::fdl_k<1><<<G, T, 0, st>>>(b, stride, o, s); break;
        case 4: okc_fdl::fdl_k<4><<<G, T, 0, st>>>(b, stride, o, s); break;
        case 16: okc_fdl::fdl_k<16><<<G, T, 0, st>>>(b, stride, o, s); break;
        default: TORCH_CHECK(false, "L must be 1, 4 or 16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

SIZES = [(1, 32, 1), (132, 32, 1), (132, 256, 4), (132, 1024, 4), (132, 1024, 16)]
STATES = ["warm", "touched", "pagetouch", "fresh", "rot4", "st61", "dense"]
PAGE = 2 << 20


@app.function(gpu="H200", timeout=1800, volumes={"/cache": cache})
def run(reps=24, seed=0):
    import subprocess

    import torch
    from torch.utils.cpp_extension import load_inline

    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    mod = load_inline("okc_measure_fdl_v1", CPP, cuda_sources=CUDA, functions=["fdl"], extra_cuda_cflags=["-O3"],
                      verbose=False)
    rng = random.Random(seed)
    gate_buf = torch.empty(2**30 // 2, dtype=torch.bfloat16, device="cuda").normal_()
    gate_out = torch.empty((), dtype=torch.float32, device="cuda")

    def gate():
        torch.sum(gate_buf, dim=0, dtype=torch.float32, out=gate_out)

    sink = torch.zeros(4, dtype=torch.int32, device="cuda")
    outs = torch.zeros(132 * 6, dtype=torch.int64, device="cuda")
    span = 132 * PAGE                                        # one region: a 2 MiB page for each of 132 CTAs
    region = torch.empty(4 * span, dtype=torch.uint8, device="cuda")
    region.random_(0, 255)
    pool = torch.empty(40 << 30, dtype=torch.uint8, device="cuda")            # never touched before its one use
    st61 = [torch.empty(8 * PAGE, dtype=torch.uint8, device="cuda") for _ in range(61)]
    for t in st61:
        t.random_(0, 255)
    torch.cuda.synchronize()
    fresh_next = [0]

    def touch(t, off, nbytes):                              # read every 32-byte sector once (normal loads)
        torch.sum(t[off: off + nbytes].view(torch.uint8)[::16], dtype=torch.int64)

    raw = {(st, sz): [] for st in STATES for sz in SIZES}
    order = list(raw)
    for r in range(reps):
        rng.shuffle(order)
        for st, (G, T, L) in order:
            per = T * L * 16
            stride = per if st == "dense" else PAGE
            if st == "fresh":
                need = ((G * stride + PAGE - 1) // PAGE) * PAGE
                if fresh_next[0] + need > pool.numel():
                    continue
                bases, off0 = [pool.data_ptr() + fresh_next[0]], None
                fresh_next[0] += need
            elif st == "rot4":
                bases = [region.data_ptr() + (r % 4) * span]
            elif st == "st61":
                bases = [t.data_ptr() for t in st61]
                for t in st61:                               # touch what the CTAs read: 3 regions per storage
                    touch(t, 0, 3 * PAGE)
            else:
                bases = [region.data_ptr()]
                if st in ("touched", "dense"):
                    touch(region, 0, G * stride)
                elif st == "pagetouch":
                    torch.sum(region[: G * PAGE].view(torch.uint8)[PAGE - 16:: PAGE], dtype=torch.int64)
            gate()
            if st == "warm":
                touch(region, 0, G * stride)
            mod.fdl(bases, stride, G, T, L, outs, sink)
            torch.cuda.synchronize()
            o = outs[: G * 6].view(G, 6).cpu().tolist()
            raw[(st, (G, T, L))].append([(x[2] - x[1], x[3] - x[1], x[4] - x[1]) for x in o])
    # cycles -> us at the SM clock measured in judge-style replays (28 Oct 14:05: 1,963-1,979 MHz); report cycles too
    ghz = 1.97
    results = {}
    for (st, sz), v in raw.items():
        if not v:
            continue
        first = [statistics.median(c[0] for c in launch) for launch in v]
        first_max = [max(c[0] for c in launch) for launch in v]
        last = [statistics.median(c[1] for c in launch) for launch in v]
        results[f"{st}|{sz[0]}x{sz[1]}x{sz[2]}"] = {
            "first_us": statistics.median(first) / ghz / 1e3, "first_max_us": statistics.median(first_max) / ghz / 1e3,
            "last_us": statistics.median(last) / ghz / 1e3, "first_cycles": statistics.median(first), "n": len(v)}
    cache.commit()
    return {"gpu": smi, "ghz": ghz, "reps": reps, "results": results}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=24)
    a = ap.parse_args(argv)
    t0 = time.time()
    with modal.enable_output(), app.run():
        res = run.remote(a.reps, int(time.time()))
    res["wall_s"] = round(time.time() - t0, 1)
    path = os.path.join(ROOT, "results", f"fdl_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump(res, open(path, "w"))
    print(f"\nGPU {res['gpu']}; us from the CTA's own start at {res['ghz']} GHz; median over launches of the median CTA "
          "[slowest CTA]: first data / thread 0's last data")
    for sz in SIZES:
        key = f"{sz[0]}x{sz[1]}x{sz[2]}"
        kb = sz[1] * sz[2] * 16 / 1024
        print(f"G {sz[0]:3d} x T {sz[1]:4d} x L {sz[2]:2d}  ({kb:.1f} KB a CTA, {sz[0] * kb / 1024:.2f} MB at once)")
        for st in STATES:
            v = res["results"].get(f"{st}|{key}")
            if v:
                print(f"     {st:9s} first {v['first_us']:5.2f} [{v['first_max_us']:5.2f}]  last {v['last_us']:5.2f}  (n {v['n']})")
    print(f"wrote {path} (wall {res['wall_s']:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1:])
