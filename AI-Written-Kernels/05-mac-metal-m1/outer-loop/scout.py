#!/usr/bin/env python3
"""Scout step of the outer loop.
1) Fetch the outside sources into a scratch folder with curl (read only, never compiled or run).
2) Print the passages that matter for a batch-1 fp16 matvec so a person (or the model) can read
   them and write ideas into scout/IDEAS.jsonl: one JSON object per idea with
   id, source (URL), date, claim, applies (how it maps onto our kernel or engine), kind, status.
usage: python3 scout/scout.py SCRATCH_DIR
"""
import os, re, subprocess, sys
SRC = {
    "llama_mul_mv.metal": "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-metal/kernels/mul_mv.metal",
    "llama_device.cpp": "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-metal/ggml-metal-device.cpp",
    "mlx_gemv.h": "https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/backend/metal/kernels/gemv.h",
    "mlx_matmul.cpp": "https://raw.githubusercontent.com/ml-explore/mlx/main/mlx/backend/metal/matmul.cpp",
}
LOOK = {  # file -> regexes worth reading around
    "llama_mul_mv.metal": [r"void kernel_mul_mv_t_t_4_impl", r"static inline void helper_mv_reduce_and_write"],
    "llama_device.cpp": [r"case GGML_TYPE_F16:"],
    "mlx_gemv.h": [r"struct GEMVKernel", r"Adjust tail simdgroup"],
    "mlx_matmul.cpp": [r"bm = out_vector_len >= 4096 \? 8 : 4;"],
}
out = sys.argv[1] if len(sys.argv) > 1 else "/tmp/scout_src"
os.makedirs(out, exist_ok=True)
for name, url in SRC.items():
    p = os.path.join(out, name)
    subprocess.run(["curl", "-sSL", "-o", p, url], check=True)
    text = open(p, errors="replace").read()
    print(f"=== {name}  ({len(text)} bytes)  {url}")
    for rx in LOOK.get(name, []):
        m = re.search(rx, text)
        if m:
            start = text.rfind("\n", 0, m.start())
            print("\n".join(text[start:].splitlines()[:40]))
            print("...")
