"""Build kernels/r12_round1.py: the round-1 winners of gemm and skinny merged onto r11_router.

    python3 kernels/build_r12.py

- lab/gemm/gm_r1.py is r11_router verbatim (its extensions under r11's own names, so a run that also lists r11_router
  shares those modules instead of loading a second copy) plus gemm's section: the wgmma + TMA kernel for pooler at
  65-128 tokens. It is copied whole, after its docstring.
- skinny's module (`okc_skinny_r1_v2`: proj_wide_k for pooler at 9-32 tokens, gemv1_k for unpooler at 1 token) is
  copied byte for byte from lab/skinny/sk_r1.py, then wrapped around gemm's run() and default() the way gm_r1 wraps r11.
Asserts that every copied part is identical to its source.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
R11 = os.path.join(HERE, "r11_router.py")
GM = os.path.join(HERE, "lab", "gemm", "gm_r1.py")
SK = os.path.join(HERE, "lab", "skinny", "sk_r1.py")
OUT = os.path.join(HERE, "r12_round1.py")

DOC = '''# okc: problem=muse_bf16_proj
"""r12 (round 1 merged): r11_router, plus the round-1 kernels of gemm and skinny on the shapes where each beat r11
in the same container (claim runs listing each file twice; lab/notebook/gemm.md 10:50, skinny.md 10:55 and 11:00).

- pooler at 65-128 tokens: gemm's `wg_kernel`, wgmma + TMA, k split over a cluster of 3 CTAs, partial sums pushed
  with st.async into the owner's idle stage buffers (pooler m128 21.6-21.8 us vs r11 26.2-26.6).
- pooler at 9-16 and 17-32 tokens: skinny's `proj_wide`, r10's mma.sync math on the packed W, 16 rows a block, each
  warp keeping two groups in flight, sums added in shared memory (m16 17.25 vs 17.9; m32 18.1-18.2 vs 21.4-21.6).
- unpooler at 1 token: skinny's `gemv1`, CUDA-core FP32 FMAs on the plain row-major W, 4 rows a block and all of
  k, no cross-block step (3.6-3.7 vs 4.1-4.2 us).
Every other shape runs r11_router's code and CONFIG. Below: lab/gemm/gm_r1.py after its docstring (r11_router
verbatim, extensions under r11's own names, then gemm's section), then skinny's module copied byte for byte from
lab/skinny/sk_r1.py. Built by kernels/build_r12.py.
"""
'''

SK_TAIL = '''

_gm_run = run
_gm_default = default
GM_CONFIG = dict(CONFIG)


def run(data, state, cfg):
    path = cfg["path"]
    if path in ("wide", "fma"):
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
__SK_BRANCHES__
    return _gm_run(data, state, cfg)


__SKINNY__CONFIG = {**GM_CONFIG, **SKINNY}


def default(m, layer):
    if layer != "router" and 8 < m <= 32:        # skinny: the scored shape with the same token tiles (16 or 32)
        near = 16 if m <= 16 else 32
        if (layer, near) in SKINNY:
            return SKINNY[(layer, near)]
    return _gm_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))
'''


def after_doc(src):
    """Everything after the file's first docstring."""
    p = src.index('"""')
    return src[src.index('"""', p + 3) + 3:]


def main():
    r11, gm, sk = (open(p).read() for p in (R11, GM, SK))

    gm_body = after_doc(gm)
    r11_body = after_doc(r11)
    assert gm_body.startswith(r11_body.rstrip("\n")), "gm_r1 must be r11_router verbatim after the docstring"

    i = sk.index("# ---- skinny's kernels\n")
    j = sk.index("\n", sk.index("_sk = load_inline(\"okc_skinny_r1_v2\""))
    j = sk.index("\n", j + 1)                    # the load_inline call's second line
    sk_module = sk[i:j + 1]
    assert sk_module.count("load_inline(") == 1 and "SK_CUDA = r\"\"\"" in sk_module

    k0 = sk.index('    if path == "wide":')
    k1 = sk.index('    if path == "cta":', k0)
    branches = "".join("    " + l + "\n" for l in sk[k0:k1].rstrip("\n").split("\n"))
    assert branches.count("return _sk.") == 2

    c0 = sk.index("SKINNY = {")
    c1 = sk.index("}\n", c0) + 2
    skinny_cfg = sk[c0:c1]

    tail = SK_TAIL.replace("__SK_BRANCHES__\n", branches).replace("__SKINNY__", skinny_cfg)
    out = DOC + gm_body.rstrip("\n") + "\n\n\n" + sk_module + tail
    compile(out, OUT, "exec")
    open(OUT, "w").write(out)
    print("wrote", OUT, len(out.splitlines()), "lines")


if __name__ == "__main__":
    main()
