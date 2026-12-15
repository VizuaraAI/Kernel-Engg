"""Build kernels/r20_outer1.py = r19_1aaab07ea889_round5.py + the outer round's router section (14 Dec 2026).

Pure text assembly (no torch import): extracts TL4_CUDA from r19, rewrites it into an FP32-C-capable
cuBLASLt module (okc_outer_lt5_v1, namespace okc_outer5), and appends the outer section that races
the router's BF16 hi|lo pair through it in prepare(). Sources ported as text (see section docstring).
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "r19_1aaab07ea889_round5.py")
DST = os.path.join(HERE, "r20_outer1.py")

text = open(SRC).read()

# -- extract TL4_CUDA string body -------------------------------------------------------------
m = re.search(r'TL4_CUDA = r"""(.*?)"""\n_tl4 = load_inline', text, re.S)
assert m, "TL4_CUDA not found"
cuda = m.group(1)

# -- rewrite into okc_outer5 / tl5 with optional FP32 C ---------------------------------------
cuda = cuda.replace("okc_tile4", "okc_outer5")
cuda = cuda.replace("tl4_plan", "tl5_plan").replace("tl4_ws", "tl5_ws").replace("tl4_run", "tl5_run")
cuda = cuda.replace('TORCH_CHECK(plan >= 0 && plan < g_nplans, "tl4: bad plan")',
                    'TORCH_CHECK(plan >= 0 && plan < g_nplans, "tl5: bad plan")')
cuda = cuda.replace('"tl4: shapes"', '"tl5: shapes"').replace('"tl4: cublasLtMatmul status "', '"tl5: cublasLtMatmul status "')
old = "int64_t tl5_plan(int64_t order, int64_t m, int64_t n, int64_t k, int64_t algo, int64_t tile_id, int64_t stages,"
new = "int64_t tl5_plan(int64_t order, int64_t m, int64_t n, int64_t k, int64_t cfp32, int64_t algo, int64_t tile_id, int64_t stages,"
assert old in cuda
cuda = cuda.replace(old, new)
cuda = cuda.replace("struct Plan {", "struct Plan {\n    int cfp32;")
cuda = cuda.replace("p.order = (int)order;", "p.order = (int)order;\n    p.cfp32 = (int)cfp32;")
old = "if (g_api.layout_create(&p.C, CUDA_R_16BF, (uint64_t)n, (uint64_t)m, n) != CUBLAS_STATUS_SUCCESS) return -1005;"
new = ("if (g_api.layout_create(&p.C, cfp32 ? CUDA_R_32F : CUDA_R_16BF, (uint64_t)n, (uint64_t)m, n)"
       " != CUBLAS_STATUS_SUCCESS) return -1005;")
assert old in cuda
cuda = cuda.replace(old, new)
old = ("if (g_api.algo_init(g_h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,\n"
       "                        (int)algo, &p.algo) != CUBLAS_STATUS_SUCCESS) return -1006;")
new = ("if (g_api.algo_init(g_h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF,\n"
       "                        cfp32 ? CUDA_R_32F : CUDA_R_16BF, cfp32 ? CUDA_R_32F : CUDA_R_16BF,\n"
       "                        (int)algo, &p.algo) != CUBLAS_STATUS_SUCCESS) return -1006;")
assert old in cuda
cuda = cuda.replace(old, new)
old = "auto out = torch::empty({p.m, p.n}, x.options());"
new = "auto out = torch::empty({p.m, p.n}, x.options().dtype(p.cfp32 ? torch::kFloat : torch::kBFloat16));"
assert old in cuda
cuda = cuda.replace(old, new)
cuda += r"""
torch::Tensor tl5_acc(int64_t plan, torch::Tensor x, torch::Tensor w, torch::Tensor ws, torch::Tensor out) {
    using namespace okc_outer5;
    TORCH_CHECK(plan >= 0 && plan < g_nplans, "tl5: bad plan");
    Plan& p = g_plans[plan];
    TORCH_CHECK(x.size(0) == p.m && x.size(1) == p.k && x.is_contiguous() && w.is_contiguous(), "tl5: shapes");
    TORCH_CHECK(out.size(0) == p.m && out.size(1) == p.n && out.is_contiguous(), "tl5: out");
    float alpha = 1.f, beta = 1.f;
    cublasStatus_t st = g_api.matmul(g_h, p.op, &alpha, w.data_ptr(), p.A, x.data_ptr(), p.B, &beta, out.data_ptr(),
                                     p.C, out.data_ptr(), p.C, &p.algo, ws.data_ptr(), (size_t)ws.numel(),
                                     c10::cuda::getCurrentCUDAStream());
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "tl5: cublasLtMatmul status ", (int)st);
    return out;
}
"""

section = '''

# ==== OUTER round, 14 Dec 2026: the router as a BF16 hi|lo pair through cuBLASLt with one FP32 accumulator =====
# The contest closed 4 Nov and the top-100 sources and writeups are public. Ported here AS TEXT (our own code):
#  - vjeux/okc-2026 muse_bf16_proj.py: router = FP32 weights as a BF16 hi + lo pair with FP32 accumulation
#    ("HL" path), routes raced in prepare() with an L2 flush and a cuBLAS fallback on any selftest failure.
#  - georgxzh/muse-kernel-challenge: at m > 32 the router runs as ONE cuBLAS GEMM over the hi|lo weights with
#    FP32 accumulation ("the FP32 router was the biggest single win").
#  - shouryamaanjain/OpenKernelChallenge NOTES.md: pinned cuBLASLt configurations "also win with FP32 outputs"
#    on the router at T=128/256; pick among a few pinned configs at prepare time.
# Here: two cublasLtMatmul calls per router step (hi with beta=0 into an FP32 C, lo with beta=1 into the same C:
# both halves meet in one FP32 accumulator, and x is never copied or concatenated). The module is round 4's lt4
# wrapper with an FP32-C option (new name okc_outer_lt5_v1, namespace okc_outer5, per the lab's module rule).
# prepare() builds plans from a short pinned config list (both operand orders), checks each pair against
# F.linear in FP32 to 2e-5, races the survivors against the incumbent route under a 256 MiB L2 flush
# (24 reps, median, vjeux-style), and adopts only below a 3% margin. Any failure leaves r19's route running.

OUTER5_CPP = ("int64_t tl5_plan(int64_t order, int64_t m, int64_t n, int64_t k, int64_t cfp32, int64_t algo,"
              " int64_t tile, int64_t stages, int64_t splitk, int64_t red, int64_t swz, int64_t custom,"
              " int64_t inner, int64_t cluster);\\n"
              "int64_t tl5_ws(int64_t plan);\\n"
              "torch::Tensor tl5_run(int64_t plan, torch::Tensor x, torch::Tensor w, torch::Tensor ws);\\n"
              "torch::Tensor tl5_acc(int64_t plan, torch::Tensor x, torch::Tensor w, torch::Tensor ws, torch::Tensor out);")

OUTER5_CUDA = r"""__CUDA_BODY__"""

try:
    _lt5 = load_inline("okc_outer_lt5_v1", OUTER5_CPP, cuda_sources=OUTER5_CUDA,
                       functions=["tl5_plan", "tl5_ws", "tl5_run", "tl5_acc"],
                       extra_cuda_cflags=["-O3"], verbose=False)
except Exception as _e:
    print(f"outer5: module unavailable ({type(_e).__name__}: {str(_e)[:300]}); r19 routes kept", flush=True)
    _lt5 = None

_outer_prev_prepare = prepare
_outer_prev_run = run
_outer_prev_default = default
OUTER_PREV_CONFIG = dict(CONFIG)

# pinned cuBLASLt configs to race: [algo id, tile, stages, split-k, reduction, swizzle, custom, inner, cluster],
# seeded from round 4's lt4 winners plus split-k variants (the router's N=256 needs k-split to fill the GPU).
OUTER5_CFGS = [
    [66, 15, 35, 1, 0, 0, 0, 0, 0], [66, 18, 35, 1, 0, 0, 0, 0, 2], [66, 20, 35, 1, 0, 0, 4, 0, 5],
    [66, 21, 35, 1, 0, 0, 4, 0, 2], [66, 124, 35, 1, 0, 0, 0, 0, 2], [66, 16, 35, 1, 0, 0, 5, 0, 4],
    [66, 15, 35, 2, 1, 0, 0, 0, 0], [66, 15, 35, 4, 1, 0, 0, 0, 0], [66, 15, 35, 8, 1, 0, 0, 0, 0],
    [66, 18, 35, 2, 1, 0, 0, 0, 2], [66, 18, 35, 4, 1, 0, 0, 0, 2], [66, 16, 35, 6, 1, 0, 0, 0, 0],
    [66, 15, 35, 4, 4, 0, 0, 0, 0], [66, 15, 35, 8, 4, 0, 0, 0, 0], [66, 18, 35, 6, 4, 0, 0, 0, 2],
]
OUTER5_MS = (8, 16, 32, 128, 256)


def _outer5_pair(state, m, order, cfg):
    """Plans for the hi and lo gemms (same config); None when cuBLASLt rejects it here."""
    n, k = 256, 8192
    phi = int(_lt5.tl5_plan(order, m, n, k, 1, *[int(v) for v in cfg]))
    plo = int(_lt5.tl5_plan(order, m, n, k, 1, *[int(v) for v in cfg]))
    if phi < 0 or plo < 0:
        return None
    if _lt5.tl5_ws(phi) > state["lt5_ws"].numel() or _lt5.tl5_ws(plo) > state["lt5_ws"].numel():
        return None
    return phi, plo


def _outer5_route_fn(route, x, state):
    out = _lt5.tl5_run(route["hi"], x, route["whi"], state["lt5_ws"])
    _lt5.tl5_acc(route["lo"], x, route["wlo"], state["lt5_ws"], out)
    return out


def prepare(weights):
    w_router = weights.get("router")
    state = _outer_prev_prepare(weights)
    state["outer_route"] = {}
    if _lt5 is None or w_router is None or w_router.dtype != torch.float32:
        return state
    try:
        dev = w_router.device
        whi = w_router.to(torch.bfloat16).contiguous()                      # allowed: hi + lo pair, FP32 accumulation
        wlo = (w_router - whi.float()).to(torch.bfloat16).contiguous()
        wt = {0: (whi, wlo), 1: (whi.t().contiguous(), wlo.t().contiguous())}
        ws = state.get("tl4_ws")
        state["lt5_ws"] = ws if ws is not None else torch.empty(64 << 20, dtype=torch.uint8, device=dev)
        flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=dev).normal_()   # 256 MiB
        fsum = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(20261214)

        def timed(fn, reps=24):
            import statistics as _st
            ts = []
            for _ in range(reps):
                torch.sum(flush, dim=0, out=fsum)
                a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
                a.record(); fn(); b.record(); b.synchronize()
                ts.append(a.elapsed_time(b) * 1000)
            return _st.median(ts)

        for m in OUTER5_MS:
            x = torch.randn((m, 8192), generator=gen, device=dev).to(torch.bfloat16)
            data = {"x": x, "config": {"m": m, "n": 256, "k": 8192, "layer": "router"}}
            prev_cfg = OUTER_PREV_CONFIG.get(("router", m)) or _outer_prev_default(m, "router")
            ref = torch.nn.functional.linear(x.float(), w_router)
            t_inc = timed(lambda: _outer_prev_run(data, state, prev_cfg))
            best = None
            for order in (0, 1):
                for cfg in OUTER5_CFGS:
                    pair = _outer5_pair(state, m, order, cfg)
                    if pair is None:
                        continue
                    route = {"hi": pair[0], "lo": pair[1], "whi": wt[order][0], "wlo": wt[order][1]}
                    try:
                        out = _outer5_route_fn(route, x, state)
                        err = float((out - ref).norm() / ref.norm())
                        if err > 2e-5:
                            continue
                        t = timed(lambda: _outer5_route_fn(route, x, state), reps=8)
                        if best is None or t < best[0]:
                            best = (t, route, order, cfg)
                    except Exception:
                        continue
            if best is not None:
                t2 = timed(lambda: _outer5_route_fn(best[1], x, state))      # settle the winner at full reps
                tbest = min(best[0], t2)
                if tbest < 0.97 * t_inc:
                    state["outer_route"][("router", m)] = best[1]
                    print(f"outer5: router m{m} incumbent {t_inc:.2f} us -> lt5 order {best[2]} cfg {best[3]}"
                          f" {tbest:.2f} us ADOPT", flush=True)
                else:
                    print(f"outer5: router m{m} incumbent {t_inc:.2f} us, best lt5 {tbest:.2f} us; kept", flush=True)
            else:
                print(f"outer5: router m{m} no valid lt5 pair; kept", flush=True)
        if state["outer_route"]:
            keep = set()
            for r in state["outer_route"].values():
                keep.add(id(r["whi"])); keep.add(id(r["wlo"]))
        del flush, fsum
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception as _e:
        print(f"outer5: race failed ({type(_e).__name__}: {str(_e)[:300]}); r19 routes kept", flush=True)
        state["outer_route"] = {}
    return state


def run(data, state, cfg):
    if isinstance(cfg, dict) and cfg.get("path") == "rlt":
        r = state.get("outer_route", {}).get((data["config"]["layer"], data["x"].shape[0]))
        if r is not None and data["x"].is_contiguous() and data["x"].data_ptr() % 16 == 0:
            return _outer5_route_fn(r, data["x"], state)
        m, layer = data["x"].shape[0], data["config"]["layer"]
        cfg = OUTER_PREV_CONFIG.get((layer, m)) or _outer_prev_default(m, layer)
    return _outer_prev_run(data, state, cfg)


def default(m, layer):
    return _outer_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    r = state.get("outer_route", {}).get((layer, m))
    if r is not None:
        x = data["x"]
        if x.is_contiguous() and x.data_ptr() % 16 == 0:
            return _outer5_route_fn(r, x, state)
    return _outer_prev_run(data, state, OUTER_PREV_CONFIG.get((layer, m)) or _outer_prev_default(m, layer))
'''

section = section.replace("__CUDA_BODY__", cuda)
open(DST, "w").write(text + section)
print(f"wrote {DST} ({os.path.getsize(DST)} bytes)")
