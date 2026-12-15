"""gemm lab tool: bench.py with its own Modal image that mounts only problem/ and the one candidate file, so another
researcher editing files under kernels/ while Modal packages the mount cannot kill the launch ("modified during build
process"). Same image, compile cache and timing code as bench.py (the candidate must be self-contained, as gm_r2 is).

    MODAL_PROFILE=rajatdandekar python3 kernels/lab/gemm/bench2.py lab/gemm/gm_r2 [--only m128,pooler] [--pairs 8]
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from judge import IMAGE, TESTS  # noqa: E402

import modal  # noqa: E402

_NAME = next((a for a in sys.argv[1:] if not a.startswith("-")), "lab/gemm/gm_r2")
image = (
    modal.Image.from_registry(IMAGE)
    .env({"TORCH_EXTENSIONS_DIR": "/cache/torch_ext", "TRITON_CACHE_DIR": "/cache/triton",
          "TORCH_CUDA_ARCH_LIST": "9.0"})
    .add_local_dir(os.path.join(ROOT, "problem"), "/okc/problem")
    .add_local_file(os.path.join(ROOT, "kernels", _NAME + ".py"), f"/okc/kernels/{_NAME}.py")
    .add_local_python_source("judge")
)
app = modal.App("okc-bf16-proj-gemm-bench2", image=image)
cache = modal.Volume.from_name("okc-bf16-cache", create_if_missing=True)

MINE = [(m, l) for m in (128, 256) for l in ("qkv_gate", "o", "pooler", "unpooler")]
NEARBY = [(120, "pooler"), (136, "qkv_gate"), (250, "unpooler"), (257, "o"), (200, "o"), (65, "pooler")]


@app.function(gpu="H200", timeout=1800, volumes={"/cache": cache})
def bench(name, pairs=8, only=None, which="all", tests=False, verbose=False, clusters=False, time_wrong=False,
          probe=False):
    import importlib.util
    import statistics
    import traceback

    import torch

    os.environ["OKC_GEMM_VERBOSE"] = "1" if verbose else "0"
    os.environ["OKC_GEMM_PROBE"] = "1" if probe else "0"
    sys.path.insert(0, "/okc/problem")
    import reference

    bench_rows = json.load(open("/okc/problem/benchmarks.json"))["benchmarks"]
    seeds = {(s["m"], s["layer"]): s["seed"] for s in bench_rows}
    pool = MINE + ([(128, "router"), (256, "router")] if only and "router" in only.split(",") else [])
    shapes = [s for s in pool if not only or any(t == f"m{s[0]}" or t == s[1] for t in only.split(","))]
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    flush_buf = torch.empty(2**30 // 2, dtype=torch.bfloat16, device="cuda").normal_()
    flush_out = torch.empty((), dtype=torch.float32, device="cuda")

    def flush():
        torch.sum(flush_buf, dim=0, dtype=torch.float32, out=flush_out)

    def load(path, modname):
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def guarded(fn, secs=20.0):
        out = fn()
        ev = torch.cuda.Event()
        ev.record()
        t0 = time.time()
        while not ev.query():
            if time.time() - t0 > secs:
                print("HANG: kernel did not finish in", secs, "s; exiting", flush=True)
                os._exit(3)
            time.sleep(0.002)
        return out

    def capture(fn):
        for _ in range(3):
            guarded(fn)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn()
        torch.cuda.synchronize()
        return g, out

    def replay_us(g):
        flush()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        return a.elapsed_time(b) * 1000

    t0 = time.time()
    base = load("/okc/problem/baseline.py", "okc_baseline")
    bstate = base.prepare({k: v.clone() for k, v in weights.items()})
    try:
        mod = load(f"/okc/kernels/{name}.py", "okc_gemm_cand")
    except Exception:
        print("LOAD FAILED\n" + traceback.format_exc()[-6000:], flush=True)
        cache.commit()
        return {"error": "load"}
    print(f"compiled/loaded in {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"prepared in {time.time() - t0:.1f}s", flush=True)
    cache.commit()

    if clusters and hasattr(mod, "_wg"):
        for n in (2304, 4096, 8192):
            for sp in (2, 3, 4, 6, 7, 8):
                for nt, st in ((128, 6), (256, 4)):
                    try:
                        c = mod._wg.wg_max_clusters(n, sp, nt, st)
                        print(f"  max active clusters: N {n} split {sp} nt {nt} stages {st}: {c} (needs {n // 128})", flush=True)
                    except Exception as e:
                        print(f"  max clusters N {n} split {sp} nt {nt}: error {str(e)[:200]}", flush=True)

    rows = []
    for m, layer in shapes:
        data = reference.generate_input(m, layer, seeds[(m, layer)])
        gb, _ = capture(lambda: base.kernel_fn(data, bstate))
        cfgs = mod.configs_for(m, layer) if which == "all" else [mod.CONFIG.get((layer, m)) or mod.default(m, layer)]
        for cfg in cfgs:
            row = {"m": m, "layer": layer, "cfg": cfg}
            try:
                out = guarded(lambda: mod.run(data, state, cfg))
                ok, msg = reference.check_implementation(data, out, weights)
                ref = reference.ref_kernel(data, weights).float()
                err = (out.float() - ref).abs()
                row.update({"ok": bool(ok), "msg": msg[:200], "max_abs": float(err.max())})
                if not ok:
                    bad = (err > 0.05 * ref.abs().max()).nonzero()
                    row["bad_sample"] = bad[:8].tolist()
                    row["bad_count"] = int(bad.shape[0])
                    print(f"m {m:3d} {layer:9s} {str(cfg):80s} WRONG {msg[:150]} bad {row['bad_count']} e.g. {row['bad_sample']}",
                          flush=True)
                    if not time_wrong:
                        rows.append(row)
                        continue
                gc, oc = capture(lambda: mod.run(data, state, cfg))
                tb, tc = [], []
                for r in range(2 * pairs):
                    fresh = reference.generate_input(m, layer, seeds[(m, layer)] * 1000 + r)
                    data["x"].copy_(fresh["x"])
                    for side in (("b", "c") if r % 2 == 0 else ("c", "b")):
                        (tb if side == "b" else tc).append(replay_us(gb if side == "b" else gc))
                ok2, msg2 = reference.check_implementation(data, oc, weights)
                sb = [max(t - 4.4, 0.05) for t in tb]
                sc = [max(t - 4.4, 0.05) for t in tc]
                ratios = [(sb[2 * i] + sb[2 * i + 1]) / (sc[2 * i] + sc[2 * i + 1]) for i in range(pairs)]
                sp = statistics.median(ratios)
                sg = statistics.median(sb)
                floor = reference.speed_of_light_ns(m, layer, {"hbm_bytes_per_s": 4.8e12, "bf16_dense_flops_per_s": 989e12}) / 1000
                row.update({"ok": bool(ok and ok2), "sglang_us": sg, "ours_us": sg / sp, "speedup": sp, "floor_us": floor,
                            "raw_ours_med": statistics.median(tc), "raw_sglang_med": statistics.median(tb)})
                print(f"m {m:3d} {layer:9s} {str(cfg):80s} {'ok ' if ok and ok2 else 'BAD'} sglang {sg:6.2f} ours {sg / sp:6.2f} us"
                      f"  x{sp:5.3f}  floor {floor:5.1f} ({floor / (sg / sp):4.2f} of floor speed)", flush=True)
                del gc, oc
                if hasattr(mod, "phases"):
                    ph = mod.phases(data, state, cfg, flush)
                    if ph:
                        row["phases"] = ph
                        print("        phases (us from first CTA start; min/median/max over CTAs): "
                              + "  ".join(f"{k} {v[0]}/{v[1]}/{v[2]}" for k, v in ph.items()), flush=True)
            except Exception:
                row.update({"ok": False, "msg": traceback.format_exc()[-1500:]})
                print(f"m {m:3d} {layer:9s} {str(cfg):80s} FAILED {traceback.format_exc()[-600:]}", flush=True)
            rows.append(row)
        del gb
        torch.cuda.empty_cache()

    test_rows = []
    if tests:
        cases = [(m, l, d) for (m, l, d) in TESTS] + [(m, l, "normal") for (m, l) in NEARBY] + \
                [(m, l, "outliers") for (m, l) in MINE]
        for i, (m, layer, dist) in enumerate(cases):
            try:
                data = reference.generate_input(m, layer, 9000 + i, dist=dist)
                out = guarded(lambda: mod.kernel_fn(data, state))
                ok, msg = reference.check_implementation(data, out, weights)
            except Exception:
                ok, msg = False, traceback.format_exc()[-800:]
            test_rows.append({"m": m, "layer": layer, "dist": dist, "ok": bool(ok), "msg": msg[:300]})
            print(f"  test m {m:4d} {layer:9s} {dist:8s} {'PASS' if ok else 'FAIL'}  {msg[:150]}", flush=True)
    cache.commit()
    return {"name": name, "rows": rows, "tests": test_rows}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--only", default=None)
    ap.add_argument("--configs", default="all", choices=["all", "entry"])
    ap.add_argument("--tests", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--clusters", action="store_true")
    ap.add_argument("--time-wrong", action="store_true", help="time configs whose output fails the check (probes)")
    ap.add_argument("--probe", action="store_true", help="offer the candidate's phase probes (OKC_GEMM_PROBE=1)")
    a = ap.parse_args(argv)
    with modal.enable_output(), app.run():
        out = bench.remote(a.name, a.pairs, a.only, a.configs, a.tests, a.verbose, a.clusters, a.time_wrong, a.probe)
    path = os.path.join(ROOT, "results", f"gemm_bench_{time.strftime('%Y%m%d_%H%M%S')}_{a.name.replace('/', '_')}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1:])
