"""Judge-style tests and timing for muse_bf16_proj on a Modal H200.

Follows TASK.md's "How a run is timed" as closely as the public text allows:
- every shape is captured as a CUDA graph and timed by replaying it;
- every timed replay starts with a cold L2 (a 1 GiB buffer is read just before it);
- our replays and SGLang's take turns on the same fresh inputs, the order swapped every repetition;
- a shape's speedup is the median of paired ratios (two repetitions, one of each order);
- a graph replay's fixed cost is measured and subtracted from both sides;
- a load's time is the sum of its shapes' times times their weights, and the problem's
  speedup is the geometric mean over loads of SGLang's load time over ours.
Every timed output is checked with reference.check_implementation, like the judge's.

    python3 harness/judge.py r00_starter r01_naive [--pairs 20] [--only m1] [--no-tests]

Writes results/<stamp>_<names>.json and prints a summary.
"""

import json
import math
import os
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMAGE = "lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a"

image = (
    modal.Image.from_registry(IMAGE)
    .env({"TORCH_EXTENSIONS_DIR": "/cache/torch_ext", "TRITON_CACHE_DIR": "/cache/triton",
          "TORCH_CUDA_ARCH_LIST": "9.0"})
    .add_local_dir(os.path.join(ROOT, "problem"), "/okc/problem")
    .add_local_dir(os.path.join(ROOT, "kernels"), "/okc/kernels")
    .add_local_python_source("judge")
)
app = modal.App("okc-bf16-proj", image=image)
cache = modal.Volume.from_name("okc-bf16-cache", create_if_missing=True)

TESTS = [  # TASK.md's nine tests: (m, layer, dist)
    (1, "qkv_gate", "normal"), (7, "pooler", "normal"), (33, "o", "normal"),
    (130, "unpooler", "normal"), (5, "unpooler", "normal"), (8, "router", "normal"),
    (9, "router", "outliers"), (512, "qkv_gate", "outliers"), (1000, "unpooler", "outliers"),
]
HW = {"hbm_bytes_per_s": 4.8e12, "bf16_dense_flops_per_s": 989e12}


@app.function(gpu="H200", timeout=3600, volumes={"/cache": cache})
def evaluate(names, pairs=20, only=None, tests=True, check_every=1, fixed=None):
    import importlib.util
    import statistics
    import subprocess
    import traceback

    import torch

    sys.path.insert(0, "/okc/problem")
    import reference

    bench = json.load(open("/okc/problem/benchmarks.json"))
    shapes = bench["benchmarks"]
    if only:
        shapes = [s for s in shapes if any(tok == f"m{s['m']}" or tok == s["layer"] for tok in only.split(","))]

    dev = torch.cuda.get_device_properties(0)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    gpu = {"name": dev.name, "sms": dev.multi_processor_count, "l2_mb": getattr(dev, "L2_cache_size", 0) / 2**20,
           "mem_gb": dev.total_memory / 2**30, "smi": smi, "torch": torch.__version__,
           "cuda": torch.version.cuda}
    print("GPU:", gpu, flush=True)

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

    def clone_weights():
        return {k: v.clone() for k, v in weights.items()}

    # The fixed cost of a graph replay: a graph holding one tiny kernel.
    tiny = torch.zeros(1, device="cuda")
    g0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0):
        tiny.add_(1)
    ts = []
    for _ in range(200):
        flush()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g0.replay(); b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000)
    measured_fixed_us = statistics.median(ts)
    fixed_us = measured_fixed_us if fixed is None else fixed
    print(f"fixed cost of a graph replay: measured {measured_fixed_us:.2f} us, subtracting {fixed_us:.2f}", flush=True)

    # The judge's own subtraction, measured per shape: 2 one - two, where one and two are graphs of one and two
    # tiny kernels replayed after a cold L2 (lab/notebook/measure.md, 28 Oct 10:40). Reported as speedup_judge.
    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        tiny.add_(1)
        tiny.add_(1)

    def cold_us(g):
        flush()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000

    t0 = time.time()
    base = load("/okc/problem/baseline.py", "okc_baseline")
    base_state = base.prepare(clone_weights())
    print(f"baseline ready in {time.time() - t0:.1f}s", flush=True)

    # One CUDA graph per shape for SGLang, reused for every candidate.
    def capture(fn, data, state):
        for _ in range(3):
            fn(data, state)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn(data, state)
        torch.cuda.synchronize()
        return g, out

    base_graphs = {}
    for s in shapes:
        data = reference.generate_input(s["m"], s["layer"], s["seed"])
        g, out = capture(base.kernel_fn, data, base_state)
        base_graphs[(s["m"], s["layer"])] = (g, out, data)

    results = []
    for name in names:
        res = {"name": name, "tests": [], "shapes": [], "error": None}
        results.append(res)
        try:
            t0 = time.time()
            mod = load(f"/okc/kernels/{name}.py", f"okc_cand_{name}")
            state = mod.prepare(clone_weights())
            torch.cuda.synchronize()
            res["prepare_s"] = time.time() - t0
            print(f"\n=== {name}: loaded and prepared in {res['prepare_s']:.1f}s", flush=True)
        except Exception:
            res["error"] = "load/prepare: " + traceback.format_exc()[-3000:]
            print(res["error"], flush=True)
            continue

        if tests:
            for i, (m, layer, dist) in enumerate(TESTS):
                try:
                    data = reference.generate_input(m, layer, 9000 + i, dist=dist)
                    out = mod.kernel_fn(data, state)
                    torch.cuda.synchronize()
                    ok, msg = reference.check_implementation(data, out, weights)
                except Exception:
                    ok, msg = False, traceback.format_exc()[-1500:]
                res["tests"].append({"m": m, "layer": layer, "dist": dist, "ok": bool(ok), "msg": msg})
                print(f"  test m {m:4d} {layer:9s} {dist:8s} {'PASS' if ok else 'FAIL'}  {msg[:160]}", flush=True)
            if not all(t["ok"] for t in res["tests"]):
                res["error"] = "tests failed"
                continue

        for s in shapes:
            key = (s["m"], s["layer"])
            g_b, out_b, data = base_graphs[key]
            try:
                g_c, out_c = capture(mod.kernel_fn, data, state)
            except Exception:
                res["error"] = f"capture {key}: " + traceback.format_exc()[-2000:]
                print(res["error"], flush=True)
                break
            # one untimed replay to size the number of pairs
            flush(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g_c.replay(); b.record(); b.synchronize()
            t_one = a.elapsed_time(b) * 1000
            n_pairs = pairs if t_one < 2000 else max(4, min(pairs, int(4e5 / t_one)))
            one_us = statistics.median([cold_us(g0) for _ in range(30)])
            two_us = statistics.median([cold_us(g2) for _ in range(30)])
            over_us = 2 * one_us - two_us
            tb, tc, checks_ok, check_msgs = [], [], 0, []
            for r in range(2 * n_pairs):
                fresh = reference.generate_input(s["m"], s["layer"], s["seed"] * 1000 + r)
                data["x"].copy_(fresh["x"])
                evs = {}
                for side in (("b", "c") if r % 2 == 0 else ("c", "b")):
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    flush()
                    e0.record(); (g_b if side == "b" else g_c).replay(); e1.record()
                    evs[side] = (e0, e1)
                torch.cuda.synchronize()
                tb.append(evs["b"][0].elapsed_time(evs["b"][1]) * 1000)
                tc.append(evs["c"][0].elapsed_time(evs["c"][1]) * 1000)
                if r % check_every == 0:
                    ok, msg = reference.check_implementation(fresh, out_c, weights)
                    checks_ok += int(ok)
                    if not ok:
                        check_msgs.append(msg)
            sb = [max(t - fixed_us, 0.05) for t in tb]
            sc = [max(t - fixed_us, 0.05) for t in tc]
            ratios = [(sb[2 * i] + sb[2 * i + 1]) / (sc[2 * i] + sc[2 * i + 1]) for i in range(n_pairs)]
            sp = statistics.median(ratios)
            boot = []
            import random
            rng = random.Random(0)
            for _ in range(400):
                boot.append(statistics.median([rng.choice(ratios) for _ in ratios]))
            boot.sort()
            sg = statistics.median(sb)
            jb = [max(t - over_us, 0.05) for t in tb]
            jc = [max(t - over_us, 0.05) for t in tc]
            spj = statistics.median([(jb[2 * i] + jb[2 * i + 1]) / (jc[2 * i] + jc[2 * i + 1]) for i in range(n_pairs)])
            sgj = statistics.median(jb)
            floor_us = reference.speed_of_light_ns(s["m"], s["layer"], HW) / 1000
            row = {**{k: s[k] for k in ("m", "layer", "load", "weight", "seed")}, "sglang_us": sg,
                   "ours_us": sg / sp, "speedup": sp, "ci": [boot[10], boot[-11]], "floor_us": floor_us,
                   "overhead_us": over_us, "one_us": one_us, "two_us": two_us, "speedup_judge": spj,
                   "sglang_us_judge": sgj, "ours_us_judge": sgj / spj,
                   "pairs": n_pairs, "raw_ours_median_us": statistics.median(tc),
                   "raw_sglang_median_us": statistics.median(tb), "raw_sglang_us": tb, "raw_ours_us": tc, "checks": f"{checks_ok}/{(2 * n_pairs + check_every - 1) // check_every}",
                   "check_fail": check_msgs[:2]}
            res["shapes"].append(row)
            print(f"  m {s['m']:3d} {s['layer']:9s} sglang {sg:8.2f}  ours {sg / sp:9.2f} us  x{sp:6.3f}"
                  f"  (judge-style x{spj:6.3f}, overhead {over_us:4.2f})  floor {floor_us:5.1f}  checks {row['checks']}",
                  flush=True)
            del g_c, out_c
            torch.cuda.empty_cache()

        if res["shapes"] and not res["error"]:
            loads = {}
            for row in res["shapes"]:
                L = loads.setdefault(row["load"], {"sglang_us": 0.0, "ours_us": 0.0})
                L["sglang_us"] += row["weight"] * row["sglang_us"]
                L["ours_us"] += row["weight"] * row["ours_us"]
            for L in loads.values():
                L["speedup"] = L["sglang_us"] / L["ours_us"]
            sp = math.exp(sum(math.log(L["speedup"]) for L in loads.values()) / len(loads))
            sg = math.exp(sum(math.log(L["sglang_us"]) for L in loads.values()) / len(loads))
            jl = {}
            for row in res["shapes"]:
                L = jl.setdefault(row["load"], [0.0, 0.0])
                L[0] += row["weight"] * row["sglang_us_judge"]
                L[1] += row["weight"] * row["ours_us_judge"]
            spj = math.exp(sum(math.log(b / c) for b, c in jl.values()) / len(jl))
            res.update({"loads": loads, "speedup": sp, "sglang_step_us": sg, "ours_step_us": sg / sp,
                        "speedup_judge": spj,
                        "all_checks_ok": all(r["checks"].split("/")[0] == r["checks"].split("/")[1] for r in res["shapes"])})
            print(f"  ==> {name}: speedup x{sp:.3f} (judge-style x{spj:.3f}), {sg / sp:.1f} us per decode step"
                  f" (SGLang {sg:.1f})", flush=True)
    cache.commit()
    return {"gpu": gpu, "fixed_us": fixed_us, "measured_fixed_us": measured_fixed_us, "pairs": pairs, "results": results}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--pairs", type=int, default=20)
    ap.add_argument("--only", default=None, help="comma list of m<M> or layer names")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--check-every", type=int, default=1)
    ap.add_argument("--fixed", type=float, default=4.4,
                    help="graph replay cost to subtract (4.4 us reproduces the judge's 4,830.8 us for SGLang)")
    a = ap.parse_args(argv)
    t0 = time.time()
    with modal.enable_output(), app.run():
        out = evaluate.remote(a.names, a.pairs, a.only, not a.no_tests, a.check_every, a.fixed)
    out["wall_s"] = time.time() - t0
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(ROOT, "results", f"{stamp}_{'+'.join(n.replace('/', '_') for n in a.names)[:80]}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\nwrote {path}  (wall {out['wall_s']:.0f}s)")
    for r in out["results"]:
        print(f"{r['name']:24s} {'x%.3f (judge-style x%.3f)' % (r['speedup'], r['speedup_judge']) if 'speedup' in r else r['error'][:200]}")


if __name__ == "__main__":
    main(sys.argv[1:])
