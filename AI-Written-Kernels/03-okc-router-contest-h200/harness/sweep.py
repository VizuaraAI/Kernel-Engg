"""Chapter 5's kernel 7 on this problem: try every size a kernel exposes, on every scored shape.

The kernel file must define `CONFIGS` (a list of dicts) and `run(data, state, cfg)`. Each config is
timed the judge's way (CUDA graph replay, cold L2) against SGLang on the same shapes, and checked.

    python3 harness/sweep.py r07_tuned [--only m1,m16] [--pairs 8]

Writes results/sweep_<stamp>_<name>.json: for every shape, every config's time and speedup.
"""

import json
import os
import sys
import time

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from judge import app, cache, ROOT  # noqa: E402


@app.function(gpu="H200", timeout=3600, volumes={"/cache": cache})
def sweep(name, pairs=8, only=None):
    import importlib.util
    import statistics

    import torch

    sys.path.insert(0, "/okc/problem")
    import reference

    shapes = json.load(open("/okc/problem/benchmarks.json"))["benchmarks"]
    if only:
        shapes = [s for s in shapes if any(tok == f"m{s['m']}" or tok == s["layer"] for tok in only.split(","))]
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

    def capture(fn):
        for _ in range(3):
            fn()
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

    tiny = torch.zeros(1, device="cuda")
    g0 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g0):
        tiny.add_(1)
    fixed = statistics.median(replay_us(g0) for _ in range(200))

    base = load("/okc/problem/baseline.py", "okc_baseline")
    bstate = base.prepare({k: v.clone() for k, v in weights.items()})
    mod = load(f"/okc/kernels/{name}.py", f"okc_sweep_{name}")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})

    out_rows = []
    for s in shapes:
        data = reference.generate_input(s["m"], s["layer"], s["seed"])
        gb, _ = capture(lambda: base.kernel_fn(data, bstate))
        cfgs = mod.configs_for(s["m"], s["layer"]) if hasattr(mod, "configs_for") else mod.CONFIGS
        row = {**s, "configs": []}
        for cfg in cfgs:
            try:
                gc, oc = capture(lambda: mod.run(data, state, cfg))
                gc.replay()                      # capture records the kernels; a replay runs them
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, oc, weights)
                tb, tc = [], []
                for r in range(2 * pairs):
                    for side in (("b", "c") if r % 2 == 0 else ("c", "b")):
                        (tb if side == "b" else tc).append(replay_us(gb if side == "b" else gc))
                sb = [max(t - fixed, 0.05) for t in tb]
                sc = [max(t - fixed, 0.05) for t in tc]
                ratios = [(sb[2 * i] + sb[2 * i + 1]) / (sc[2 * i] + sc[2 * i + 1]) for i in range(pairs)]
                sp = statistics.median(ratios)
                sg = statistics.median(sb)
                if not ok and sum(1 for c in row["configs"] if not c["ok"]) == 0:
                    print("  check failed:", cfg, msg[:300], flush=True)
                row["configs"].append({"cfg": cfg, "ok": bool(ok), "msg": msg[:120], "sglang_us": sg,
                                       "ours_us": sg / sp, "speedup": sp})
                del gc, oc
            except Exception as e:  # a config that does not fit (registers, shared memory) is skipped
                import traceback
                row["configs"].append({"cfg": cfg, "ok": False, "msg": traceback.format_exc()[-600:]})
                if sum(1 for c in row["configs"] if not c["ok"]) <= 1:
                    print("  config failed:", cfg, traceback.format_exc()[-1200:], flush=True)
        good = [c for c in row["configs"] if c["ok"]]
        best = max(good, key=lambda c: c["speedup"]) if good else None
        row["best"] = best
        out_rows.append(row)
        if len(row["configs"]) <= 6:                # few configs: show them all
            for c in row["configs"]:
                print(f"    {str(c['cfg']):60s} " + (f"x{c['speedup']:.3f} ({c['ours_us']:.2f} us vs {c['sglang_us']:.2f})" if c.get("ok") else "FAILED " + c["msg"][-160:].replace(chr(10), " ")), flush=True)
        print(f"m {s['m']:3d} {s['layer']:9s} best {best['cfg'] if best else None} "
              f"x{best['speedup'] if best else 0:.3f} ({best['ours_us'] if best else 0:.2f} us vs "
              f"{best['sglang_us'] if best else 0:.2f})", flush=True)
        del gb
        torch.cuda.empty_cache()
    cache.commit()
    return {"name": name, "fixed_us": fixed, "rows": out_rows}


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    with modal.enable_output(), app.run():
        out = sweep.remote(a.name, a.pairs, a.only)
    path = os.path.join(ROOT, "results", f"sweep_{time.strftime('%Y%m%d_%H%M%S')}_{a.name.replace('/', '_')}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1:])
