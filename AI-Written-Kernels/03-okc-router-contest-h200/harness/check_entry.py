"""Correctness sweep for an entry file before it goes to the real judge (coordinator's tool).

Runs the judge's nine tests, every scored shape with outlier inputs, and token counts next to every kernel boundary
(the final review "reruns nearby shapes") through the file's kernel_fn, eagerly and inside a CUDA graph, and checks
each output with reference.check_implementation. Prints the config each case dispatched to. A kernel that does
not finish within 20 s ends the container.

    MODAL_PROFILE=rajatdandekar python3 harness/check_entry.py r12_round1
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from judge import TESTS, app, cache  # noqa: E402

import modal  # noqa: E402

LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
SCORED_M = (1, 8, 16, 32, 128, 256)
NEARBY_M = (2, 3, 7, 9, 12, 15, 17, 24, 31, 33, 48, 64, 65, 96, 127, 129, 192, 255, 257)


@app.function(gpu="H200", timeout=1800, volumes={"/cache": cache})
def check(name):
    import importlib.util
    import traceback

    import torch

    sys.path.insert(0, "/okc/problem")
    import reference

    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    spec = importlib.util.spec_from_file_location("okc_entry", f"/okc/kernels/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    t0 = time.time()
    spec.loader.exec_module(mod)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    print(f"{name} loaded and prepared in {time.time() - t0:.1f}s", flush=True)

    def guarded(fn, secs=20.0):
        out = fn()
        ev = torch.cuda.Event()
        ev.record()
        t = time.time()
        while not ev.query():
            if time.time() - t > secs:
                print("kernel did not finish in 20 s: ending the container", flush=True)
                os._exit(3)
            time.sleep(0.001)
        return out

    cases = [(m, l, d, "test") for (m, l, d) in TESTS]
    cases += [(m, l, "outliers", "scored") for m in SCORED_M for l in LAYERS]
    cases += [(m, l, "normal", "nearby") for m in NEARBY_M for l in LAYERS]
    rows = []
    for i, (m, layer, dist, kind) in enumerate(cases):
        cfg = mod.CONFIG.get((layer, m)) or mod.default(m, layer)
        row = {"m": m, "layer": layer, "dist": dist, "kind": kind, "cfg": cfg}
        try:
            data = reference.generate_input(m, layer, 7000 + i, dist=dist)
            out = guarded(lambda: mod.kernel_fn(data, state))
            ok, msg = reference.check_implementation(data, out, weights)
            if ok:                               # the same call captured in a CUDA graph, on fresh values of x
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out_g = mod.kernel_fn(data, state)
                data["x"].copy_(reference.generate_input(m, layer, 8000 + i, dist=dist)["x"])
                guarded(lambda: g.replay())
                ok, msg = reference.check_implementation(data, out_g, weights)
                msg = "graph: " + msg
                del g
        except Exception:
            ok, msg = False, traceback.format_exc()[-800:]
        row.update({"ok": bool(ok), "msg": str(msg)[:300]})
        rows.append(row)
        print(f"{'PASS' if ok else 'FAIL'} {kind:6s} m {m:4d} {layer:9s} {dist:8s} {str(cfg):70s} {str(msg)[:120]}",
              flush=True)
    cache.commit()
    return {"name": name, "rows": rows, "passed": sum(r["ok"] for r in rows), "total": len(rows)}


def main(argv):
    name = argv[0]
    with modal.enable_output(), app.run():
        out = check.remote(name)
    path = os.path.join(ROOT, "results", f"check_{time.strftime('%Y%m%d_%H%M%S')}_{name.replace('/', '_')}.json")
    json.dump(out, open(path, "w"), indent=1)
    print(f"\n{out['passed']}/{out['total']} pass; wrote {path}")
    for r in out["rows"]:
        if not r["ok"]:
            print("FAIL", r["kind"], r["m"], r["layer"], r["dist"], r["cfg"], r["msg"][:300])


if __name__ == "__main__":
    main(sys.argv[1:])
