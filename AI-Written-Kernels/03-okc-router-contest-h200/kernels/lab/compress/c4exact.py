"""compress round 4: exhaustive one-hot exactness test of a file's routed 9-16 token shapes (escape columns included).

    MODAL_PROFILE=rajatdandekar python3 kernels/lab/compress/c4exact.py lab/compress/c_r4 [--m 16,9] [--control]

--control zeroes every patch slot / patch word in the prepared state first (the escapes then decode wrong), so the test
must report differing columns: the check that the test can see a dropped escape term. --table runs it on table-heavy
copies of the weights instead (table_heavy(): zeros past the patch slots, two-entry corrections, subnormals; t2 also
overflows the 11-bit slots and the 12-bit table cap, which must fall back).

The judge's tolerance passes a kernel that drops every escape term (skinny, 29 Oct), so a claim on a compressed path
needs an exactness test of its own. Here every column k of each routed layer is driven by a one-hot input row (x[t, k]
= +-2^(3..7), all other entries 0): the output row is then W[:, k] * 2^p exactly in BF16, for the kernel as for the
reference, so torch.equal over the whole output checks every decoded weight of the layer (in-window, patched and
FP32-table escapes alike), 16 columns a call at m 16 (and a random 1,024 columns at the other m). Both the reference
weights and held-out seed 2026, each prepared from scratch. Mounts only problem/ and the named file.
Writes results/c4exact_<stamp>_<name>.json.
"""

import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "harness"))
from judge import IMAGE  # noqa: E402

import modal  # noqa: E402

_NAME = next((a for a in sys.argv[1:] if not a.startswith("-")), "lab/compress/c_r4")
image = (
    modal.Image.from_registry(IMAGE)
    .env({"TORCH_EXTENSIONS_DIR": "/cache/torch_ext", "TRITON_CACHE_DIR": "/cache/triton",
          "TORCH_CUDA_ARCH_LIST": "9.0"})
    .add_local_dir(os.path.join(ROOT, "problem"), "/okc/problem")
    .add_local_file(os.path.join(ROOT, "kernels", _NAME + ".py"), f"/okc/kernels/{_NAME}.py")
    .add_local_python_source("judge")
)
app = modal.App("okc-bf16-proj-compress-c4exact", image=image)
cache = modal.Volume.from_name("okc-bf16-cache", create_if_missing=True)


def table_heavy(W, layers, kind):
    """Copies of the routed layers with escapes that go to the FP32 tables. In every 8th 16-row block: group 0 gets 4
    zeros (12-bit: 2 past the 2 patch words), group 1 three tiny normals 2^-60 times the layer's scale (12-bit: one past
    the words, a two-entry correction; 11-bit: below the patch codes, table), group 2 one BF16 subnormal (2^-133: no
    format patches it; two entries). kind "t2" adds 22 zeros to group 3 (11-bit: past its 32 slots; 12-bit: over the
    table cap of 16, so the layer must fall back to r17's path and still be exact)."""
    import torch
    out = dict(W)
    for name in layers:
        w = W[name].float().clone()
        N, K = w.shape
        sc = float(w.std())
        for b in range(0, N // 16, 8):
            r0 = 16 * b
            for i in range(4):                                  # group 0: zeros
                w[r0 + (3 * i) % 16, (7 * i + 5) % 64] = 0.0
            for i in range(3):                                  # group 1: tiny normals
                w[r0 + (5 * i + 1) % 16, 64 + (11 * i + 3) % 64] = (-1) ** i * sc * 2.0 ** -60
            w[r0 + 9, 128 + 17] = 2.0 ** -133                   # group 2: a subnormal
            if kind == "t2":
                for i in range(22):                             # group 3: zeros past the 11-bit slots
                    w[r0 + i % 16, 192 + (13 * i + 2) % 64] = 0.0
        out[name] = w.to(torch.bfloat16)
    return out


def split_sets(tag, reference):
    """The review's split-escape weight sets (copied from the coordinator's scratchpad verify2/exact_sweep/exact_sweep.py,
    sets splitsparse / splitdense): weights far below the window (x 2^-34 / 2^-31: two-entry escapes, split > 0),
    exact zeros and -0.0; splitdense adds 8 such and 8 one-entry escapes (x 2^-12) in 3 row blocks a layer."""
    import torch
    dev = "cuda"
    W = reference.generate_weights(31 if tag == "splitsparse" else 37)
    g = torch.Generator(device=dev).manual_seed(3131 if tag == "splitsparse" else 3737)
    out = {}
    for name, w in W.items():
        if name == "router":
            out[name] = w
            continue
        wf = w.float()
        u = torch.rand(w.shape, generator=g, device=dev)
        wf = torch.where(u < 2e-6, wf * 2.0 ** -34, wf)
        wf = torch.where((u >= 2e-6) & (u < 4e-6), wf * 2.0 ** -31, wf)
        wf = torch.where((u >= 4e-6) & (u < 6e-6), torch.zeros_like(wf), wf)
        wf = torch.where((u >= 6e-6) & (u < 8e-6), torch.full_like(wf, -0.0), wf)
        if tag == "splitdense":
            N, K = w.shape
            nbk = N // 16
            for blk in (0, nbk // 2, nbk - 1):
                r = blk * 16 + torch.randint(16, (16,), generator=g, device=dev)
                c = torch.randperm(K, generator=g, device=dev)[:16]
                wf[r[:8], c[:8]] *= 2.0 ** -34
                wf[r[8:], c[8:]] *= 2.0 ** -12
        out[name] = wf.to(torch.bfloat16)
    return out


@app.function(gpu="H200", timeout=1800, volumes={"/cache": cache})
def exact(name, ms, control=False, table=False, extra=None, split=False):
    import importlib.util

    import torch

    sys.path.insert(0, "/okc/problem")
    import reference

    t0 = time.time()
    spec = importlib.util.spec_from_file_location("okc_c4_exact", f"/okc/kernels/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    print(f"loaded {name} in {time.time() - t0:.0f} s", flush=True)
    cache.commit()
    routes = list(getattr(mod, "C4", {})) + list(getattr(mod, "C12P", {})) + list(getattr(mod, "C4E", {}))
    if extra:                                    # --routes layer:m,... (another file's routed shapes)
        routes += [(r.split(":")[0], int(r.split(":")[1])) for r in extra.split(",")]
    routed = sorted({layer for (layer, m) in routes})
    route_ms = {layer: sorted({m for (l2, m) in routes if l2 == layer}) for layer in routed}
    res = {"name": name, "rows": [], "formats": []}
    sets = [("reference weights", reference.WEIGHTS_SEED, None), ("held-out seed 2026", 2026, None)]
    if table:
        sets = [("table-heavy t1", reference.WEIGHTS_SEED, "t1"), ("table-heavy t2", reference.WEIGHTS_SEED, "t2"),
                ("table-heavy t1, seed 2026", 2026, "t1")]
    if split:
        sets = [("splitsparse", None, "splitsparse"), ("splitdense", None, "splitdense")]
    for wtag, wseed, kind in sets:
        if kind in ("splitsparse", "splitdense"):
            W = split_sets(kind, reference)
        else:
            W = reference.generate_weights(wseed)
            if kind:
                W = table_heavy(W, routed, kind)
        state = mod.prepare({k: v.clone() for k, v in W.items()})
        torch.cuda.synchronize()
        for layer in routed:                     # which format each routed layer took, and its tables
            sk = (state.get("skc_info") or {}).get(layer) or {}
            print(f"{wtag:26s} {layer:9s} r17 12-bit planes: escapes {sk.get('escapes')} split {sk.get('split')} "
                  f"{sk.get('why', '')}", flush=True)
            res["formats"].append({"weights": wtag, "layer": layer, "format": "skc (r17 12-bit)", "escapes": sk.get("escapes"),
                                   "split": sk.get("split"), "why": sk.get("why")})
            for key in ("c4_info", "c12p_info"):
                info = state.get(key, {}).get(layer)
                if info is not None:
                    keep = {k: info.get(k) for k in ("C", "escapes", "patched", "table", "split", "table_max_block",
                                                     "groups_with_patch", "why", "bits_per_weight")}
                    ok = state.get(key[:-5], {}).get(layer) is not None
                    res["formats"].append({"weights": wtag, "layer": layer, "format": key[:-5], "used": ok, **keep})
                    print(f"{wtag:26s} {layer:9s} {key[:-5]:5s} {'compressed' if ok else 'FALLBACK'} {keep}", flush=True)
        if control:                              # negative control: drop every patch (11-bit slots / 12-bit words)
            for layer in routed:
                if state.get("c4", {}).get(layer) is not None:
                    state["c4"][layer][2].zero_()
                if state.get("c12p", {}).get(layer) is not None:
                    state["c12p"][layer][1].zero_()
                if any(l2 == layer for (l2, _) in getattr(mod, "C4E", {})) and state.get("skc", {}).get(layer) is not None:
                    state["skc"][layer][1][:, 0] = 0      # the 12-bit FP32 tables' counts: the escape warp sees none
            print("CONTROL: every patch slot / patch word zeroed; the test must report differing columns", flush=True)
        for layer in routed:
            lms = sorted({m2 for m in route_ms[layer] for m2 in (ms if m <= 16 else [32, 17])})
            for m in lms:
                data = reference.generate_input(m, layer, 1234 + m)
                K = data["x"].shape[1]
                cfg = mod.CONFIG.get((layer, m)) or mod.default(m, layer)
                g = torch.Generator(device="cpu").manual_seed(m)
                cols = torch.arange(K) if m in (16, 32) else torch.randperm(K, generator=g)[:1024].sort().values
                bad_cols, calls, t1 = [], 0, time.time()
                for s in range(0, cols.numel(), m):
                    chunk = cols[s:s + m]
                    x = torch.zeros(m, K, dtype=torch.bfloat16, device="cuda")
                    t = torch.arange(chunk.numel())
                    vals = ((-1.0) ** t) * (2.0 ** (3 + t % 5))
                    x[t.cuda(), chunk.cuda()] = vals.to(torch.bfloat16).cuda()
                    data["x"] = x
                    out = mod.kernel_fn(data, state)
                    ref = reference.ref_kernel(data, W)
                    calls += 1
                    if not torch.equal(out[:chunk.numel()], ref[:chunk.numel()]):
                        diff = (out[:chunk.numel()] != ref[:chunk.numel()]).any(1).nonzero().flatten().tolist()
                        bad_cols += [int(chunk[i]) for i in diff]
                torch.cuda.synchronize()
                row = {"weights": wtag, "layer": layer, "m": m, "cfg": cfg, "columns": int(cols.numel()), "calls": calls,
                       "bad_columns": bad_cols[:50], "n_bad": len(bad_cols), "exact": not bad_cols,
                       "secs": round(time.time() - t1, 2)}
                res["rows"].append(row)
                print(f"{wtag:18s} {layer:9s} m {m:2d} {str(cfg):62s} columns {cols.numel():5d} ({calls} calls): "
                      f"{'ALL EXACT' if not bad_cols else f'{len(bad_cols)} COLUMNS DIFFER {bad_cols[:8]}'} "
                      f"[{row['secs']} s]", flush=True)
        del state
        torch.cuda.empty_cache()
    res["control"] = control
    res["all_exact"] = all(r["exact"] for r in res["rows"])
    print("all exact:", res["all_exact"], flush=True)
    return res


def main(argv):
    name = next(a for a in argv if not a.startswith("-"))
    ms = [16, 9]
    if "--m" in argv:
        ms = [int(v) for v in argv[argv.index("--m") + 1].split(",")]
    control = "--control" in argv
    table = "--table" in argv
    with modal.enable_output(), app.run():
        extra = argv[argv.index("--routes") + 1] if "--routes" in argv else None
        out = exact.remote(name, ms, control, table, extra, "--split" in argv)
    tag = ("_control" if control else "") + ("_table" if table else "") + ("_split" if "--split" in argv else "")
    path = os.path.join(ROOT, "results", f"c4exact{tag}_{time.strftime('%Y%m%d_%H%M%S')}_{name.replace('/', '_')}.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1:])
