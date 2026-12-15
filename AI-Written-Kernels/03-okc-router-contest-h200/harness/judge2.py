"""The real judge's timing protocol, as reconstructed from its own records (measure, 29 Oct 2026).

    MODAL_PROFILE=rajatdandekar python3 harness/judge2.py r17f_round3                    # one listing = one judge run
    MODAL_PROFILE=rajatdandekar python3 harness/judge2.py lab/<you>/<f> r17_round3 lab/<you>/<f> r17_round3 ...
    MODAL_PROFILE=rajatdandekar python3 harness/judge2.py r17_round3@1 r17_round3 --only m128   # @K: K copies
    MODAL_PROFILE=rajatdandekar python3 harness/judge2.py r10_cluster r17f_round3 --sizes     # state bytes, copies
    python3 harness/judge2.py --report results/j2_<stamp>_<names>.json [--cmp results/okc_check_r17f_round3.json]

What the judge does (from results/okc_check_*.json: its setup record and its 60 per-run times per shape and side;
evidence in lab/notebook/measure.md, 29 Oct):
- It calls prepare() once per side (the log prints prepare's lines once), after a random pad allocation
  (`prepare_pad`: 0.29-31.96 MB, multiples of 512 B, new every run; here 512 * U{0..65535} bytes).
- It keeps `copies` copies of each side's prepared state: 16 for SGLang (205 MB), for us min(16, 4 GiB / state bytes)
  as far as the records go (r10/r11 10, r12 7, r13 5, r14-r17 4). Pair i of the 30 pairs (60 repetitions) replays
  copy i mod copies on both sides: SGLang's per-run times correlate at lag 32 = 2 x 16 and not at lag 16, ours at
  lags 8/16/32 when copies = 4, 14/28 when copies = 7. One CUDA graph per copy and shape.
- Every replay follows a gate (a read larger than L2, ~300 us); both sides replay on the same fresh x; the order is
  swapped inside each pair.
- Per shape: ratio_r = (sglang_r - ov) / (ours_r - ov) with ov = 2 one - two (graphs of one and two tiny kernels after
  the gate); speedup = median over pairs of sqrt(ratio_2i * ratio_2i+1) (this reproduces paired_ratio to 3e-6; a sum
  of the pair's times, judge.py's statistic, is off by up to 7e-4); SGLang's time = median(sglang) - ov; ours = that
  / speedup. Score = geometric mean over loads of sum(w sglang) / sum(w ours) (reproduces the records exactly).
- Fresh weights every run (compress's escape counts differ run to run) and fresh 63-bit input seeds.
How close it gets (measure.md 29 Oct 16:04-16:18): with one listing, the raw per-shape patterns sit closer to the
judge's than judge.py's (SGLang 1.07% vs 1.62%), but the per-shape speedups do not (2.9-3.0% vs 2.2-3.0%; the judge's
own run-to-run 1.93%): in our containers SGLang's 16 copies replay ~1.3% slow when unused for 31 repetitions, and a
graph replayed right after its own replay is 1.3-2% fast whatever the gate (--gate, --prewarm are the diagnostics
that showed it); the judge's records show neither. Use it for merge decisions, not to predict one judge run.

What this tool adds for decisions: several listings are prepared up front and interleaved in every repetition
(SGLang and every listing, order rotated and reversed like ab.py), so listing-to-listing differences carry no time
drift (judge.py's listings run one after another and drift by up to ~1% on the score within a container). Each
listing is still read with the judge's statistic against the shared SGLang. Readings are reported with the judge's
per-shape ov and with one container-wide ov (2 * median(one) - median(two) over every shape's replays), which removes
the judge estimator's ~0.17 us per-shape noise (the largest part of the judge's own run-to-run noise) from comparisons.

THE MERGE TEST (coordinator's recipe; evidence: lab/notebook/measure.md, 29 Oct 15:53-16:10):

    MODAL_PROFILE=rajatdandekar python3 harness/judge2.py <cand> r17_round3 <cand> r17_round3 --copies 4 --pairs 40

  (each file twice, alternating, when the candidate routes up to ~3 shapes; four times each when it routes more: the
  restricted sum's spread grows with the shapes it covers, 0.02-0.04% of score a listing for one shape, 0.07% for three,
  0.07-0.12% for tl_r4's 8-9; ~2 min, ~$0.15). The block prints its own wrong-call estimate from the observed spread.
  Read the "restricted merge test" block: the changed shapes are found from the two files' dispatch configs
  (CONFIG.get((layer, m)) or default(m, layer)) or given with --changed m<M>:<layer>,...; their share-weighted log-time
  difference is the candidate's gain in % of score. MERGE if it exceeds 0.15%; the control (the unchanged shapes) must
  sit inside its own +-0.2-0.3% (95%), otherwise something else changed. Measured: a -0.39% handicap read -0.380,
  -0.389, -0.373% in three containers; r16f vs r15f +0.32 / +0.42% in two; per-listing sd of the restricted sum 0.02-0.04%
  of score for one changed shape, 0.07% for three, so 2 vs 2 listings call 0 vs +0.3% wrongly <= 1.4% of the time for
  up to three changed shapes; with nine (tl_r4, 16:20) 2 vs 2 errs ~10% at a +0.3% gain and 4 vs 4 ~4%.
  The whole-score difference ("merge test" block) is NOT reliable at this size: whole listings carry +-0.15-0.26% of
  placement luck on their unchanged shapes (wrong calls 7-18% at 4 vs 4). Neither is an okc check: one judge run's
  score moves ~0.39% (sd) on identical code.
Raw times go to results/j2_<stamp>_<names>.json. Kernel files are mounted from a snapshot of only the named files, so
saves under kernels/lab/ cannot kill the run.
"""

import json
import math
import os
import random
import shutil
import statistics
import sys
import tempfile
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMAGE = "lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a"   # judge.py's
KDIR = os.environ.get("OKC_J2_KDIR") or os.path.join(ROOT, "kernels")
BUDGET = 4 << 30          # bytes of state copies (fits the records' copies counts; check with --sizes)
MAX_COPIES = 16
PAD_UNITS = 1 << 16       # pad = 512 * U{0 .. PAD_UNITS - 1} bytes, up to 32 MiB
TESTS = [  # TASK.md's nine tests: (m, layer, dist)
    (1, "qkv_gate", "normal"), (7, "pooler", "normal"), (33, "o", "normal"),
    (130, "unpooler", "normal"), (5, "unpooler", "normal"), (8, "router", "normal"),
    (9, "router", "outliers"), (512, "qkv_gate", "outliers"), (1000, "unpooler", "outliers"),
]

image = (
    modal.Image.from_registry(IMAGE)
    .env({"TORCH_EXTENSIONS_DIR": "/cache/torch_ext", "TRITON_CACHE_DIR": "/cache/triton",
          "TORCH_CUDA_ARCH_LIST": "9.0"})
    .add_local_dir(os.path.join(ROOT, "problem"), "/okc/problem")
    .add_local_dir(KDIR, "/okc/kernels")
    .add_local_python_source("judge2")
)
app = modal.App("okc-bf16-judge2", image=image)
cache = modal.Volume.from_name("okc-bf16-cache", create_if_missing=True)


def orders(n_graphs, reps, mode="rotate", rng=None):
    """Repetition r's order: for even r a rotation of the listing order (mode "rotate", ab.py's) or a fresh random
    permutation (mode "shuffle"), for odd r its reverse, so inside every pair each graph runs once before and once after
    every other graph. With one listing: (S, L), (L, S), (L, S), (S, L), ..."""
    out = []
    base = list(range(n_graphs))
    for r in range(reps):
        if r % 2 == 0:
            if mode == "shuffle":
                rot = base[:]
                rng.shuffle(rot)
            else:
                rot = base[(r // 2) % n_graphs:] + base[:(r // 2) % n_graphs]
            out.append(rot)
        else:
            out.append(out[-1][::-1])
    return out


@app.function(gpu="H200", timeout=3600, volumes={"/cache": cache})
def evaluate2(listings, shapes, pairs=30, tests=True, base_copies=MAX_COPIES, budget=BUDGET, pad=True, seed=0,
              wseed=None, judge_seeds=False, check_every=4, sizes_only=False, ov_reps=30, order="rotate",
              prewarm=False, gate="sum1g"):
    import copy as _copy
    import gc
    import importlib.util
    import subprocess
    import traceback

    import torch

    sys.path.insert(0, "/okc/problem")
    import reference

    rng = random.Random(seed)
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print("GPU:", smi, flush=True)
    if wseed is None:
        wseed = rng.getrandbits(62) if judge_seeds else reference.WEIGHTS_SEED
    weights = reference.generate_weights(wseed)
    # gate: "sum1g" = judge.py's (torch.sum over one 1 GiB BF16 buffer); "sum1g2" = alternate two such buffers;
    # "sum2g" = one 2 GiB buffer; "mv1g" = a cuBLAS gemv reading a 1 GiB BF16 matrix (ordinary loads)
    gsz = (2 << 30) if gate == "sum2g" else (1 << 30)
    flush_bufs = [torch.empty(gsz // 2, dtype=torch.bfloat16, device="cuda").normal_()
                  for _ in range(2 if gate == "sum1g2" else 1)]
    flush_out = torch.empty((), dtype=torch.float32, device="cuda")
    gstate = [0]
    if gate == "mv1g":
        gmat = flush_bufs[0].view(1 << 19, 1 << 10)
        gvec = torch.ones(1 << 10, dtype=torch.bfloat16, device="cuda")
        gout = torch.empty(1 << 19, dtype=torch.bfloat16, device="cuda")

    def flush():
        gstate[0] += 1
        if gate == "mv1g":
            torch.mv(gmat, gvec, out=gout)
        else:
            torch.sum(flush_bufs[gstate[0] % len(flush_bufs)], dim=0, dtype=torch.float32, out=flush_out)

    if prewarm == "pages":
        tlb_buf = torch.zeros(2 << 30, dtype=torch.bfloat16, device="cuda")     # 4 GiB, read 2 bytes per 2 MiB
        tlb_view = tlb_buf[:: 1 << 20]

    def load(path, modname):
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def state_bytes(s):
        """Bytes of the distinct CUDA storages reachable from the state through dicts, lists, tuples and sets."""
        seen = {}

        def walk(o, depth=0):
            if depth > 50:
                return
            if isinstance(o, torch.Tensor):
                if o.is_cuda:
                    st = o.untyped_storage()
                    seen[st.data_ptr()] = st.nbytes()
            elif isinstance(o, dict):
                for v in o.values():
                    walk(v, depth + 1)
            elif isinstance(o, (list, tuple, set, frozenset)):
                for v in o:
                    walk(v, depth + 1)
        walk(s)
        return sum(seen.values()), len(seen)

    def clone_state(s):
        if isinstance(s, torch.Tensor):
            return s.clone()
        if isinstance(s, dict):
            return {k: clone_state(v) for k, v in s.items()}
        if isinstance(s, (list, tuple)):
            return type(s)(clone_state(v) for v in s)
        return s

    def deep_copy(s):
        try:
            return _copy.deepcopy(s), "deepcopy"
        except Exception:
            return clone_state(s), "clone"

    def capture(fn, data, state):
        for _ in range(3):
            fn(data, state)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = fn(data, state)
        torch.cuda.synchronize()
        return g, out

    def tiny_graph(k):
        t = torch.zeros(1, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(k):
                t.add_(1)
        torch.cuda.synchronize()
        return g, t

    def cold(g):
        flush()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); b.synchronize()
        return a.elapsed_time(b) * 1000

    g1, _t1 = tiny_graph(1)
    g2, _t2 = tiny_graph(2)
    for _ in range(5):
        cold(g1); cold(g2)
    gate_t = []
    for _ in range(30):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); flush(); b.record(); b.synchronize()
        gate_t.append(a.elapsed_time(b) * 1000)
    gate_us = statistics.median(gate_t)
    print(f"gate ({gate}) {gate_us:.1f} us", flush=True)

    # ---- sides: SGLang (0) and every listing; set up in a random order of SGLang vs the listings ("first")
    sides = []
    first = rng.choice(["submission", "baseline"])
    plan = [("sglang", "/okc/problem/baseline.py", base_copies)]
    for n, k in listings:
        plan.append((n, f"/okc/kernels/{n}.py", k))
    setup_order = list(range(len(plan)))
    if first == "submission":
        setup_order = setup_order[1:] + [0]
    by_file = {}
    for idx in setup_order:
        n, path, K = plan[idx]
        side = {"name": n, "index": idx, "error": None}
        try:
            pad_b = 512 * rng.randrange(PAD_UNITS) if pad else 0
            pad_t = torch.empty(pad_b, dtype=torch.uint8, device="cuda") if pad_b else None
            t0 = time.time()
            mod = load(path, f"okc_j2_{idx}_{n.replace('/', '_')}")
            t_load = time.time() - t0
            a0 = torch.cuda.memory_allocated()
            t0 = time.time()
            state = mod.prepare({k: v.clone() for k, v in weights.items()})
            torch.cuda.synchronize()
            prep_s = time.time() - t0
            a1 = torch.cuda.memory_allocated()
            nb, nst = state_bytes(state)
            auto = max(1, min(MAX_COPIES, budget // max(nb, 1)))
            C = auto if K is None else K
            if sizes_only:
                C = min(C, 2)
            states, how = [state], None
            for _ in range(C - 1):
                c, how = deep_copy(state)
                states.append(c)
            torch.cuda.synchronize()
            a2 = torch.cuda.memory_allocated()
            side.update({"mod": mod, "states": states, "copies": C, "copies_auto": auto, "state_bytes": nb,
                         "storages": nst, "prepare_alloc_bytes": a1 - a0,
                         "copy_alloc_bytes": (a2 - a1) / max(C - 1, 1), "copy_how": how, "pad_bytes": pad_b,
                         "pad": pad_t, "load_s": t_load, "prepare_s": prep_s})
            print(f"=== #{idx} {n}: load {t_load:.1f}s prepare {prep_s:.1f}s, state {nb / 1e6:.1f} MB in {nst} "
                  f"storages (prepare allocated {(a1 - a0) / 1e6:.1f} MB), copies {C} (auto {auto}, {how}), "
                  f"pad {pad_b / 1e6:.2f} MB", flush=True)
        except Exception:
            side["error"] = "load/prepare: " + traceback.format_exc()[-3000:]
            print(side["error"], flush=True)
        sides.append(side)
    sides.sort(key=lambda s: s["index"])
    if sides[0]["error"]:
        raise RuntimeError("SGLang failed to prepare")

    def side_info(s):
        return {k: s.get(k) for k in ("name", "index", "error", "copies", "copies_auto", "state_bytes", "storages",
                                     "prepare_alloc_bytes", "copy_alloc_bytes", "copy_how", "pad_bytes", "load_s",
                                     "prepare_s", "tests")}

    if sizes_only:
        cache.commit()
        return {"gpu": smi, "sizes_only": True, "sides": [side_info(s) for s in sides], "first": first}

    # ---- the nine tests, on each listing's copy 0
    for s in sides[1:]:
        if s["error"] or not tests:
            continue
        s["tests"] = []
        for i, (m, layer, dist) in enumerate(TESTS):
            try:
                data = reference.generate_input(m, layer, 9000 + i, dist=dist)
                out = s["mod"].kernel_fn(data, s["states"][0])
                torch.cuda.synchronize()
                ok, msg = reference.check_implementation(data, out, weights)
            except Exception:
                ok, msg = False, traceback.format_exc()[-1500:]
            s["tests"].append({"m": m, "layer": layer, "dist": dist, "ok": bool(ok), "msg": str(msg)[:300]})
        npass = sum(t["ok"] for t in s["tests"])
        print(f"  tests #{s['index']} {s['name']}: {npass}/9", flush=True)
        if npass < 9:
            s["error"] = "tests failed: " + "; ".join(f"m {t['m']} {t['layer']}: {t['msg'][:120]}"
                                                       for t in s["tests"] if not t["ok"])

    ibase = rng.getrandbits(60) if judge_seeds else None
    rows = []
    for si, sh in enumerate(shapes):
        m, layer = sh["m"], sh["layer"]
        live = [s for s in sides if not s["error"]]
        seed_of = (lambda r: ibase + si * 100003 + r) if judge_seeds else (lambda r: sh["seed"] * 1000 + r)
        data = reference.generate_input(m, layer, seed_of(-1) if judge_seeds else sh["seed"])
        graphs = {}
        for s in live:
            try:
                graphs[s["index"]] = [capture(s["mod"].kernel_fn, data, st) for st in s["states"]]
            except Exception:
                s["error"] = f"capture m{m} {layer}: " + traceback.format_exc()[-2000:]
                print(s["error"], flush=True)
        live = [s for s in live if s["index"] in graphs and not s["error"]]
        if not live or live[0]["index"] != 0:
            raise RuntimeError("SGLang capture failed")
        for s in live:                       # one untimed replay of every graph, after the gate
            for g, _ in graphs[s["index"]]:
                cold(g)
        one = [cold(g1) for _ in range(ov_reps)]
        two = [cold(g2) for _ in range(ov_reps)]
        cfgs = []
        for s in live:                       # the dispatch config each listing uses here (the lab's CONFIG/default)
            try:
                mod = s["mod"]
                cfgs.append(repr(mod.CONFIG.get((layer, m)) or mod.default(m, layer)))
            except Exception:
                cfgs.append(None)
        G = len(live)
        times = [[] for _ in range(G)]
        cidx = [[] for _ in range(G)]
        ck = [[0, 0, []] for _ in range(G)]
        for r, seq in enumerate(orders(G, 2 * pairs, order, rng)):
            fresh = reference.generate_input(m, layer, seed_of(r))
            data["x"].copy_(fresh["x"])
            evs = {}
            for j in seq:
                gl = graphs[live[j]["index"]]
                k = (r // 2) % len(gl)
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                if prewarm and len(gl) > 1 and r % 2 == 0:   # the copy's first use in this pair: one untimed replay
                    flush()
                    gl[k][0].replay()
                    if prewarm == "decoy":                    # then one tiny unrelated kernel (no data)
                        flush()
                        g1.replay()
                    elif prewarm == "pages":                  # then one load from each of 2,048 fresh 2 MiB pages
                        flush()
                        torch.sum(tlb_view, dim=0, dtype=torch.float32, out=flush_out)
                flush()
                e0.record(); gl[k][0].replay(); e1.record()
                evs[j] = (e0, e1, k)
            torch.cuda.synchronize()
            for j in range(G):
                times[j].append(evs[j][0].elapsed_time(evs[j][1]) * 1000)
                cidx[j].append(evs[j][2])
            for j in range(1, G):
                gl = graphs[live[j]["index"]]
                if r < 2 * len(gl) or r % check_every == 0:
                    ok, msg = reference.check_implementation(fresh, gl[evs[j][2]][1], weights)
                    ck[j][0] += int(ok)
                    ck[j][1] += 1
                    if not ok and len(ck[j][2]) < 2:
                        ck[j][2].append(str(msg)[:300])
        row = {k: sh[k] for k in ("m", "layer", "load", "weight", "seed")}
        row.update({"sides": [s["index"] for s in live], "cfg": cfgs, "times": times, "copy": cidx, "one": one, "two": two,
                    "checks": ck, "floor_us": reference.speed_of_light_ns(m, layer, {"hbm_bytes_per_s": 4.8e12,
                                                                                 "bf16_dense_flops_per_s": 989e12}) / 1e3})
        rows.append(row)
        ov = 2 * statistics.median(one) - statistics.median(two)
        sg = statistics.median(times[0]) - ov
        cells = []
        for j in range(1, G):
            sp = judge_speedup(times[0], times[j], ov)
            cells.append(f"#{live[j]['index']} {sg / sp:7.2f}" + ("" if ck[j][0] == ck[j][1] else " CHECK FAIL"))
        print(f"m {m:3d} {layer:9s} ov {ov:4.2f}  SGLang {sg:7.2f}  " + "  ".join(cells), flush=True)
        del graphs
        gc.collect()
        torch.cuda.empty_cache()
    cache.commit()
    return {"gpu": smi, "gate_us": gate_us, "first": first, "wseed": wseed, "judge_seeds": judge_seeds,
            "pairs": pairs, "order": order, "prewarm": prewarm, "gate": gate, "sides": [side_info(s) for s in sides],
            "rows": rows}


# ------------------------------------------------------------------------------------------- statistics (local)
def judge_speedup(tb, tc, ov):
    """The judge's paired_ratio: median over pairs of the geometric mean of the pair's two per-run ratios."""
    rat = [(b - ov) / (c - ov) for b, c in zip(tb, tc)]
    return statistics.median(math.sqrt(rat[2 * i] * rat[2 * i + 1]) for i in range(len(rat) // 2))


def container_ov(res):
    one = [t for r in res["rows"] for t in r["one"]]
    two = [t for r in res["rows"] for t in r["two"]]
    return 2 * statistics.median(one) - statistics.median(two)


def readings(res, ov_mode="judge", npairs=None):
    """{side index: {(m, layer): (sglang_us, ours_us, speedup)}} with the judge's statistic. ov_mode: 'judge' (per
    shape 2 one - two, the judge's own estimator) or 'fixed' (one container-wide value)."""
    ovc = container_ov(res)
    out = {}
    for r in res["rows"]:
        ov = 2 * statistics.median(r["one"]) - statistics.median(r["two"]) if ov_mode == "judge" else ovc
        tb = r["times"][0][: 2 * npairs] if npairs else r["times"][0]
        sg = statistics.median(tb) - ov
        for j, idx in enumerate(r["sides"]):
            if j == 0:
                continue
            tc = r["times"][j][: 2 * npairs] if npairs else r["times"][j]
            sp = judge_speedup(tb, tc, ov)
            out.setdefault(idx, {})[(r["m"], r["layer"])] = (sg, sg / sp, sp, r["load"], r["weight"])
    return out


def score(rd):
    """Geometric mean over loads of sum(w sglang) / sum(w ours), as the judge (needs all 30 shapes for the real one)."""
    loads = {}
    for (sg, us, sp, load, w) in rd.values():
        L = loads.setdefault(load, [0.0, 0.0])
        L[0] += w * sg
        L[1] += w * us
    return math.exp(sum(math.log(a / b) for a, b in loads.values()) / len(loads))


# Between-listing sd of the log score (%) of one file in one container with the fixed ov, measured on r17 against
# itself (lab/notebook/measure.md, 29 Oct); the merge test never uses a smaller spread than this.
NULL_SD_PCT = {"copies": 0.20, "single": 0.20}


def merge_report(res, ov_mode="fixed", thresh=0.15):
    sides = {s["index"]: s for s in res["sides"]}
    rd = readings(res, ov_mode)
    names = {}
    for idx, s in sides.items():
        if idx and idx in rd and len(rd[idx]) == 30:
            names.setdefault(s["name"], []).append(math.log(score(rd[idx])) * 100)
    multi = {n: v for n, v in names.items() if len(v) >= 2}
    if len(multi) < 2:
        return
    ss = sum(sum((a - statistics.mean(v)) ** 2 for a in v) for v in multi.values())
    dof = sum(len(v) - 1 for v in multi.values())
    sd_obs = math.sqrt(ss / dof)
    floor = NULL_SD_PCT["copies"]
    sd = max(sd_obs, floor)
    ref = res["sides"][-1]["name"]
    print(f"\nmerge test ({ov_mode} ov; per-listing sd of log score {sd_obs:.3f}% observed, {sd:.3f}% used; "
          f"threshold {thresh:.2f}%), vs {ref}:")
    for n, v in multi.items():
        if n == ref:
            continue
        d = statistics.mean(v) - statistics.mean(multi[ref])
        se = sd * math.sqrt(1 / len(v) + 1 / len(multi[ref]))
        z = (d - thresh) / se
        p_wrong_if_null = 0.5 * math.erfc((thresh - 0.0) / se / math.sqrt(2))
        p_miss_03 = 0.5 * math.erfc((0.30 - thresh) / se / math.sqrt(2))
        verdict = "MERGE" if d > thresh else "do not merge"
        print(f"  {n}: {d:+.3f}% +/- {1.96 * se:.3f} (95%; {len(v)} vs {len(multi[ref])} listings) -> {verdict}"
              f"  [this design: false merge at 0 {100 * p_wrong_if_null:.0f}%, missed +0.3% {100 * p_miss_03:.0f}%;"
              f" z vs threshold {z:+.1f}]")


def restricted_report(res, changed=None, thresh=0.15):
    """The merge test on the shapes the candidate changes. Each listing's log time on a shape, times the shape's share
    of the score (d log score = -sum_s share_s d log t_s, share_s = t_s / T_load(s) / loads), summed over the changed
    shapes (R) and over the others (U, the control); candidate minus reference, with standard errors from the spread
    of R and U between listings of the same file. Changed shapes: --changed, else those whose dispatch config differs
    between the two files. Shapes whose code is the same cannot gain, so U should be ~0; its noise (placement luck
    shared by all of a listing's shapes) is what the plain score difference carries on top of the real change."""
    sides = {s["index"]: s for s in res["sides"]}
    rd = readings(res, "fixed")
    names = {}
    for idx in rd:
        if len(rd[idx]) == 30:
            names.setdefault(sides[idx]["name"], []).append(idx)
    ref = res["sides"][-1]["name"]
    if ref not in names or len(names) < 2:
        return
    B = names[ref]
    keys = list(rd[B[0]].keys())
    tmean = {k: statistics.mean(rd[i][k][1] for i in B) for k in keys}
    T = {}
    for k in keys:
        T[rd[B[0]][k][3]] = T.get(rd[B[0]][k][3], 0.0) + rd[B[0]][k][4] * tmean[k]
    share = {k: rd[B[0]][k][4] * tmean[k] / T[rd[B[0]][k][3]] / len(T) for k in keys}
    cfg = {(r["m"], r["layer"]): dict(zip(r["sides"], r.get("cfg") or [None] * len(r["sides"]))) for r in res["rows"]}
    chosen = None
    if changed:
        chosen = {(int(t.split(":")[0][1:]), t.split(":")[1]) for t in changed.split(",")}
    for n, A in names.items():
        if n == ref:
            continue
        ch = {k: (k in chosen) if chosen is not None else ({cfg[k].get(i) for i in A} != {cfg[k].get(i) for i in B})
              for k in keys}

        def per_listing(idxs, sel):
            return [sum(share[k] * 100 * math.log(rd[i][k][1]) for k in keys if ch[k] == sel) for i in idxs]

        out = {}
        for sel in (True, False):
            a, b = per_listing(A, sel), per_listing(B, sel)
            d = -(statistics.mean(a) - statistics.mean(b))
            ss = sum((x - statistics.mean(a)) ** 2 for x in a) + sum((x - statistics.mean(b)) ** 2 for x in b)
            dof = len(a) + len(b) - 2
            sd = math.sqrt(ss / dof) if dof > 0 else float("nan")
            out[sel] = (d, sd * math.sqrt(1 / len(a) + 1 / len(b)), sd)
        d, se, sd = out[True]
        dc, sec, sdc = out[False]
        nch = sum(ch.values())
        print(f"\nrestricted merge test, {n} vs {ref} ({len(A)} vs {len(B)} listings, fixed ov): {nch} changed shape(s)"
              + ("" if chosen is not None else " (dispatch config differs)"))
        for k in keys:
            if ch[k]:
                a = [100 * math.log(rd[i][k][1]) for i in A]
                b = [100 * math.log(rd[i][k][1]) for i in B]
                dk = statistics.mean(a) - statistics.mean(b)
                print(f"   m{k[0]:<4d}{k[1]:9s} {statistics.mean(rd[i][k][1] for i in A):7.2f} vs {tmean[k]:7.2f} us "
                      f"({dk:+.2f}%), share {100 * share[k]:.2f}% -> {-dk * share[k]:+.3f}% of score")
        if nch:
            z = (d - thresh) / se if se == se and se > 0 else float("nan")
            p0 = 0.5 * math.erfc(thresh / se / math.sqrt(2)) if se > 0 else 0.0
            p3 = 0.5 * math.erfc((0.30 - thresh) / se / math.sqrt(2)) if se > 0 else 0.0
            print(f"   changed shapes: {d:+.3f}% +/- {1.96 * se:.3f} (95%) of score -> "
                  f"{'MERGE' if d > thresh else 'do not merge'} (threshold {thresh:.2f}%; at this se: false merge at 0 "
                  f"{100 * p0:.1f}%, missed +0.3% {100 * p3:.1f}%)")
        print(f"   control, the {len(keys) - nch} unchanged shapes: {dc:+.3f}% +/- {1.96 * sec:.3f} (95%; should be ~0:"
              f" placement luck)  |  whole score: {d + dc:+.3f}%")


def report(res, cmp_path=None, ov_mode="judge", changed=None):
    if res.get("sizes_only"):
        print(f"GPU {res['gpu']}")
        for s in res["sides"]:
            print(f"  {s['name']:40s} state {(s['state_bytes'] or 0) / 1e6:9.1f} MB ({s['storages']} storages), "
                  f"prepare allocated {(s['prepare_alloc_bytes'] or 0) / 1e6:9.1f} MB, a copy allocates "
                  f"{(s['copy_alloc_bytes'] or 0) / 1e6:9.1f} MB -> copies min(16, 4 GiB / state) = "
                  f"{s['copies_auto']}" + (f"  ERROR {s['error'][:200]}" if s.get("error") else ""))
        return
    sides = {s["index"]: s for s in res["sides"]}
    ovc = container_ov(res)
    print(f"GPU {res['gpu']}; gate {res['gate_us']:.0f} us; container ov {ovc:.3f} us; pairs {res['pairs']}; "
          f"first {res['first']}; weights seed {res['wseed']}")
    for s in res["sides"]:
        print(f"  #{s['index']} {s['name']}: copies {s['copies']} (auto {s['copies_auto']}), state "
              f"{(s['state_bytes'] or 0) / 1e6:.1f} MB, pad {(s['pad_bytes'] or 0) / 1e6:.2f} MB"
              + (f", ERROR {s['error'][:300]}" if s.get("error") else ""))
    rj, rf = readings(res, "judge"), readings(res, "fixed")
    idxs = sorted(rj)
    print(f"\nper shape, us ({ov_mode} ov):  SGLang | " + "  ".join(f"#{i}" for i in idxs))
    rd = rj if ov_mode == "judge" else rf
    for r in res["rows"]:
        key = (r["m"], r["layer"])
        sg = next(iter(rd[i][key][0] for i in idxs if key in rd[i]))
        bad = [i for j, i in enumerate(r["sides"]) if j and r["checks"][j][0] != r["checks"][j][1]]
        print(f"  m{r['m']:<4d}{r['layer']:9s} {sg:7.2f} | " + "  ".join(
            f"{rd[i][key][1]:6.2f}" if key in rd[i] else "   -  " for i in idxs) + (f"  CHECK FAIL {bad}" if bad else ""))
    print("\nscore per listing (judge ov / fixed ov):")
    for i in idxs:
        if len(rj[i]) == 30:
            print(f"  #{i} {sides[i]['name']:36s} copies {sides[i]['copies']:2d}  x{score(rj[i]):.4f} / x{score(rf[i]):.4f}")
    if cmp_path:
        compare_record(res, cmp_path)
    merge_report(res)
    restricted_report(res, changed)


def load_record(path):
    d = json.load(open(path))
    recs = d["result"]["records"]
    return {(x["case"]["m"], x["case"]["layer"]): x for x in recs if x.get("event") == "benchmark"}, d


def compare_record(res, path):
    J, d = load_record(path)
    print(f"\nagainst the judge's record {os.path.basename(path)} (x{d['result']['speedup']:.4f}): ours - judge, us")
    for mode in ("judge", "fixed"):
        rd = readings(res, mode)
        for i in sorted(rd):
            diffs = [rd[i][k][1] - J[k]["median_ns"] / 1e3 for k in rd[i] if k in J]
            if len(diffs) < 2:
                continue
            print(f"  {mode:5s} ov, #{i}: mean {statistics.mean(diffs):+.3f}  sd {statistics.stdev(diffs):.3f}  "
                  f"rms {math.sqrt(statistics.mean([x * x for x in diffs])):.3f} us over {len(diffs)} shapes")


# ------------------------------------------------------------------------------------------------- main
def parse_listing(tok):
    if "@" in tok:
        n, k = tok.split("@", 1)
        return n, int(k)
    return tok, None


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="kernel files under kernels/ (no .py); name@K forces K copies")
    ap.add_argument("--pairs", type=int, default=30)
    ap.add_argument("--only", default=None, help="comma list of m<M>, layer, or m<M>:<layer>")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--copies", type=int, default=None, help="copies for every listing (default: the judge's rule)")
    ap.add_argument("--base-copies", type=int, default=MAX_COPIES)
    ap.add_argument("--budget-gib", type=float, default=4.0)
    ap.add_argument("--no-pad", action="store_true")
    ap.add_argument("--seed", type=int, default=None, help="pads, setup order (default: from the clock)")
    ap.add_argument("--judge-seeds", action="store_true", help="fresh random weights and input seeds, as the judge")
    ap.add_argument("--check-every", type=int, default=4)
    ap.add_argument("--order", default="rotate", choices=("rotate", "shuffle"))
    ap.add_argument("--gate", default="sum1g", choices=("sum1g", "sum1g2", "sum2g", "mv1g"))
    ap.add_argument("--prewarm", nargs="?", const="on", default=None, choices=("on", "decoy", "pages"),
                    help="replay a copy once, untimed and after the gate, before its first timed replay in a pair "
                    "(diagnostic: it overshoots, measure.md 29 Oct 16:08); 'decoy' adds a tiny unrelated kernel after it, "
                    "'pages' a read of one element from each of 2,048 fresh 2 MiB pages")
    ap.add_argument("--changed", default=None, help="merge test: shapes the candidate changes (m<M>:<layer>,...); "
                    "default: the shapes whose dispatch config differs between the two files")
    ap.add_argument("--sizes", action="store_true", help="only prepare each file: state bytes and copies")
    ap.add_argument("--report", default=None, help="print the report of a results/j2_*.json (local)")
    ap.add_argument("--cmp", default=None, help="okc check record to compare per shape")
    ap.add_argument("--ov", default="judge", choices=("judge", "fixed"))
    a = ap.parse_args(argv)
    if a.report:
        report(json.load(open(a.report)), a.cmp, a.ov, a.changed)
        return
    listings = [parse_listing(t) for t in a.names]
    if a.copies is not None:
        listings = [(n, a.copies if k is None else k) for n, k in listings]
    if not os.environ.get("OKC_J2_KDIR"):      # mount a snapshot of only the named files, then run again
        snap = tempfile.mkdtemp(prefix="okc_j2_snap_")
        for n, _ in listings:
            dst = os.path.join(snap, n + ".py")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy(next(p for p in (os.path.join(ROOT, d, n + ".py") for d in ("kernels", "staging"))
                             if os.path.exists(p)), dst)   # staging/: the coordinator's trial merges
        os.environ["OKC_J2_KDIR"] = snap
        print(f"snapshot {snap}: {', '.join(sorted(set(n for n, _ in listings)))}", flush=True)
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)] + argv)
    bench = json.load(open(os.path.join(ROOT, "problem", "benchmarks.json")))["benchmarks"]
    shapes = [s for s in bench if not a.only or any(
        t in (f"m{s['m']}", s["layer"], f"m{s['m']}:{s['layer']}") for t in a.only.split(","))]
    seed = a.seed if a.seed is not None else int(time.time())
    t0 = time.time()
    with modal.enable_output(), app.run():
        res = evaluate2.remote(listings, shapes, a.pairs, not a.no_tests, a.base_copies, int(a.budget_gib * (1 << 30)),
                               not a.no_pad, seed, None, a.judge_seeds, a.check_every, a.sizes, 30, a.order, a.prewarm,
                               a.gate)
    res["wall_s"] = round(time.time() - t0, 1)
    res["argv"] = argv
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = "+".join(t.replace("/", "_") for t in a.names)[:80]
    path = os.path.join(ROOT, "results", f"j2{'s' if a.sizes else ''}_{stamp}_{tag}.json")
    json.dump(res, open(path, "w"))
    report(res, a.cmp, a.ov, a.changed)
    print(f"\nwrote {path} (wall {res['wall_s']:.0f} s)")


if __name__ == "__main__":
    main(sys.argv[1:])
