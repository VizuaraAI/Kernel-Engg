#!/usr/bin/env python3
"""FROZEN judge for the decode matvec kernel. The loop may not edit this file or harness.m.

  python3 judge/judge.py prep                      # once: test data from the real weights, build harness
  python3 judge/judge.py aa [--sandwiches 6]       # control against itself: the noise floor
  python3 judge/judge.py eval CAND.metal --idea "..." --source inner --loop inner [--slug name]

eval = correctness on all 5 real shapes (vs a float64 numpy reference) + the full engine must
reproduce the 256 reference tokens + 3 sandwiches (control, candidate, control) of kernel timing
+ 3 sandwiches of end-to-end decode tokens/s. Promote only if every kernel sandwich wins and
end-to-end tokens/s does not drop. Every eval is appended to ledger/attempts.jsonl.
"""
import argparse, hashlib, json, math, os, shutil, struct, subprocess, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = os.path.join(ROOT, "judge")
DATA = os.path.join(J, "data")
HARNESS = os.path.join(J, "harness")
LEDGER = os.path.join(ROOT, "ledger", "attempts.jsonl")
KDIR = os.path.join(ROOT, "kernels")
CURRENT = os.path.join(KDIR, "current.metal")
ENGINE = os.path.join(ROOT, "engine")
SHAPES = [("qo", 576, 576, 60, "model.layers.0.self_attn.q_proj.weight"),
          ("kv", 192, 576, 60, "model.layers.0.self_attn.k_proj.weight"),
          ("gu", 1536, 576, 60, "model.layers.0.mlp.gate_proj.weight"),
          ("down", 576, 1536, 30, "model.layers.0.mlp.down_proj.weight"),
          ("head", 49152, 576, 1, "model.embed_tokens.weight")]
TOL = 1e-4        # max_i |y_i - ref_i| / sum_k |W_ik x_k|   (fp32 accumulation passes, fp16 sums do not)
REPS = 15         # command buffers per shape per block (median taken)
SANDWICHES = 3
E2E_REPS = 2      # engine reps per e2e run (median)
FROZEN = ["judge/judge.py", "judge/harness.m"]
JUDGE_VERSION = 2   # v1 -> v2 (10 Dec 19:05 IST): GPU warm-up + per-command-buffer interleaving, see CHANGES.md
CLANG = ["clang", "-O2", "-fobjc-arc", "-framework", "Metal", "-framework", "Foundation", "-framework", "CoreGraphics"]


def sha(p):
    return hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


def verify_frozen():
    fz = os.path.join(J, "FROZEN.sha256")
    want = dict(l.split()[::-1] for l in open(fz).read().split("\n") if l.strip())
    for p in FROZEN:
        if sha(p) != want[p]:
            sys.exit(f"JUDGE TAMPERED: {p} hash differs from FROZEN.sha256")


def swap_mb():
    s = subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout
    used = s.split("used = ")[1].split("M")[0]
    return float(used)


def wait_for_swap(limit=5500):
    while swap_mb() > limit:
        print(f"swap {swap_mb():.0f} MB > {limit} MB, waiting 60 s", flush=True)
        time.sleep(60)


def therm():
    s = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    return " | ".join(l.strip() for l in s.splitlines() if l.strip())


def prep():
    os.makedirs(DATA, exist_ok=True)
    st = os.path.join(ROOT, "model", "model.safetensors")
    with open(st, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    base = 8 + n
    rng = np.random.default_rng(1234)
    for name, N, K, _, tensor in SHAPES:
        t = hdr[tensor]
        assert t["dtype"] == "F32" and t["shape"] == [N, K], (tensor, t)
        a, b = t["data_offsets"]
        w = np.fromfile(st, dtype=np.float32, count=(b - a) // 4, offset=base + a).reshape(N, K)
        w.astype(np.float16).tofile(os.path.join(DATA, f"W_{name}.f16"))
        x = rng.standard_normal(K).astype(np.float32)
        x.tofile(os.path.join(DATA, f"x_{name}.f32"))
        del w
    subprocess.run(CLANG + [os.path.join(J, "harness.m"), "-o", HARNESS], check=True)
    with open(os.path.join(J, "FROZEN.sha256"), "w") as f:
        for p in FROZEN:
            f.write(f"{sha(p)}  {p}\n")
    print("prep done; FROZEN.sha256 written")


def check_kernel(path):
    """Correctness on all real shapes. Returns (ok, per-shape max normalized error)."""
    out = os.path.join(J, "tmp_check")
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    r = subprocess.run([HARNESS, "check", path, DATA, out], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        return False, {"error": (r.stderr or r.stdout)[-800:]}
    errs, ok = {}, True
    for name, N, K, _, _ in SHAPES:
        W = np.fromfile(os.path.join(DATA, f"W_{name}.f16"), dtype=np.float16).reshape(N, K).astype(np.float64)
        x = np.fromfile(os.path.join(DATA, f"x_{name}.f32"), dtype=np.float32).astype(np.float64)
        y = np.fromfile(os.path.join(out, f"y_{name}.f32"), dtype=np.float32).astype(np.float64)
        ref = W @ x
        scale = np.abs(W) @ np.abs(x)
        e = float(np.max(np.abs(y - ref) / scale)) if np.all(np.isfinite(y)) else float("inf")
        errs[name] = e
        ok &= e <= TOL
        del W
    shutil.rmtree(out, ignore_errors=True)
    return ok, errs


def run_engine(kernel):
    r = subprocess.run([ENGINE, "--ref", os.path.join(ROOT, "ref", "ref.json"), "--kernel", kernel,
                        "--reps", str(E2E_REPS), "--json"], capture_output=True, text=True, timeout=900, cwd=ROOT)
    if r.returncode != 0:
        return {"exact": False, "error": r.stderr[-500:], "tps_wall": 0.0}
    return json.loads(r.stdout.strip().splitlines()[-1])


def bench(kernels, order):
    r = subprocess.run([HARNESS, "bench", DATA, str(REPS), ",".join(map(str, order))] + kernels,
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    return [json.loads(l) for l in r.stdout.strip().splitlines()]


def geo(xs):
    return math.exp(sum(math.log(v) for v in xs) / len(xs))


def per_token_us(block):
    return sum(block["shapes"][n]["cold_us"] * c for n, _, _, c, _ in SHAPES)


def sandwiches(control, cand, ns):
    """Kernel sandwiches in one harness process: c, x, c, c, x, c, ..."""
    blocks = []
    for s in range(ns):             # one harness process per sandwich (own warm-up), blocks interleaved
        wait_for_swap()
        blocks += bench([control, cand], [0, 1, 0])
    res = []
    for s in range(ns):
        c1, x, c2 = blocks[3 * s], blocks[3 * s + 1], blocks[3 * s + 2]
        names = [n for n, *_ in SHAPES]
        g1 = geo([c1["shapes"][n]["cold_us"] / x["shapes"][n]["cold_us"] for n in names])
        g2 = geo([c2["shapes"][n]["cold_us"] / x["shapes"][n]["cold_us"] for n in names])
        gcc = geo([c1["shapes"][n]["cold_us"] / c2["shapes"][n]["cold_us"] for n in names])
        d = abs(math.log(gcc))
        win = math.log(g1) > d and math.log(g2) > d
        res.append({"g_vs_c1": g1, "g_vs_c2": g2, "c1_vs_c2": gcc, "win": win,
                    "cand_us": {n: x["shapes"][n]["cold_us"] for n in names},
                    "cand_warm_us": {n: x["shapes"][n]["warm_us"] for n in names},
                    "cand_GBps": {n: x["shapes"][n]["GBps"] for n in names},
                    "ctrl_us": {n: (c1["shapes"][n]["cold_us"] * c2["shapes"][n]["cold_us"]) ** 0.5 for n in names},
                    "cand_tok_us": per_token_us(x), "ctrl_tok_us": (per_token_us(c1) + per_token_us(c2)) / 2})
    return res, blocks


def e2e_sandwiches(control, cand, ns):
    out = []
    for s in range(ns):
        wait_for_swap()
        a = run_engine(control); b = run_engine(cand); c = run_engine(control)
        out.append({"c1": a.get("tps_wall", 0), "x": b.get("tps_wall", 0), "c2": c.get("tps_wall", 0),
                    "x_gpu": b.get("tps_gpu", 0), "x_exact": b.get("exact", False),
                    "c_gpu": (a.get("tps_gpu", 0) + c.get("tps_gpu", 0)) / 2})
    return out


def cmd_aa(args):
    verify_frozen(); wait_for_swap()
    ctrl = os.path.realpath(CURRENT)
    t0 = time.time(); th0 = therm()
    res, blocks = sandwiches(ctrl, ctrl, args.sandwiches)
    e2e = e2e_sandwiches(ctrl, ctrl, args.sandwiches)
    ratios = [math.sqrt(r["g_vs_c1"] * r["g_vs_c2"]) for r in res]
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "judge": JUDGE_VERSION, "kind": "aa", "kernel": os.path.basename(ctrl),
           "sandwiches": args.sandwiches, "false_wins": sum(r["win"] for r in res),
           "geomean_ratio": ratios, "max_abs_log_ratio": max(abs(math.log(v)) for v in ratios),
           "c1_vs_c2": [r["c1_vs_c2"] for r in res],
           "block_tok_us": [per_token_us(b) for b in blocks],
           "e2e": e2e, "therm_before": th0, "therm_after": therm(), "seconds": time.time() - t0}
    with open(os.path.join(ROOT, "ledger", "noise.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec, indent=1))


def next_index():
    ns = [int(f[1:3]) for f in os.listdir(KDIR) if f.startswith("k") and f[1:3].isdigit()]
    return max(ns) + 1 if ns else 0


def cmd_eval(args):
    verify_frozen(); wait_for_swap()
    cand = os.path.abspath(args.candidate)
    control = os.path.abspath(CURRENT)
    t0 = time.time(); th0 = therm()
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "judge": JUDGE_VERSION, "idea": args.idea, "source": args.source,
           "loop": args.loop, "candidate": os.path.relpath(cand, ROOT),
           "control": open(os.path.join(KDIR, "CURRENT_NAME")).read().strip()}
    ok, errs = check_kernel(cand)
    rec["kernel_err"] = errs
    eng = run_engine(cand) if ok else {"exact": False}
    rec["tokens_exact"] = bool(eng.get("exact")); rec["tokens_match"] = eng.get("match")
    rec["max_dlogit"] = eng.get("max_dlogit")
    rec["valid"] = bool(ok and rec["tokens_exact"])
    if rec["valid"]:
        ks, _ = sandwiches(control, cand, SANDWICHES)
        e2e = e2e_sandwiches(control, cand, SANDWICHES)
        names = [n for n, *_ in SHAPES]
        rec["kernel_us"] = {n: float(np.median([k["cand_us"][n] for k in ks])) for n in names}
        rec["kernel_warm_us"] = {n: float(np.median([k["cand_warm_us"][n] for k in ks])) for n in names}
        rec["kernel_GBps"] = {n: float(np.median([k["cand_GBps"][n] for k in ks])) for n in names}
        rec["control_us"] = {n: float(np.median([k["ctrl_us"][n] for k in ks])) for n in names}
        rec["matvec_us_per_token"] = float(np.median([k["cand_tok_us"] for k in ks]))
        rec["control_matvec_us_per_token"] = float(np.median([k["ctrl_tok_us"] for k in ks]))
        rec["geomean"] = geo([math.sqrt(k["g_vs_c1"] * k["g_vs_c2"]) for k in ks])
        rec["sandwich_wins"] = [k["win"] for k in ks]
        rec["sandwiches"] = [{kk: k[kk] for kk in ("g_vs_c1", "g_vs_c2", "c1_vs_c2", "win")} for k in ks]
        rec["e2e"] = e2e
        rec["tps"] = float(np.mean([e["x"] for e in e2e]))
        rec["tps_gpu"] = float(np.mean([e["x_gpu"] for e in e2e]))
        rec["control_tps"] = float(np.mean([v for e in e2e for v in (e["c1"], e["c2"])]))
        slowest_ctrl = min(v for e in e2e for v in (e["c1"], e["c2"]))
        rec["e2e_no_drop"] = rec["tps"] >= slowest_ctrl and all(e["x_exact"] for e in e2e)
        rec["promoted"] = all(rec["sandwich_wins"]) and rec["e2e_no_drop"]
    else:
        rec["promoted"] = False
    rec["therm_before"], rec["therm_after"] = th0, therm()
    rec["seconds"] = round(time.time() - t0, 1)
    if rec["promoted"]:
        slug = args.slug or "kernel"
        dst = os.path.join(KDIR, f"k{next_index():02d}_{slug}.metal")
        shutil.copy(cand, dst); shutil.copy(cand, CURRENT)
        open(os.path.join(KDIR, "CURRENT_NAME"), "w").write(os.path.basename(dst) + "\n")
        rec["kept_as"] = os.path.relpath(dst, ROOT)
    with open(LEDGER, "a") as f:
        f.write(json.dumps(rec) + "\n")
    short = {k: rec.get(k) for k in ("idea", "valid", "kernel_err", "geomean", "sandwich_wins", "kernel_us",
                                       "matvec_us_per_token", "control_matvec_us_per_token",
                                       "tps", "control_tps", "e2e_no_drop", "promoted", "kept_as", "seconds")}
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("prep")
    a = sp.add_parser("aa"); a.add_argument("--sandwiches", type=int, default=6)
    e = sp.add_parser("eval"); e.add_argument("candidate"); e.add_argument("--idea", required=True)
    e.add_argument("--source", default="inner"); e.add_argument("--loop", default="inner"); e.add_argument("--slug")
    args = ap.parse_args()
    {"prep": lambda a: prep(), "aa": cmd_aa, "eval": cmd_eval}[args.cmd](args)
