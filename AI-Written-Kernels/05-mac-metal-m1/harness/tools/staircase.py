#!/usr/bin/env python3
"""Final before/after: every promoted configuration measured in one session, interleaved
round-robin (3 rounds), so the staircase is not mixed with drift between judge runs.
Writes bench/staircase.json."""
import json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "judge")); import judge
CONFIGS = [
    ("v0: k00_plain, CPU waits each token", "kernels/k00_plain.metal", ["--sync"]),
    ("k01_simd_row", "kernels/k01_simd_row.metal", ["--sync"]),
    ("k02_half4", "kernels/k02_half4.metal", ["--sync"]),
    ("k03_unroll_k", "kernels/k03_unroll_k.metal", ["--sync"]),
    ("k03 + one-token lookahead (final)", "kernels/k03_unroll_k.metal", ["--lookahead"]),
    ("info: + fused qkv/gate-up (not promoted)", "kernels/k03_unroll_k.metal", ["--lookahead", "--fuse"]),
    ("info: k03, all steps queued, no per-token wait", "kernels/k03_unroll_k.metal", ["--nosync"]),
]
# Round 2 (14 Dec 2026): the configuration list can come from bench/staircase_configs.json so the
# promoted steps of a later outer round extend the staircase without editing this runner.
_cfgp = os.path.join(ROOT, "bench/staircase_configs.json")
if os.path.exists(_cfgp):
    CONFIGS = [(c["name"], c["kernel"], c["flags"]) for c in json.load(open(_cfgp))]
res = {c[0]: [] for c in CONFIGS}
for rnd in range(3):
    judge.wait_for_swap()
    for name, k, flags in CONFIGS:
        r = subprocess.run([os.path.join(ROOT, "engine"), "--ref", "ref/ref.json", "--kernel", k, "--reps", "2", "--json"] + flags,
                           capture_output=True, text=True, cwd=ROOT)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        res[name].append({"tps": d["tps_wall"], "tps_gpu": d["tps_gpu"], "exact": d["exact"]})
        print(rnd, name, d["tps_wall"], d["tps_gpu"], d["exact"], flush=True)
out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "therm": judge.therm(), "configs": []}
for name, k, flags in CONFIGS:
    v = sorted(x["tps"] for x in res[name]); g = sorted(x["tps_gpu"] for x in res[name])
    out["configs"].append({"name": name, "kernel": k, "flags": flags, "tps_median": v[1], "tps_runs": v,
                           "tps_gpu_median": g[1], "all_exact": all(x["exact"] for x in res[name])})
json.dump(out, open(os.path.join(ROOT, "bench/staircase.json"), "w"), indent=1)
for c in out["configs"]: print(f"{c['name']:48s} {c['tps_median']:8.2f} tok/s  (GPU-busy {c['tps_gpu_median']:.2f})  exact={c['all_exact']}")
