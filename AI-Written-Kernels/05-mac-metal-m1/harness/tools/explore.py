#!/usr/bin/env python3
"""Quick profiling sweep (not a judge decision): time several kernels in one harness process,
blocks interleaved per command buffer, order 0..n-1 twice. Appends to ledger/explore.jsonl.
usage: python3 tools/explore.py "note" k0.metal k1.metal ..."""
import json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = {'qo': 60, 'kv': 60, 'gu': 60, 'down': 30, 'head': 1}
note, ks = sys.argv[1], sys.argv[2:]
order = ",".join(str(i) for i in list(range(len(ks))) * 2)
r = subprocess.run([os.path.join(ROOT, "judge/harness"), "bench", os.path.join(ROOT, "judge/data"), "15", order] + ks,
                   capture_output=True, text=True)
if r.returncode: sys.exit(r.stderr)
res = {}
for l in r.stdout.splitlines():
    d = json.loads(l); k = os.path.basename(ks[d["kernel"]])
    res.setdefault(k, []).append({n: v["cold_us"] for n, v in d["shapes"].items()})
out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "note": note, "kernels": {}}
for k, blocks in res.items():
    avg = {n: sum(b[n] for b in blocks) / len(blocks) for n in C}
    out["kernels"][k] = {"cold_us": avg, "us_per_token": sum(avg[n] * C[n] for n in C)}
    print(f"{k:28s} " + " ".join(f"{n}={avg[n]:8.2f}" for n in C) + f"  per-token={out['kernels'][k]['us_per_token']:.0f}")
open(os.path.join(ROOT, "ledger/explore.jsonl"), "a").write(json.dumps(out) + "\n")
