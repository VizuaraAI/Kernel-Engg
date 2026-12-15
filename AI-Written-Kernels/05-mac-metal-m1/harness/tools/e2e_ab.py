#!/usr/bin/env python3
"""End-to-end A/B for ENGINE-level ideas (the kernel stays kernels/current.metal).
The frozen kernel judge cannot see these (they change dispatches, not the matvec), so they are
judged on decode tokens/s alone with the same sandwich rule: 3 sandwiches control, candidate,
control; the candidate must beat both neighbours by more than they differ, in all 3, and all
256 tokens must match the reference in every candidate run. Appends to ledger/attempts.jsonl.
usage: python3 tools/e2e_ab.py --binary bench/engine_next --control "--sync" --cand "--lookahead" \
         --idea "..." --source URL [--promote-note "..."]"""
import argparse, json, math, os, shlex, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "judge"))
import judge  # read-only use: wait_for_swap, therm

ap = argparse.ArgumentParser()
ap.add_argument("--binary", default="engine"); ap.add_argument("--control", default="")
ap.add_argument("--cand", required=True); ap.add_argument("--idea", required=True)
ap.add_argument("--source", required=True); ap.add_argument("--sandwiches", type=int, default=3)
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--id", required=True)
a = ap.parse_args()

def run(flags):
    cmd = [os.path.join(ROOT, a.binary), "--ref", os.path.join(ROOT, "ref/ref.json"), "--reps", str(a.reps), "--json"] + shlex.split(flags)
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=900)
    if r.returncode: return {"exact": False, "tps_wall": 0.0, "error": r.stderr[-400:]}
    return json.loads(r.stdout.strip().splitlines()[-1])

t0 = time.time(); th0 = judge.therm()
sw = []
for s in range(a.sandwiches):
    judge.wait_for_swap()
    c1, x, c2 = run(a.control), run(a.cand), run(a.control)
    d = abs(math.log(c1["tps_wall"] / c2["tps_wall"]))
    win = math.log(x["tps_wall"] / c1["tps_wall"]) > d and math.log(x["tps_wall"] / c2["tps_wall"]) > d
    sw.append({"c1": c1["tps_wall"], "x": x["tps_wall"], "c2": c2["tps_wall"], "x_gpu": x.get("tps_gpu"),
               "c_gpu": (c1.get("tps_gpu", 0) + c2.get("tps_gpu", 0)) / 2, "x_exact": x.get("exact", False), "win": win})
    print(json.dumps(sw[-1]), flush=True)
rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "kind": "engine", "idea_id": a.id, "idea": a.idea, "source": a.source, "loop": "outer",
       "kernel": open(os.path.join(ROOT, "kernels/CURRENT_NAME")).read().strip(),
       "control_flags": a.control, "cand_flags": a.cand, "e2e": sw,
       "tps": sum(e["x"] for e in sw) / len(sw), "control_tps": sum(e["c1"] + e["c2"] for e in sw) / (2 * len(sw)),
       "tps_gpu": sum(e["x_gpu"] or 0 for e in sw) / len(sw),
       "valid": all(e["x_exact"] for e in sw), "sandwich_wins": [e["win"] for e in sw]}
rec["promoted"] = rec["valid"] and all(rec["sandwich_wins"])
rec["therm_before"], rec["therm_after"], rec["seconds"] = th0, judge.therm(), round(time.time() - t0, 1)
open(os.path.join(ROOT, "ledger/attempts.jsonl"), "a").write(json.dumps(rec) + "\n")
print(json.dumps({k: rec[k] for k in ("idea", "tps", "control_tps", "tps_gpu", "valid", "sandwich_wins", "promoted", "seconds")}))
