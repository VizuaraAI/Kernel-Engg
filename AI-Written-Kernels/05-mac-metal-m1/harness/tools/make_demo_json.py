#!/usr/bin/env python3
"""Build l24-rebuild/research/demo_series/mac.json from the ledger (measured numbers only).
Step texts (what / why / kind) are written by hand in STEPS below; every number comes from
ledger/attempts.jsonl, ref/ref.json and bench/*.json. Diff lines are real lines from the kernel
files (or engine source) of consecutive promoted steps."""
import difflib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(ROOT), "l24-rebuild/research/demo_series/mac.json")
L = [json.loads(l) for l in open(os.path.join(ROOT, "ledger/attempts.jsonl"))]
STEPS = json.load(open(os.path.join(ROOT, "tools/steps_text.json")))   # keyed by kept_as / engine idea id
REFS = json.load(open(os.path.join(ROOT, "bench/refs.json")))
STAIR = {c["name"]: c for c in json.load(open(os.path.join(ROOT, "bench/staircase.json")))["configs"]}
STAIR_KEY = {"kernels/k01_simd_row.metal": "k01_simd_row", "kernels/k02_half4.metal": "k02_half4",
             "kernels/k03_unroll_k.metal": "k03_unroll_k", "E1": "k03 + one-token lookahead (final)"}


def diff_lines(a_path, b_path, n=8, pick=None):
    a = open(os.path.join(ROOT, a_path)).read().splitlines()
    b = open(os.path.join(ROOT, b_path)).read().splitlines()
    out = []
    for l in difflib.unified_diff(a, b, lineterm="", n=0):
        if l.startswith(("---", "+++", "@@")):
            continue
        sign, body = l[0], l[1:].rstrip()
        s = body.strip()
        if not s or s.startswith("//") or len(s) > 96:
            continue
        if pick and not any(p in s for p in pick):
            continue
        out.append([sign, body.strip()])
    return out[:n]


def main():
    # step y = the interleaved end-of-run staircase (bench/staircase.json), one session, 3 rounds;
    # y_judge = the candidate's mean tokens/s inside its own judge run (drifts between runs)
    base = STAIR["v0: k00_plain, CPU waits each token"]["tps_median"]
    steps, attempts, cum = [], [], 1.0
    prev_kernel = "kernels/k00_plain.metal"
    t0 = None
    for r in L:
        if r.get("kind") == "aa":
            continue
        t = r["ts"]
        y = round(r.get("tps") or 0.0, 2)
        attempts.append({"t": t, "y": y, "loop": r["loop"], "promoted": bool(r.get("promoted")),
                         "name": r["idea"][:80], "valid": bool(r.get("valid")),
                         "kernel_geomean_vs_control": round(r.get("geomean") or 0, 4) or None})
        if not r.get("promoted"):
            continue
        if r.get("kind") == "engine":
            key = r["idea_id"] if "idea_id" in r else r["idea"]
            info = STEPS[key]
            d = info.get("diff") or []
            kg = round(cum, 3)
        else:
            cum *= r["geomean"]
            key = r["kept_as"]
            info = STEPS[key]
            d = info.get("diff") or diff_lines(prev_kernel, key, pick=info.get("pick"))
            prev_kernel = key
            kg = round(cum, 3)
        steps.append({"t": t, "name": info["name"], "y": round(STAIR[STAIR_KEY[key]]["tps_median"], 2), "y_judge": y,
                      "kernel_geomean": kg,
                      "what": info["what"], "why": info["why"], "kind": info["kind"],
                      "loop": r["loop"], "source": r["source"], "diff": d})
    out = {"demo": "mac",
           "title": "A from-scratch SmolLM-135M engine on a MacBook Air M1 GPU, and an AI loop on its matvec kernel",
           "metric": "decode tokens/s, SmolLM-135M fp16 weights, batch 1, greedy, 4 prompts x 64 tokens, MacBook Air M1 (7-core GPU); kernel_geomean = cumulative geometric-mean kernel speed-up over the 5 real shapes vs v0",
           "hardware": "MacBook Air M1, 8 GB, 7-core GPU, macOS 13.0",
           "dates": "10-12 Dec 2026",
           "baseline": round(base, 2),
           "steps": steps, "attempts": attempts, "refs": REFS}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}: {len(steps)} steps, {len(attempts)} attempts")


if __name__ == "__main__":
    main()
