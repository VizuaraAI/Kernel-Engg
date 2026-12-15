"""Rebuild lab/SCOREBOARD.md from lab/scoreboard.json and one run of the entry.

    python3 harness/scoreboard.py results/okc_check_r11_router.json --entry kernels/r11_router.py

The run is either an `okc check` record (the real judge) or a harness/judge.py result (its speedup_judge numbers and
the first listed file are used). Every shape's SGLang and best-now times are replaced by that run's, so the board
always shows one run of one file; floors, targets and owners stay as they are in scoreboard.json.
"""
import argparse
import json
import math
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOADS = ["decode 1", "verify 1", "decode 16", "decode 32", "verify 16", "verify 32"]  # m 1, 8, 16, 32, 128, 256


def shapes_from_run(path):
    d = json.load(open(path))
    if "result" in d and "records" in d["result"]:
        out = {}
        for x in d["result"]["records"]:
            if x.get("event") == "benchmark":
                c = x["case"]
                out[(c["layer"], c["m"])] = (x["baseline_ns"] / 1e3, x["median_ns"] / 1e3)
        return out, d["result"]["speedup"], "okc check " + d.get("id", "")[:12]
    res = d["results"][0]
    out = {(r["layer"], r["m"]): (r["sglang_us_judge"], r["ours_us_judge"]) for r in res["shapes"]}
    return out, res["speedup_judge"], "judge.py " + os.path.basename(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--entry", required=True)
    ap.add_argument("--source", default=None, help="label for the best-now column (default: the entry's name)")
    a = ap.parse_args()
    sb_path = os.path.join(ROOT, "lab", "scoreboard.json")
    sb = json.load(open(sb_path))
    run, speedup, label = shapes_from_run(a.run)
    src = a.source or os.path.basename(a.entry)[:-3]
    for s in sb["shapes"]:
        sg, ours = run[(s["layer"], s["m"])]
        s["sglang_us"], s["best_us"], s["best_source"] = round(sg, 2), round(ours, 2), src
    by_load = {}
    for s in sb["shapes"]:                        # a shape already faster than its target keeps its time (measure 12:30)
        L = by_load.setdefault(s["load"], [0.0, 0.0, 0.0, 0.0])
        L[0] += s["sglang_us"]
        L[1] += s["best_us"]
        L[2] += min(s["best_us"], s["target_us"])
        L[3] += min(s["best_us"], s.get("target12_us") or s["target_us"])
    geo = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
    sb.update({"updated": time.strftime("%Y-%m-%d %H:%M"), "source_run": os.path.relpath(a.run, ROOT),
               "entry_file": a.entry, "entry_speedup": round(speedup, 4),
               "score_if_all_targets_met": round(geo([L[0] / L[2] for L in by_load.values()]), 3),
               "score_if_all_12bit_targets_met": round(geo([L[0] / L[3] for L in by_load.values()]), 3)})
    json.dump(sb, open(sb_path, "w"), indent=1)

    rows = []
    for s in sorted(sb["shapes"], key=lambda s: (s["m"], ["qkv_gate", "o", "pooler", "unpooler", "router"].index(s["layer"]))):
        t12 = s.get("target12_us")
        rows.append(f"| {s['layer']} | {s['m']} | {s['owner']} | {s['sglang_us']:.2f} | {s['best_us']:.2f} | "
                    f"{s['sglang_us'] / s['best_us']:.3f} | {s['floor_us']:.1f} | {s['target_us']:.2f} | "
                    f"{s['best_us'] - s['target_us']:+.2f} | " + (f"{t12:.2f} | {s['best_us'] - t12:+.2f} |" if t12 else "- | - |"))
    loads = []
    for name in LOADS:
        L = by_load[name]
        loads.append(f"| {name} | {L[0] * 62:.0f} | {L[1] * 62:.0f} | {L[0] / L[1]:.3f} | {L[0] / L[2]:.3f} | {L[0] / L[3]:.3f} |")
    md = f"""# Scoreboard

Entry: `{a.entry}`, **{speedup:.3f}× SGLang** ({label}). Board #1: **{sb['board_top']:.3f}×**.
If every shape reached its 16-bit target below, the score would be **{sb['score_if_all_targets_met']:.2f}×**; at the 12-bit targets
(lossless 12-bit weights, BF16 layers) **{sb['score_if_all_12bit_targets_met']:.2f}×**. Targets are measure's (notebook 14:05): the measured
pure read of the shape's bytes plus an epilogue allowance (plus the decoder at 12 bits), or the compute floor at the
clock the H200 holds under full tensor load (1.62 GHz, ~876 TFLOP/s; gemm 13:30), whichever is higher. A bare BF16 read
of every shape gives only x1.577, so BF16 alone cannot pass the board's top score; 11-bit weights would lift the
ceiling to ~x1.76 (10.5 bits ~x1.80).

Times are µs per shape from that one run, with the judge's own replay-cost subtraction (2·one − two per shape, ~4.1 µs).
Rebuilt by `harness/scoreboard.py` ({sb['updated']}); the coordinator reruns it after each merged entry's check.

| layer | tokens | owner | SGLang | best now | speedup | floor | target 16-bit | gap | target 12-bit | gap at 12 bits |
|---|---|---|---|---|---|---|---|---|---|---|
""" + "\n".join(rows) + """

| load | SGLang µs/step | ours | speedup | speedup at 16-bit targets | speedup at 12-bit targets |
|---|---|---|---|---|---|
""" + "\n".join(loads) + "\n"
    open(os.path.join(ROOT, "lab", "SCOREBOARD.md"), "w").write(md)
    print(f"wrote lab/SCOREBOARD.md: entry x{speedup:.4f}, at targets x{sb['score_if_all_targets_met']}")


if __name__ == "__main__":
    main()
