"""Append one ledger row per kernel per judge run to lab/outer_ledger.jsonl (outer round, 14 Dec 2026).

    python3 harness/outer_ledger.py results/<stamp>_<names>.json [tag]

Row: {date, result_file, kernel, speedup, speedup_judge, per_load, per_shape_us, tag, est_cost_usd}.
Cost estimate: wall_s on one H200 at $4.54/h (modal list price used by the lab's briefs).
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LEDGER = os.path.join(ROOT, "lab", "outer_ledger.jsonl")


def main(path, tag="outer:o1"):
    d = json.load(open(path))
    wall = d.get("wall_s", 0.0)
    cost = round(wall / 3600 * 4.54, 2)
    rows = []
    for r in d["results"]:
        if "speedup" not in r:
            rows.append({"date": os.path.basename(path)[:15], "result_file": os.path.basename(path),
                         "kernel": r["name"], "error": (r.get("error") or "")[:300], "tag": tag,
                         "est_cost_usd_run": cost})
            continue
        loads = {k: round(v["speedup"], 4) for k, v in r["loads"].items()}
        shapes = {f"{s['layer']}_m{s['m']}": round(s["ours_us_judge"], 2) for s in r["shapes"]}
        rows.append({"date": os.path.basename(path)[:15], "result_file": os.path.basename(path),
                     "kernel": r["name"], "speedup": round(r["speedup"], 4),
                     "speedup_judge": round(r["speedup_judge"], 4), "per_load": loads,
                     "per_shape_us_judge": shapes, "all_checks_ok": r.get("all_checks_ok"),
                     "tests_pass": all(t["ok"] for t in r.get("tests", [])) if r.get("tests") else None,
                     "tag": tag, "est_cost_usd_run": cost})
    with open(LEDGER, "a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    for row in rows:
        print(row.get("kernel"), row.get("speedup_judge", row.get("error", "?")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "outer:o1")
