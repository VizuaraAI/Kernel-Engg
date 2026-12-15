"""Pick the fastest judged configuration from the auto_*.json files in a folder; print its -D settings."""
import glob, json, sys
best = None
for path in sorted(glob.glob(sys.argv[1] + "/auto_*.json")):
    run = json.load(open(path))["runs"][0]
    if not run["judge"]["passed"] or "time" not in run:
        continue
    times = [run["time"]["pipelined_call_us"]] + run.get("repeats", [])
    mean = sum(times) / len(times)
    d = run["info"]["defs"]
    if best is None or mean < best[0]:
        best = (mean, f"OPT={d.get('OPT', 31)} UNROLL={d.get('UNROLL', 1)} DOT={d.get('DOT', 1)}")
print(best[1])
