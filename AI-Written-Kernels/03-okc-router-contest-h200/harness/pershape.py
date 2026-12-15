"""Per-shape judge-style us for every listing of a judge.py run, side by side, plus per-load speedups."""
import json, sys
d = json.load(open(sys.argv[1]))
res = d["results"]
names = [r["name"].split("/")[-1][:10] for r in res]
rows = {}
for li, r in enumerate(res):
    for s in r["shapes"]:
        key = (s["m"], s["layer"])
        rows.setdefault(key, {"sg": [], "us": {}})
        rows[key]["sg"].append(s["sglang_us_judge"])
        rows[key]["us"][li] = (s["ours_us_judge"], s["speedup_judge"], s["ci"])
print(f"{'m':>4} {'layer':9s} {'SGLang':>7} " + " ".join(f"{n+'#'+str(i):>13s}" for i, n in enumerate(names)))
for key in sorted(rows):
    v = rows[key]
    sg = sum(v["sg"]) / len(v["sg"])
    print(f"{key[0]:4d} {key[1]:9s} {sg:7.2f} " + " ".join(f"{v['us'][i][0]:6.2f} x{v['us'][i][1]:.3f}" for i in range(len(res))))
print()
loads = res[0]["loads"].keys()
for ld in loads:
    print(f"{ld:10s} " + " ".join(f"{(r['loads'][ld].get('speedup_judge') or r['loads'][ld].get('speedup')):.4f}" for r in res))
print("overall    " + " ".join(f"{r['speedup_judge']:.4f}" for r in res))
