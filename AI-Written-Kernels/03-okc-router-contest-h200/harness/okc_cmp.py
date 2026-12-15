"""Compare two okc check records shape by shape (judge us) and print both scores."""
import json, sys
def load(p):
    d = json.load(open(p))
    r = d["result"]
    rows = {}
    for x in r["records"]:
        if x.get("event") == "benchmark":
            c = x["case"]
            rows[(c["m"], c["layer"])] = (x["baseline_ns"] / 1e3, x["median_ns"] / 1e3, x["speedup"], x.get("status"))
    tests = [x for x in r["records"] if x.get("event") == "test"]
    return d, r, rows, tests
da, ra, A, ta = load(sys.argv[1])
db, rb, B, tb = load(sys.argv[2])
print(f"A {sys.argv[1].split('/')[-1]}: x{ra['speedup']:.4f} CI {ra.get('speedup_ci')} passed={ra.get('passed')} tests {sum(t.get('status')=='pass' for t in ta)}/{len(ta)} id {da.get('id')}")
print(f"B {sys.argv[2].split('/')[-1]}: x{rb['speedup']:.4f} CI {rb.get('speedup_ci')} passed={rb.get('passed')} tests {sum(t.get('status')=='pass' for t in tb)}/{len(tb)} id {db.get('id')}")
print(f"{'m':>4} {'layer':9s} {'SGL A':>7} {'A us':>7} {'SGL B':>7} {'B us':>7} {'B-A':>6}")
for k in sorted(A):
    a, b = A[k], B.get(k)
    if b:
        print(f"{k[0]:4d} {k[1]:9s} {a[0]:7.2f} {a[1]:7.2f} {b[0]:7.2f} {b[1]:7.2f} {b[1]-a[1]:+6.2f} {b[3]}")
