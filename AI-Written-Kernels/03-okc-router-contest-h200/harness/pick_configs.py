"""Fill the CONFIG tables of rungs 8 and 9 from the sweeps.

    python3 harness/pick_configs.py

Rung 8 (our kernels on every shape):
  BF16 layers, 1-32 tokens   the best block-per-rows config (sweeps of r10_cta)
  router, 1-32 tokens        the best stream-K config (sweep of r08_tuned, path "tc")
  128 and 256 tokens         the best Triton config (sweeps of r08_tuned, path "triton")
Rung 9 (the faster of ours and SGLang's call, shape by shape):
  rung 8's choice when its swept speedup is at least MARGIN, else the cuBLAS call SGLang makes.
"""

import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
MARGIN = 1.02          # a win smaller than the judge's own +-1.5% interval is not a win


def rows_of(pattern):
    out = {}
    for p in sorted(glob.glob(os.path.join(R, pattern))):
        for row in json.load(open(p))["rows"]:
            good = [c for c in row["configs"] if c.get("ok")]
            if good:
                out.setdefault((row["layer"], row["m"]), []).extend(good)
    return out


def best(cands, path=None):
    c = [x for x in cands if path is None or x["cfg"]["path"] == path]
    return max(c, key=lambda x: x["speedup"]) if c else None


def main():
    r08 = rows_of("sweep_*_r08_tuned.json")
    cta = rows_of("sweep_*_r10_cta.json")
    shapes = json.load(open(os.path.join(ROOT, "problem", "benchmarks.json")))["benchmarks"]
    c8, c9, report = {}, {}, []
    for s in shapes:
        key = (s["layer"], s["m"])
        if s["m"] <= 32:
            pick = best(r08.get(key, []), "tc") if s["layer"] == "router" else best(cta.get(key, []), "cta")
        else:
            pick = best(r08.get(key, []), "triton")
        if pick is None:
            raise SystemExit(f"no swept config for {key}")
        c8[key] = pick["cfg"]
        ours = pick["speedup"] >= MARGIN
        c9[key] = pick["cfg"] if ours else {"path": "cublas"}
        report.append(f"{s['layer']:9s} m {s['m']:3d}  rung 8: x{pick['speedup']:.3f} {pick['cfg']}  ->  rung 9: "
                      f"{'ours' if ours else 'cuBLAS'}")
    for fname, table in (("r08_blocks.py", c8), ("r09_final.py", c9)):
        path = os.path.join(ROOT, "kernels", fname)
        src = open(path).read()
        lines = ["CONFIG = {       # (layer, m) -> config, from the sweeps (harness/pick_configs.py)"]
        for (layer, m), cfg in sorted(table.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            lines.append(f"    ({layer!r}, {m}): {cfg!r},")
        lines.append("}")
        start = src.index("\nCONFIG = {") + 1
        end = src.index("\n}\n", start) + 3 if not src[start:].startswith("CONFIG = {}") else src.index("\n", start) + 1
        src = src[:start] + "\n".join(lines) + "\n" + src[end:]
        open(path, "w").write(src)
        compile(src, fname, "exec")
    print("\n".join(report))
    print(f"rung 9 runs our kernel on {sum(1 for v in c9.values() if v['path'] != 'cublas')} of {len(c9)} shapes")


if __name__ == "__main__":
    main()
