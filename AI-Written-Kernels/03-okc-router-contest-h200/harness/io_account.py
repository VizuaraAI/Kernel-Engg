"""The IO account of a profiled file: bytes moved at each memory level against W, per shape (coordinator's tool).

    python3 harness/io_account.py results/prof_<stamp>_<names>.json [--file <name>]

Reads a harness/profile.py result (its JSON and the raw ncu CSV beside it; the IO counters are in profile.py's
defaults since 28 Oct 12:55). Per shape, summed over the shape's kernels:
  W16    the layer's weights at their given width (BF16, FP32 for the router; the unpooler's 1,024-row slice at m <= 8),
         so a 12-bit path shows DRAM / W16 near 0.75
  DRAM   bytes read from HBM
  L2>SM  bytes the SMs requested from L2 (lts__t_sectors_srcunit_tex_op_read, TMA included). Do not use the plain
         lts__t_sectors_op_read: reads homed in the far L2 partition are counted twice there (~1.55x even at m 1)
  L1ld   bytes requested by global loads at L1 (LSU only; TMA kernels show ~0)
  L2wr   bytes written to L2 (stores, reductions, atomics: split-k partials, outputs)
and, for the longest kernel: DRAM / L2 / L1 throughput in % of peak, L1 hit rate, tensor-pipe activity, achieved
occupancy, the top stalls. Use nsys durations (the profile's timeline) for time, ncu for why.
"""

import argparse
import collections
import csv
import json
import os

LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
          "router": (256, 8192)}


def num(row, idx, key):
    try:
        return float(row[idx[key]].replace(",", ""))
    except (KeyError, ValueError, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("profile_json")
    ap.add_argument("--file", default=None, help="which profiled file (default: the first)")
    a = ap.parse_args()
    d = json.load(open(a.profile_json))
    f = next(x for x in d["files"] if a.file is None or x["name"] == a.file)
    stem = a.profile_json[:-len(".json")]
    tag = f["name"].replace("/", "_")
    csv_path = next((p for p in (f"{stem}_{tag}.csv", f"{stem}.csv") if os.path.exists(p)), None)
    rows = list(csv.reader(open(csv_path))) if csv_path else []
    idx = {h: i for i, h in enumerate(rows[0])} if rows else {}
    data = [r for r in rows[2:] if len(r) == len(rows[0])] if rows else []
    if "lts__t_sectors_srcunit_tex_op_read.sum" not in idx:
        print("note: this profile lacks the IO counters (profiled before 28 Oct 12:55): only DRAM is accounted")
    print(f"{f['name']}  ({csv_path})")
    print(f"{'m':>4} {'layer':9s} {'jdg us':>6} {'k':>1} {'W16 MB':>6} {'x MB':>5} {'DRAM/W':>6} {'L2>SM/W':>7} {'L1ld/W':>6} "
          f"{'L2wr MB':>7} {'DRAM%':>5} {'L2%':>4} {'L1%':>4} {'L1hit':>5} {'TC%':>4} {'occ':>4}  top stalls | kernels")
    for s in sorted(f["shapes"], key=lambda s: (s["m"], list(LAYERS).index(s["layer"]))):
        m, layer = s["m"], s["layer"]
        n, k = LAYERS[layer]
        if layer == "unpooler" and m <= 8:
            n = 1024
        w16 = n * k * (4 if layer == "router" else 2)
        xb = m * k * 2
        agg = collections.Counter()
        for kern in s["kernels"]:
            agg["dram"] += kern.get("dram_read_bytes") or 0
            r = data[kern["id"]] if kern["id"] < len(data) else None
            if r is None:
                continue
            for key, name in (("lts__t_sectors_srcunit_tex_op_read.sum", "l2sm"), ("lts__t_sectors_op_write.sum", "l2wr"),
                              ("lts__t_sectors_op_red.sum", "l2wr"), ("lts__t_sectors_op_atom.sum", "l2wr")):
                v = num(r, idx, key)
                agg[name] += (v or 0) * 32
            agg["l1ld"] += num(r, idx, "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum") or 0
        main_k = max(s["kernels"], key=lambda kk: kk.get("duration_us") or 0) if s["kernels"] else {}
        r = data[main_k["id"]] if main_k and main_k["id"] < len(data) else None
        pct = lambda key: (num(r, idx, key) or 0) if r else 0
        stalls = ", ".join(f"{a} {b:.0f}" for a, b in (main_k.get("top_stalls") or [])[:2])
        names = " + ".join(kk["short"][:34] for kk in s["kernels"])
        print(f"{m:4d} {layer:9s} {s.get('judge_style_us') or 0:6.2f} {len(s['kernels']):1d} {w16 / 1e6:6.1f} {xb / 1e6:5.2f} "
              f"{agg['dram'] / w16:6.2f} {agg['l2sm'] / w16:7.2f} {agg['l1ld'] / w16:6.2f} {agg['l2wr'] / 1e6:7.1f} "
              f"{main_k.get('dram_pct') or 0:5.0f} {pct('lts__throughput.avg.pct_of_peak_sustained_elapsed'):4.0f} "
              f"{pct('l1tex__throughput.avg.pct_of_peak_sustained_elapsed'):4.0f} {pct('l1tex__t_sector_hit_rate.pct'):5.0f} "
              f"{main_k.get('tensor_pct') or 0:4.0f} {main_k.get('occ_achieved_pct') or 0:4.0f}  {stalls} | {names}")


if __name__ == "__main__":
    main()
