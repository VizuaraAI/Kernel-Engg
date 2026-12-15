"""Nsight Compute profiles of muse_bf16_proj kernel files on a Modal H200, in SGLang's image (the judge's).

    MODAL_PROFILE=rajatdandekar python3 harness/profile.py r10_cluster --only m1,router
    MODAL_PROFILE=rajatdandekar python3 harness/profile.py baseline r10_cluster --only m128:qkv_gate,m256:pooler
    MODAL_PROFILE=rajatdandekar python3 harness/profile.py lab/gemm/g01 --only m128,m256 --full

Names: `baseline` (or `sglang`) is problem/baseline.py, SGLang's kernels; anything else is kernels/<name>.py.
--only: a comma list like judge.py's (m<M> or a layer name; a shape is kept if any token matches), plus exact
shapes m<M>:<layer>. Without --only, all 30 scored shapes.

For every file, in one container:
  1. a timing pass without the profiler, judge-style: each shape captured as a CUDA graph (three warm-up calls
     first, as judge.py does), checked once against the reference, then replayed --reps times with a cold L2
     (a 1 GiB read before each replay). Reported: the raw replay median and the judge-style time, raw minus the
     real judge's replay cost 2 * one - two (graphs of one and two tiny kernels, measured per shape, about 4.1 us;
     the okc check of 28 Oct showed this is what the judge subtracts); raw - 4.4 (judge.py's) is kept too.
     This pass also compiles everything, so nothing compiles under the profiler.
  2. a profiling pass under ncu: the same graphs, and for each shape exactly one replay inside an NVTX range
     (--nvtx-include okc_profile/), so warm-ups, captures and input generation are never profiled. Each kernel
     node of the graph is one row (--graph-profiling node). --cache-control all (caches flushed before every
     pass, cold like the judge) and --clock-control none (Modal cannot lock clocks; clocks float as in the judge).

Per kernel launch: name, grid, block, cluster, registers per thread, shared memory per block, duration, DRAM bytes
read and written, DRAM throughput (% of peak, and GB/s), SM and tensor-pipe throughput, achieved and theoretical
occupancy, L2 hit rate, the top warp-stall reasons (share of the cycles between issued instructions), and ncu's
own advice (rules with estimated speedup) in the JSON. Per shape: the sum of kernel durations, the floor from
TASK.md (4.8 TB/s or 989 TFLOP/s), and the replay overhead (raw replay median - sum of kernel durations).

Writes results/prof_<stamp>_<names>.json and, per file, results/prof_<stamp>_<name>.csv (ncu's raw page: every
metric collected, one row per kernel, for grepping). --full collects ncu's full set and also saves the details
page as text (results/prof_<stamp>_<name>_details.txt). --calib adds the replay-cost micro-benchmarks (graphs of
1-8 tiny kernels, with and without the cold-L2 read, and the tiny kernel's ncu duration).

Between 1 and 2, a timeline pass under Nsight Systems (nsys, --cuda-graph-trace=node; --no-timeline skips it):
every kernel's real duration inside judge-style replays, the gaps between kernels, and the launch gap after the
1 GiB read (saved as results/prof_<stamp>_<name>_nsys.csv). Use these durations to account for time: the
judge-style time equals the in-graph span. ncu's own durations run about 1.6 us long for one kernel and about 2x
long for a graph's second kernel (cuBLAS split-k reduce, SGLang's router above 8 tokens), because ncu flushes the
caches and serializes before every kernel; use ncu for why a kernel is slow, nsys for how long it takes.
--no-ncu runs only passes 1 and the timeline.
"""

import csv
import io
import json
import os
import re
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
IMAGE = "lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a"   # judge.py's
FIXED_US = 4.4          # judge.py's default replay cost (reproduces the judge's 4,830.8 us SGLang step time)
HW = {"hbm_bytes_per_s": 4.8e12, "bf16_dense_flops_per_s": 989e12}

image = (
    modal.Image.from_registry(IMAGE)
    .env({"TORCH_EXTENSIONS_DIR": "/cache/torch_ext", "TRITON_CACHE_DIR": "/cache/triton",
          "TORCH_CUDA_ARCH_LIST": "9.0"})
    .add_local_dir(os.path.join(ROOT, "problem"), "/okc/problem")
    .add_local_dir(os.path.join(ROOT, "kernels"), "/okc/kernels")
)
app = modal.App("okc-bf16-profile", image=image)
cache = modal.Volume.from_name("okc-bf16-cache", create_if_missing=True)   # the compile cache judge.py uses

SECTIONS = ["SpeedOfLight", "LaunchStats", "Occupancy", "WarpStateStats", "MemoryWorkloadAnalysis", "SchedulerStats"]
METRICS = ["dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sector_hit_rate.pct", "sm__cycles_active.avg",
           "sm__cycles_elapsed.avg", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
           "gpc__cycles_elapsed.avg.per_second", "dram__cycles_elapsed.avg.per_second",
           # the IO account (harness/io_account.py): bytes the SMs pull from L2 (TMA included; lts__t_sectors_op_read
           # also counts far-partition reads twice), L1 global-load bytes and hit rate, L2 writes, pipe throughputs
           "lts__t_sectors_op_read.sum", "lts__t_sectors_op_write.sum", "lts__t_sectors_op_red.sum",
           "lts__t_sectors_op_atom.sum", "lts__t_sectors_srcunit_tex_op_read.sum",
           "l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_sector_hit_rate.pct",
           "lts__throughput.avg.pct_of_peak_sustained_elapsed", "l1tex__throughput.avg.pct_of_peak_sustained_elapsed",
           "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "sm__throughput.avg.pct_of_peak_sustained_elapsed"]
STALL_RE = re.compile(r"^smsp__average_warps_issue_stalled_(.+)_per_issue_active\.ratio$")

# --------------------------------------------------------------------------------------------- the target program
# Runs in its own process, under ncu or not. argv: spec.json mode, mode = time | profile.
TARGET = r'''
import sys
# This file's container also holds harness/profile.py as /root/profile.py, which would shadow the standard library's
# `profile` (cProfile imports it, and torch._dynamo imports cProfile): keep /root and the cwd off the path.
sys.path[:] = [p for p in sys.path if p.rstrip("/") not in ("/root", "", ".")]
import importlib.util, json, os, statistics, time
import torch
spec = json.load(open(sys.argv[1])); mode = sys.argv[2]
sys.path.insert(0, "/okc/problem")
import reference

def emit(obj):
    print("OKC_JSON " + json.dumps(obj), flush=True)

weights = reference.generate_weights(reference.WEIGHTS_SEED)
t0 = time.time()
ms = importlib.util.spec_from_file_location(spec["modname"], spec["path"])
mod = importlib.util.module_from_spec(ms)
ms.loader.exec_module(mod)
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
emit({"event": "prepared", "seconds": round(time.time() - t0, 1)})

def capture(data):
    for _ in range(3):
        mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    return g, out

def tiny_graph(k):
    t = torch.zeros(1, device="cuda")
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(k):
            t.add_(1)
    torch.cuda.synchronize()
    return g, t

if mode == "time":
    flush_buf = torch.empty(2**30 // 2, dtype=torch.bfloat16, device="cuda").normal_()
    flush_out = torch.empty((), dtype=torch.float32, device="cuda")
    def flush():
        torch.sum(flush_buf, dim=0, dtype=torch.float32, out=flush_out)
    def replay_us(g, cold=True):
        if cold:
            flush()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        if g is not None:
            g.replay()
        b.record(); b.synchronize()
        return a.elapsed_time(b) * 1000
    def stats(ts):
        ts = sorted(ts)
        return {"median": statistics.median(ts), "min": ts[0], "p10": ts[len(ts) // 10], "p90": ts[(9 * len(ts)) // 10],
                "n": len(ts)}
    g0, _ = tiny_graph(1)
    g2t, _ = tiny_graph(2)
    for _ in range(5):
        replay_us(g0); replay_us(g2t)
    emit({"event": "fixed", **stats([replay_us(g0) for _ in range(200)])})     # judge.py's fixed-cost measurement
    if spec.get("calib"):
        cal = {"events_only_cold": stats([replay_us(None) for _ in range(200)]),
               "events_only_warm": stats([replay_us(None, cold=False) for _ in range(200)])}
        for k in (1, 2, 3, 4, 8):
            gk, _ = tiny_graph(k)
            replay_us(gk)
            cal[f"tiny{k}_cold"] = stats([replay_us(gk) for _ in range(200)])
            cal[f"tiny{k}_warm"] = stats([replay_us(gk, cold=False) for _ in range(200)])
        emit({"event": "calib", **cal})
    for s in spec["shapes"]:
        data = reference.generate_input(s["m"], s["layer"], s["seed"])
        g, out = capture(data)
        g.replay(); torch.cuda.synchronize()
        ok, msg = reference.check_implementation(data, out, weights)
        replay_us(g)
        ts = [replay_us(g) for _ in range(spec["reps"])]
        one = statistics.median(replay_us(g0) for _ in range(30))       # the judge's per-shape replay cost:
        two = statistics.median(replay_us(g2t) for _ in range(30))      # 2 * one - two
        emit({"event": "shape", "m": s["m"], "layer": s["layer"], "ok": bool(ok), "msg": msg[:300],
              "replay": stats(ts), "one": one, "two": two})
        del g, out
        torch.cuda.empty_cache()

if mode == "profile":
    nv = torch.cuda.nvtx
    for s in spec["shapes"]:
        data = reference.generate_input(s["m"], s["layer"], s["seed"])
        tag = f"m{s['m']}|{s['layer']}"
        if spec["eager"]:
            for _ in range(3):
                mod.kernel_fn(data, state)
            torch.cuda.synchronize()
            nv.range_push("okc_profile"); nv.range_push(tag)
            out = mod.kernel_fn(data, state)
            nv.range_pop(); nv.range_pop()
            torch.cuda.synchronize()
        else:
            g, out = capture(data)
            g.replay(); torch.cuda.synchronize()
            nv.range_push("okc_profile"); nv.range_push(tag)
            g.replay()                                   # the one call ncu records
            nv.range_pop(); nv.range_pop()
            torch.cuda.synchronize()
            del g
        emit({"event": "profiled", "tag": tag})
        del out
        torch.cuda.empty_cache()
    if spec.get("calib"):
        g1, _ = tiny_graph(1)
        g1.replay(); torch.cuda.synchronize()
        nv.range_push("okc_profile"); nv.range_push("calib|tiny"); g1.replay(); nv.range_pop(); nv.range_pop()
        torch.cuda.synchronize()

if mode == "timeline":
    # Under nsys: every graph is captured first, then each is replayed tl_reps times exactly as judge.py times it
    # (the 1 GiB read, an event, the replay, an event). The 1 GiB reads are the only kernels over 100 us, so the
    # trace after the first of them splits into replays.
    flush_buf = torch.empty(2**30 // 2, dtype=torch.bfloat16, device="cuda").normal_()
    flush_out = torch.empty((), dtype=torch.float32, device="cuda")
    graphs = []
    for s in spec["shapes"]:
        data = reference.generate_input(s["m"], s["layer"], s["seed"])
        g, out = capture(data)
        g.replay()
        graphs.append((f"m{s['m']}|{s['layer']}", g, (out, data)))   # keep x alive: the graph reads it
    if spec.get("calib"):
        for k in (1, 2, 4):
            gk, tk = tiny_graph(k)
            gk.replay()
            graphs.append((f"calib|tiny{k}", gk, tk))
    torch.cuda.synchronize()
    order = []
    for tag, g, out in graphs:
        for _ in range(spec["tl_reps"]):
            torch.sum(flush_buf, dim=0, dtype=torch.float32, out=flush_out)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); b.synchronize()
        order.append(tag)
    emit({"event": "timeline", "order": order, "reps": spec["tl_reps"]})
'''


# ------------------------------------------------------------------------------------------------ parsing helpers
def _num(v):
    v = (v or "").replace(",", "").strip()
    if v in ("", "n/a", "N/A"):
        return None
    try:
        return float(v)
    except ValueError:
        return v


def _short_name(name):
    """'void ns::kern<1, 2>(int, float *)' -> 'ns::kern<1,2>'."""
    n = name[5:] if name.startswith("void ") else name
    depth = 0
    for i, ch in enumerate(n):
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        elif ch == "(" and depth == 0:
            n = n[:i]
            break
    return n.replace(", ", ",").replace("(int)", "").replace("(bool)", "")


def parse_raw(text):
    """ncu --page raw --csv --print-units base -> list of {column: value} (numbers as floats)."""
    rows = list(csv.reader(io.StringIO(text)))
    i = next((k for k, r in enumerate(rows) if r and r[0] == "ID"), None)
    if i is None:
        return []
    hdr, out = rows[i], []
    for r in rows[i + 2:]:                       # row i + 1 holds the units
        if len(r) != len(hdr):
            continue
        rec = {}
        for h, v in zip(hdr, r):
            rec[h] = v if h in ("Kernel Name", "Block Size", "Grid Size", "Process Name", "Host Name") or \
                h.startswith(("thread Domain", "Id:Domain")) else _num(v)
        out.append(rec)
    return out


def parse_rules(text):
    """ncu --page details --csv -> {ID: [rule, ...]} for rules that carry advice."""
    rules = {}
    try:
        for r in csv.DictReader(io.StringIO(text)):
            if not r.get("Rule Name") or r.get("Rule Type") not in ("OPT", "WRN"):
                continue
            rules.setdefault(int(_num(r["ID"])), []).append({
                "rule": r["Rule Name"], "type": r["Rule Type"], "speedup_pct": _num(r.get("Estimated Speedup")),
                "text": " ".join((r.get("Rule Description") or "").split())[:400]})
    except Exception:
        pass
    return rules


def parse_timeline(text, order, reps):
    """nsys stats cuda_gpu_trace CSV -> {tag: per-replay medians}: launch gap after the 1 GiB read, span from the
    first kernel's start to the last one's end, each kernel's duration and the gaps between kernels."""
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        start = next((r[k] for k in r if k and k.startswith("Start")), None)
        dur = next((r[k] for k in r if k and k.startswith("Duration")), None)
        if start is None or dur is None:
            continue
        rows.append({"start": float(_num(start)), "dur": float(_num(dur)), "name": r.get("Name", ""),
                     "grid": f"({r.get('GrdX', '')},{r.get('GrdY', '')},{r.get('GrdZ', '')})"})
    rows.sort(key=lambda x: x["start"])
    first = next((i for i, x in enumerate(rows) if x["dur"] > 100e3), None)
    if first is None:
        return {"error": "no 1 GiB read found in the trace"}
    segs, cur = [], None
    for x in rows[first:]:
        if x["dur"] > 100e3:                         # a 1 GiB read: a new replay starts after it
            cur = {"flush_end": x["start"] + x["dur"], "k": []}
            segs.append(cur)
        else:
            cur["k"].append(x)
    if len(segs) < len(order) * reps:
        return {"error": f"{len(segs)} replays in the trace, expected {len(order) * reps}"}
    segs = segs[-len(order) * reps:]                 # the timed replays end the process; earlier segments are set-up
    for sg in segs:                                  # the next 1 GiB read starts with a small memset after the host
        while len(sg["k"]) >= 2:                     # wakes from the sync (> 5 us later): it is not part of the replay
            a, b = sg["k"][-2], sg["k"][-1]
            if b["start"] - (a["start"] + a["dur"]) > 5e3:
                sg["k"].pop()
            else:
                break
    med = lambda v: sorted(v)[len(v) // 2]           # noqa: E731
    out = {}
    for i, tag in enumerate(order):
        ss = [s for s in segs[i * reps:(i + 1) * reps] if s["k"]]
        if not ss:
            out[tag] = {"error": "no kernels"}
            continue
        nk = med([len(s["k"]) for s in ss])
        ss = [s for s in ss if len(s["k"]) == nk]
        out[tag] = {
            "n_kernels": nk, "replays": len(ss),
            "launch_gap_us": med([(s["k"][0]["start"] - s["flush_end"]) / 1e3 for s in ss]),
            "span_us": med([(s["k"][-1]["start"] + s["k"][-1]["dur"] - s["k"][0]["start"]) / 1e3 for s in ss]),
            "kernels": [{"name": _short_name(ss[0]["k"][j]["name"]), "grid": ss[0]["k"][j]["grid"],
                         "us": med([s["k"][j]["dur"] / 1e3 for s in ss])} for j in range(nk)],
            "gaps_us": [med([(s["k"][j + 1]["start"] - s["k"][j]["start"] - s["k"][j]["dur"]) / 1e3 for s in ss])
                        for j in range(nk - 1)],
        }
    return out


def nvtx_tag(rec):
    col = next((k for k in rec if k.startswith("thread Domain")), None)
    names = re.findall(r'<default domain>:([^:"]*):', rec.get(col) or "")
    names = [n for n in names if n != "okc_profile"]
    return names[-1] if names else None


def kernel_row(rec, rules):
    g = lambda k: rec.get(k)                                          # noqa: E731
    stalls = {m.group(1): rec[k] for k in rec for m in [STALL_RE.match(k)] if m and isinstance(rec[k], float)}
    total = sum(stalls.values()) or None
    top = sorted(((k, v) for k, v in stalls.items() if k != "selected"), key=lambda kv: -kv[1])[:3]
    dur_ns = g("gpu__time_duration.sum")
    rd, wr = g("dram__bytes_read.sum"), g("dram__bytes_write.sum")
    smem = (g("launch__shared_mem_per_block_static") or 0) + (g("launch__shared_mem_per_block_dynamic") or 0)
    cl = [int(g(f"launch__cluster_dim_{a}") or 0) for a in "xyz"]
    sm_act = g("sm__cycles_active.avg")
    sm_el = g("sm__cycles_elapsed.avg")
    return {
        "id": int(g("ID")), "name": g("Kernel Name"), "short": _short_name(g("Kernel Name") or ""),
        "grid": g("Grid Size"), "block": g("Block Size"), "cluster": cl if any(c > 1 for c in cl) else None,
        "regs": g("launch__registers_per_thread"), "smem_bytes": smem, "waves": g("launch__waves_per_multiprocessor"),
        "duration_us": dur_ns / 1000 if dur_ns else None,
        "dram_read_bytes": rd, "dram_write_bytes": wr,
        "dram_pct": g("gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed"),
        "dram_gbs": (rd + wr) / dur_ns if (rd is not None and wr is not None and dur_ns) else None,
        "mem_pct": g("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
        "sm_pct": g("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "tensor_pct": g("sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"),
        "sm_active_pct": 100 * sm_act / sm_el if (sm_act and sm_el) else None,
        "occ_achieved_pct": g("sm__warps_active.avg.pct_of_peak_sustained_active"),
        "occ_theoretical_pct": g("sm__maximum_warps_per_active_cycle_pct"),
        "occ_limits": {k: g(f"launch__occupancy_limit_{k}") for k in ("blocks", "registers", "shared_mem", "warps")},
        "l2_hit_pct": g("lts__t_sector_hit_rate.pct"),
        "cycles_per_issue": total,
        "stalls": {k: round(v, 3) for k, v in sorted(stalls.items(), key=lambda kv: -kv[1])},
        "top_stalls": [[k, round(100 * v / total, 1)] for k, v in top] if total else [],
        "sm_mhz": g("gpc__cycles_elapsed.avg.per_second") / 1e6 if g("gpc__cycles_elapsed.avg.per_second") else None,
        "dram_mhz": g("dram__cycles_elapsed.avg.per_second") / 1e6 if g("dram__cycles_elapsed.avg.per_second") else None,
        "rules": rules.get(int(g("ID")), []),
    }


# ----------------------------------------------------------------------------------------------------- on the GPU
@app.function(gpu="H200", timeout=3600, volumes={"/cache": cache})
def profile_remote(files, shapes, reps=30, eager=False, full=False, calib=False, no_time=False, keep_report=False,
                   extra_metrics="", timeline=True, tl_reps=10, no_ncu=False):
    import glob
    import shutil
    import subprocess

    t_start = time.time()

    def sh(cmd, timeout=1800):
        """Run, streaming the output; return (rc, text)."""
        env = dict(os.environ)
        env["PYTHONPATH"] = ":".join(p for p in env.get("PYTHONPATH", "").split(":") if p.rstrip("/") not in ("/root", "", "."))
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, cwd="/tmp",
                             env=env)
        lines = []
        for line in p.stdout:
            lines.append(line)
            if not line.startswith("OKC_JSON"):
                print("   " + line.rstrip()[:240], flush=True)
        p.wait(timeout=timeout)
        return p.returncode, "".join(lines)

    def events(text):
        return [json.loads(l[9:]) for l in text.splitlines() if l.startswith("OKC_JSON ")]

    ncu = shutil.which("ncu") or next(iter(sorted(glob.glob("/opt/nvidia/nsight-compute/*/ncu"))), None)
    nsys = shutil.which("nsys") or next(iter(sorted(glob.glob("/opt/nvidia/nsight-systems-cli/*/bin/nsys"))), None)
    smi = lambda: subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,"   # noqa: E731
                                  "temperature.gpu,power.draw,power.limit", "--format=csv,noheader"],
                                 capture_output=True, text=True).stdout.strip()
    out = {"gpu_start": smi(), "ncu": ncu, "nsys": nsys, "files": [], "pythonpath": os.environ.get("PYTHONPATH")}
    out["ncu_version"] = subprocess.run([ncu, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    print("GPU:", out["gpu_start"], "|", out["ncu_version"], flush=True)
    open("/tmp/okc_target.py", "w").write(TARGET)
    py = sys.executable

    for f in files:
        rec = {"name": f["name"], "path": f["path"], "shapes": [], "error": None}
        out["files"].append(rec)
        spec = {"path": f["path"], "modname": f"okc_prof_{re.sub(r'[^A-Za-z0-9_]', '_', f['name'])}",
                "shapes": shapes, "reps": reps, "eager": eager, "calib": calib, "tl_reps": tl_reps}
        sp = f"/tmp/spec_{len(out['files'])}.json"
        json.dump(spec, open(sp, "w"))
        timing = {}
        if not no_time:
            print(f"\n=== {f['name']}: timing pass ({len(shapes)} shapes, {reps} cold replays each)", flush=True)
            t0 = time.time()
            rc, text = sh([py, "/tmp/okc_target.py", sp, "time"])
            rec["time_pass_s"] = round(time.time() - t0, 1)
            for e in events(text):
                if e["event"] == "shape":
                    timing[(e["m"], e["layer"])] = e
                elif e["event"] in ("fixed", "calib", "prepared"):
                    rec[e["event"]] = {k: v for k, v in e.items() if k != "event"}
            if rc != 0:
                rec["error"] = "timing pass failed:\n" + text[-3000:]
                print(rec["error"], flush=True)
                continue
        tl = {}
        if timeline and nsys:
            print(f"\n=== {f['name']}: nsys timeline pass ({tl_reps} judge-style replays a shape)", flush=True)
            t0 = time.time()
            tlp = f"/tmp/tl_{len(out['files'])}"
            rc, text = sh([nsys, "profile", "--trace=cuda", "--cuda-graph-trace=node", "--sample=none",
                           "--cpuctxsw=none", "--force-overwrite=true", "-o", tlp, py, "/tmp/okc_target.py", sp,
                           "timeline"])
            ev = [e for e in events(text) if e["event"] == "timeline"]
            if rc == 0 and ev and os.path.exists(tlp + ".nsys-rep"):
                sh([nsys, "stats", "--report", "cuda_gpu_trace", "--format", "csv", "--force-export=true",
                    "--output", tlp, tlp + ".nsys-rep"])
                hits = sorted(glob.glob(tlp + "*cuda_gpu_trace*.csv"))
                tl_csv = open(hits[0]).read() if hits else ""
                tl = parse_timeline(tl_csv, ev[0]["order"], ev[0]["reps"]) if hits else \
                    {"error": "nsys stats wrote no csv"}
                rec["nsys_csv"] = tl_csv
            else:
                tl = {"error": "nsys pass failed:\n" + text[-2000:]}
            rec["timeline_pass_s"] = round(time.time() - t0, 1)
            if "error" in tl:
                print("timeline:", tl["error"][-500:], flush=True)
            rec["timeline_calib"] = {k: v for k, v in tl.items() if k.startswith("calib|")}
        if no_ncu:
            for s in shapes:
                t = timing.get((s["m"], s["layer"]), {})
                row = {"m": s["m"], "layer": s["layer"], "kernels": [], "n_kernels": 0, "kernel_us": 0.0, "dram_bytes": 0,
                       "floor_us": s["floor_us"], "ideal_bytes": s["ideal_bytes"]}
                tag = f"m{s['m']}|{s['layer']}"
                if tag in tl:
                    row["timeline"] = tl[tag]
                if t:
                    ov = 2 * t["one"] - t["two"] if "one" in t else FIXED_US
                row.update({"ok": t["ok"], "check": t["msg"], "replay_raw_us": t["replay"]["median"],
                            "replay": t["replay"], "judge_overhead_us": ov,
                            "judge_style_us": t["replay"]["median"] - ov,
                            "minus_4p4_us": t["replay"]["median"] - FIXED_US, "overhead_us": None})
                rec["shapes"].append(row)
            continue
        print(f"\n=== {f['name']}: ncu pass", flush=True)
        rep = f"/tmp/rep_{len(out['files'])}"
        cmd = [ncu, "--nvtx", "--nvtx-include", "okc_profile/", "--graph-profiling", "node",
               "--cache-control", "all", "--clock-control", "none", "-f", "-o", rep]
        if full:
            cmd += ["--set", "full"]
        else:
            for s in SECTIONS:
                cmd += ["--section", s]
        mets = METRICS + [m for m in extra_metrics.split(",") if m]
        cmd += ["--metrics", ",".join(mets)]
        t0 = time.time()
        rc, text = sh(cmd + [py, "/tmp/okc_target.py", sp, "profile"])
        if rc != 0 and "metric" in text.lower():
            print("ncu failed on a metric name; retrying with the sections only", flush=True)
            i = cmd.index("--metrics")
            cmd = cmd[:i] + cmd[i + 2:]
            rc, text = sh(cmd + [py, "/tmp/okc_target.py", sp, "profile"])
        rec["ncu_pass_s"] = round(time.time() - t0, 1)
        rec["ncu_cmd"] = " ".join(c for c in cmd if not c.startswith("/tmp/rep"))
        if rc != 0 or not os.path.exists(rep + ".ncu-rep"):
            rec["error"] = "ncu pass failed:\n" + text[-3000:]
            print(rec["error"], flush=True)
            continue
        raw = subprocess.run([ncu, "--import", rep + ".ncu-rep", "--page", "raw", "--csv", "--print-units", "base"],
                             capture_output=True, text=True).stdout
        det = subprocess.run([ncu, "--import", rep + ".ncu-rep", "--page", "details", "--csv", "--print-units", "base",
                              "--print-details", "all"], capture_output=True, text=True).stdout
        rec["raw_csv"] = raw
        if full:
            rec["details_txt"] = subprocess.run([ncu, "--import", rep + ".ncu-rep", "--page", "details",
                                                 "--print-details", "all"], capture_output=True, text=True).stdout
        if keep_report:
            rec["report_bytes"] = open(rep + ".ncu-rep", "rb").read()
        rules = parse_rules(det)
        kernels = [dict(kernel_row(r, rules), tag=nvtx_tag(r)) for r in parse_raw(raw)]
        for s in shapes + ([{"m": 0, "layer": "calib"}] if calib else []):
            tag = "calib|tiny" if s["layer"] == "calib" else f"m{s['m']}|{s['layer']}"
            ks = [k for k in kernels if k["tag"] == tag]
            t = timing.get((s["m"], s["layer"]), {})
            row = {"m": s["m"], "layer": s["layer"], "kernels": ks, "n_kernels": len(ks),
                   "kernel_us": sum(k["duration_us"] or 0 for k in ks),
                   "dram_bytes": sum((k["dram_read_bytes"] or 0) + (k["dram_write_bytes"] or 0) for k in ks)}
            if s["layer"] != "calib":
                row["floor_us"] = s["floor_us"]
                row["ideal_bytes"] = s["ideal_bytes"]
            if tag in tl:
                row["timeline"] = tl[tag]
            if t:
                ov = 2 * t["one"] - t["two"] if "one" in t else FIXED_US
                row.update({"ok": t["ok"], "check": t["msg"], "replay_raw_us": t["replay"]["median"],
                            "replay": t["replay"], "judge_overhead_us": ov,
                            "judge_style_us": t["replay"]["median"] - ov,
                            "minus_4p4_us": t["replay"]["median"] - FIXED_US,
                            "overhead_us": t["replay"]["median"] - row["kernel_us"]})
            rec["shapes"].append(row)
        print(f"=== {f['name']}: {len(kernels)} kernels profiled in {rec['ncu_pass_s']} s", flush=True)
    out["gpu_end"] = smi()
    out["seconds"] = round(time.time() - t_start, 1)
    cache.commit()
    return out


# -------------------------------------------------------------------------------------------------- on your laptop
def resolve(name):
    if name in ("baseline", "sglang"):
        return {"name": "baseline", "path": "/okc/problem/baseline.py"}
    n = name[:-3] if name.endswith(".py") else name
    n = n[len("kernels/"):] if n.startswith("kernels/") else n
    if not os.path.exists(os.path.join(ROOT, "kernels", n + ".py")):
        sys.exit(f"no such kernel file: kernels/{n}.py")
    return {"name": n, "path": f"/okc/kernels/{n}.py"}


def pick_shapes(only):
    sys.path.insert(0, os.path.join(ROOT, "problem"))
    bench = json.load(open(os.path.join(ROOT, "problem", "benchmarks.json")))["benchmarks"]
    layers = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096),
              "router": (256, 8192)}       # reference.LAYERS; reference.py imports torch, so it is not imported here

    def floor(m, layer):                   # reference.speed_of_light_ns
        n, k = layers[layer]
        n = 1024 if layer == "unpooler" and m <= 8 else n
        wb = 4 if layer == "router" else 2
        b = n * k * wb + m * k * 2 + m * n * wb
        return max(b / HW["hbm_bytes_per_s"], 2.0 * m * n * k / HW["bf16_dense_flops_per_s"]) * 1e6, b

    out = []
    for s in bench:
        if only:
            toks = only.split(",")
            keep = any(t == f"m{s['m']}" or t == s["layer"] or t in (f"m{s['m']}:{s['layer']}", f"{s['layer']}:m{s['m']}")
                       for t in toks)
            if not keep:
                continue
        fl, b = floor(s["m"], s["layer"])
        out.append({"m": s["m"], "layer": s["layer"], "seed": s["seed"], "floor_us": fl, "ideal_bytes": b})
    return out


def fmt(v, spec, none="-"):
    return none if v is None else format(v, spec)


def print_table(res):
    for f in res["files"]:
        print(f"\n######## {f['name']}  ({f['path']})")
        if f.get("error"):
            print("ERROR:", f["error"][-1500:])
        if f.get("fixed"):
            print(f"tiny-graph replay (judge.py's fixed cost): median {f['fixed']['median']:.2f} us; subtracting {FIXED_US}")
        for s in f["shapes"]:
            if s["layer"] == "calib":
                k = s["kernels"][0] if s["kernels"] else {}
                print(f"\ncalib: tiny add_ kernel, ncu duration {fmt(k.get('duration_us'), '.2f')} us")
                continue
            head = f"\n-- m {s['m']:3d} {s['layer']:9s} kernels {s['n_kernels']}  sum {s['kernel_us']:6.2f} us  " \
                   f"floor {s['floor_us']:5.2f} ({s['kernel_us'] / s['floor_us']:.2f}x)  DRAM {s['dram_bytes'] / 1e6:6.1f} MB " \
                   f"(ideal {s['ideal_bytes'] / 1e6:.1f})"
            if "replay_raw_us" in s:
                head += f"  | replay {s['replay_raw_us']:6.2f} raw, {s['judge_style_us']:6.2f} judge-style " \
                        f"(-{s.get('judge_overhead_us', FIXED_US):.2f}; -4.4: {s.get('minus_4p4_us', 0):.2f}), " \
                        f"overhead {fmt(s['overhead_us'], '.2f')}  {'ok' if s['ok'] else 'CHECK FAILED'}"
            print(head)
            t = s.get("timeline")
            if t and "span_us" in t:
                ks = " + ".join(f"{k['us']:.2f}" for k in t["kernels"])
                gs = (", gaps " + " + ".join(f"{g:.2f}" for g in t["gaps_us"])) if t["gaps_us"] else ""
                print(f"   nsys, judge-style replays: launch gap {t['launch_gap_us']:.2f} us after the 1 GiB read, "
                      f"span {t['span_us']:.2f} us = kernels {ks}{gs}")
            print(f"   {'kernel':44s} {'grid':>13s} {'block':>11s} {'clu':>4s} {'reg':>4s} {'smemKB':>6s} {'us':>6s} "
                  f"{'rd MB':>6s} {'wr MB':>5s} {'DRAM%':>5s} {'GB/s':>5s} {'SM%':>4s} {'TC%':>4s} {'occ%':>4s} "
                  f"{'(th)':>4s} {'L2hit':>5s}  top stalls (% of cycles per issue)")
            for k in s["kernels"]:
                cl = "x".join(str(c) for c in k["cluster"]) if k["cluster"] else "-"
                st = ", ".join(f"{n} {p:.0f}" for n, p in k["top_stalls"])
                print(f"   {k['short'][:44]:44s} {k['grid'].replace(' ', ''):>13s} {k['block'].replace(' ', ''):>11s} "
                      f"{cl:>4s} {fmt(k['regs'], '4.0f'):>4s} {fmt(k['smem_bytes'] / 1024, '6.1f'):>6s} "
                      f"{fmt(k['duration_us'], '6.2f'):>6s} {fmt(k['dram_read_bytes'] / 1e6 if k['dram_read_bytes'] is not None else None, '6.1f'):>6s} "
                      f"{fmt(k['dram_write_bytes'] / 1e6 if k['dram_write_bytes'] is not None else None, '5.2f'):>5s} "
                      f"{fmt(k['dram_pct'], '5.1f'):>5s} {fmt(k['dram_gbs'], '5.0f'):>5s} {fmt(k['sm_pct'], '4.0f'):>4s} "
                      f"{fmt(k['tensor_pct'], '4.0f'):>4s} {fmt(k['occ_achieved_pct'], '4.0f'):>4s} "
                      f"{fmt(k['occ_theoretical_pct'], '4.0f'):>4s} {fmt(k['l2_hit_pct'], '5.1f'):>5s}  {st}")
        for tag, t in sorted((f.get("timeline_calib") or {}).items()):
            if "span_us" in t:
                print(f"nsys {tag}: launch gap {t['launch_gap_us']:.2f} us, span {t['span_us']:.2f} us, kernels "
                      + " + ".join(f"{k['us']:.2f}" for k in t["kernels"]))
        if f.get("calib"):
            c = f["calib"]
            print("\nreplay-cost micro-benchmarks (median us, cold = 1 GiB read before each replay):")
            for k in sorted(c):
                print(f"   {k:20s} {c[k]['median']:6.2f}  (p10 {c[k]['p10']:.2f}, p90 {c[k]['p90']:.2f})")


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="+", help="kernel files under kernels/ (no .py), or baseline")
    ap.add_argument("--only", default=None, help="comma list of m<M>, layer names, or m<M>:<layer>")
    ap.add_argument("--reps", type=int, default=30, help="cold replays per shape in the timing pass")
    ap.add_argument("--eager", action="store_true", help="profile a direct kernel_fn call instead of a graph replay")
    ap.add_argument("--full", action="store_true", help="ncu --set full, and save the details page as text")
    ap.add_argument("--calib", action="store_true", help="add the replay-cost micro-benchmarks")
    ap.add_argument("--no-time", action="store_true", help="skip the timing pass")
    ap.add_argument("--keep-report", action="store_true", help="also save the .ncu-rep files (large)")
    ap.add_argument("--metrics", default="", help="extra ncu metrics, comma list")
    ap.add_argument("--no-timeline", action="store_true", help="skip the nsys timeline pass")
    ap.add_argument("--no-ncu", action="store_true", help="skip the ncu pass (timing and timeline only)")
    ap.add_argument("--tl-reps", type=int, default=10, help="judge-style replays a shape in the nsys timeline pass")
    a = ap.parse_args(argv)
    files = [resolve(n) for n in a.names]
    shapes = pick_shapes(a.only)
    if not shapes:
        sys.exit(f"--only {a.only} matches no scored shape")
    print(f"profiling {[f['name'] for f in files]} on {len(shapes)} shapes", flush=True)
    t0 = time.time()
    with modal.enable_output(), app.run():
        res = profile_remote.remote(files, shapes, a.reps, a.eager, a.full, a.calib, a.no_time, a.keep_report, a.metrics,
                                    not a.no_timeline, a.tl_reps, a.no_ncu)
    res["wall_s"] = round(time.time() - t0, 1)
    res["argv"] = argv
    stamp = time.strftime("%Y%m%d_%H%M%S")
    tag = "+".join(f["name"].replace("/", "_") for f in files)[:80]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    for f in res["files"]:
        nm = f["name"].replace("/", "_")
        if f.get("raw_csv"):
            open(os.path.join(ROOT, "results", f"prof_{stamp}_{nm}.csv"), "w").write(f.pop("raw_csv"))
        if f.get("nsys_csv"):
            open(os.path.join(ROOT, "results", f"prof_{stamp}_{nm}_nsys.csv"), "w").write(f.pop("nsys_csv"))
        if f.get("details_txt"):
            open(os.path.join(ROOT, "results", f"prof_{stamp}_{nm}_details.txt"), "w").write(f.pop("details_txt"))
        if f.get("report_bytes"):
            open(os.path.join(ROOT, "results", f"prof_{stamp}_{nm}.ncu-rep"), "wb").write(f.pop("report_bytes"))
    path = os.path.join(ROOT, "results", f"prof_{stamp}_{tag}.json")
    json.dump(res, open(path, "w"), indent=1)
    print_table(res)
    print(f"\nwrote {path}  (wall {res['wall_s']:.0f} s, {res['seconds']:.0f} s on the GPU, about "
          f"${res['seconds'] / 3600 * 4.54:.2f})")


if __name__ == "__main__":
    main(sys.argv[1:])
