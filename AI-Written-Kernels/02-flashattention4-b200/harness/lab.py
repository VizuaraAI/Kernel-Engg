#!/usr/bin/env python3
"""The fa4-rsi lab's one entry point (adapted from fa-rsi-lab/lab.py). Nothing here touches a GPU on this Mac; every
measurement is a call to the deployed Modal app `fa4-rsi` (workspace rajatdandekar).

    python3 lab.py eval <tree> --idea "plain words" [--source inner|<url>] [--mode full|smoke]   race vs control
    python3 lab.py profile <tree> --cell nc4096                                                  ncu, one call
    python3 lab.py status [-n 30]                                                                ledger and spend
    python3 lab.py newtree <dir>                                                                 copy of control
    python3 lab.py deploy | aa [--n 2] | confirm <tree> --idea ... --promote cNN_x --kind knob|port|new | final

A tree is a folder holding cute/*.py, a modified copy of flash_attn/cute from flash-attn-4 4.0.0b37. Only files that
differ from the stock copy in control/c00_fa4 are sent. Score = geometric mean over the scored cells of
control time / candidate time; above 1 is faster. A candidate with any wrong answer has no score.
"""
import argparse
import difflib
import fcntl
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ["MODAL_PROFILE"] = "rajatdandekar"            # this process only; the active profile is not changed
LAB = Path(__file__).resolve().parent
STOCK = LAB / "control" / "c00_fa4" / "cute"
LEDGER = LAB / "ledger"
CONTROL = LAB / "control"
APP = "fa4-rsi"
JUDGE_VERSION = "f1"
RATE_GPU = 6.70 / 3600        # $ per second: B200 $6.25/h + 4 cores + 32 GiB (Modal list prices, estimate)
RATE_CPU = 0.25 / 3600
STARTUP_S = 60                # billed seconds per call the function's own timer does not see (boot, idle tail;
                              # calibrated 10 Dec against `modal billing report`: 40 s undercounted by ~40%)


def cell(name, N, causal, B=1, H=32, kind="randn", **kw):
    return dict(name=name, B=B, H=H, N=N, D=128, causal=causal, kind=kind, **kw)


# Scored cells: Lecture 22's shape (batch 1, 32 heads, head dim 128, BF16): N 1k to 16k without mask, causal 2k/4k/16k.
SCORED = [cell("nc1024", 1024, False), cell("nc2048", 2048, False), cell("nc4096", 4096, False),
          cell("nc8192", 8192, False), cell("nc16384", 16384, False),
          cell("c2048", 2048, True), cell("c4096", 4096, True), cell("c16384", 16384, True)]
# Untimed correctness checks every eval must pass. `lse` ones also compare the log-sum-exp.
STRESS = [cell("x_peaky", 2048, False, kind="peaky", lse=1), cell("x_flat", 2048, False, kind="flat"),
          cell("x_bigv", 2048, True, kind="bigv"), cell("x_shift_pos", 2048, False, kind="shift_pos", lse=1),
          cell("x_shift_neg", 2048, True, kind="shift_neg", lse=1), cell("x_mixed", 3072, True, kind="mixed"),
          cell("x_mixed_nc", 3072, False, kind="mixed"), cell("x_dup", 2048, False, kind="dup"),
          cell("x_odd_tiles", 1100, False), cell("x_n1000", 1000, False), cell("x_n1500c", 1500, True),
          cell("x_n200c", 200, True), cell("x_n77", 77, False), cell("x_b4h8c", 1024, True, B=4, H=8),
          cell("x_b3h5", 640, False, B=3, H=5), cell("x_n4097c", 4097, True, lse=1),
          cell("x_cross_c_short_k", 1024, True, NK=600, lse=1), cell("x_cross_c_long_k", 700, True, NK=1500),
          cell("x_cross_nc", 500, False, NK=1300), cell("x_cross_c_tiny_k", 2048, True, NK=100, lse=1)]
SMOKE = [cell("nc2048", 2048, False), cell("c4096", 4096, True)]
SMOKE_CHECKS = [c for c in STRESS if c["name"] in ("x_peaky", "x_shift_neg", "x_mixed", "x_odd_tiles", "x_n1500c",
                                                   "x_n77", "x_cross_c_short_k")]
# Held out: never used in an eval; only when a candidate is up for promotion, and at the end. Results go to
# ledger/coord_only and the loop decides nothing from their per-cell numbers.
HELDOUT = [cell("h_nc3000", 3000, False), cell("h_nc6144", 6144, False), cell("h_nc12288", 12288, False),
           cell("h_nc32768", 32768, False), cell("h_c1536", 1536, True), cell("h_c8192", 8192, True),
           cell("h_c32768", 32768, True), cell("h_nc4096_b4h8", 4096, False, B=4, H=8),
           cell("h_nc1024_b8h12", 1024, False, B=8, H=12), cell("h_c2048_b2h16", 2048, True, B=2, H=16),
           cell("h_nc4096_peaky", 4096, False, kind="peaky"), cell("h_c4096_mixed", 4096, True, kind="mixed")]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def locked_append(path, line):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(line.rstrip("\n") + "\n")
        fcntl.flock(fh, fcntl.LOCK_UN)


def spend(fn, seconds, note=""):
    usd = (seconds + STARTUP_S) * (RATE_GPU if fn in ("judge", "profile", "gsh") else RATE_CPU)
    locked_append(LEDGER / "spend.tsv", f"{now()}\t{fn}\t{seconds:.1f}\t{usd:.4f}\t{note}")
    return usd


def spent(phase=None):
    p = LEDGER / "spend.tsv"
    if not p.exists():
        return 0.0
    tot = 0.0
    for ln in p.read_text().splitlines():
        f = ln.split("\t")
        if len(f) >= 4 and not ln.startswith("#"):
            if phase is None or (len(f) >= 5 and f[4].startswith(phase)):
                tot += float(f[3])
    return tot


def limits():
    p = LAB / "limits.json"
    d = dict(cap_usd=220.0, phase_cap_usd={"inner": 120.0, "outer": 220.0}, loop="inner", round="r0")
    if p.exists():
        d.update(json.loads(p.read_text()))
    return d


def pack(tree):
    """Files of tree/cute that differ from stock FA4 4.0.0b37, and the arm key."""
    root = Path(tree).resolve() / "cute"
    if not root.is_dir():
        sys.exit(f"not a tree (no cute/ folder): {tree}")
    files = {}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if "__pycache__" in rel:
            continue
        text = p.read_text()
        up = STOCK / rel
        if up.exists() and up.read_text() == text:
            continue
        files[rel] = text
    h = hashlib.sha256(f"{JUDGE_VERSION}|fa4-4.0.0b37".encode())
    for rel in sorted(files):
        h.update(rel.encode() + b"\0" + hashlib.sha256(files[rel].encode()).digest())
    return files, h.hexdigest()[:12]


def diff_excerpt(parent_dir, tree, max_lines=14):
    """A short unified diff of tree/cute against parent_dir/cute (changed lines only)."""
    out = []
    a, b = Path(parent_dir) / "cute", Path(tree) / "cute"
    for p in sorted(b.rglob("*.py")):
        rel = p.relative_to(b)
        q = a / rel
        ta = q.read_text().splitlines() if q.exists() else []
        tb = p.read_text().splitlines()
        if ta == tb:
            continue
        for ln in difflib.unified_diff(ta, tb, f"a/{rel}", f"b/{rel}", n=0, lineterm=""):
            if ln.startswith(("---", "+++")):
                out.append(ln.split("\t")[0]) if ln.startswith("+++") else None
            elif ln.startswith(("+", "-")) and ln[1:].strip():
                out.append(ln[:160])
    return "\n".join(out[:max_lines]) + ("\n..." if len(out) > max_lines else "")


def fn(name):
    import modal
    return modal.Function.from_name(APP, name)


def current():
    p = CONTROL / "CURRENT.json"
    if not p.exists():
        sys.exit("no control yet: run `python3 lab.py init`")
    return json.loads(p.read_text())


def arm_files(key_dir):
    files, key = pack(key_dir)
    return files, key


def check_budget():
    lim = limits()
    free = shutil.disk_usage("/").free
    if free < 1.0e9:
        sys.exit(f"the Mac's disk has only {free / 1e9:.1f} GB free; stop")
    if spent() >= lim["cap_usd"]:
        sys.exit(f"spend cap reached (${spent():.2f} of ${lim['cap_usd']:.0f})")
    loop = lim["loop"]
    pc = lim["phase_cap_usd"].get(loop)
    if loop == "inner" and pc and spent("inner") >= pc:
        sys.exit(f"phase-1 cap reached (${spent('inner'):.2f} of ${pc:.0f})")


def spec_for(mode, ctl, cand, seed):
    """ctl, cand: (key, files)."""
    files = {ctl[0]: ctl[1], cand[0]: cand[1]}
    base = dict(control=ctl[0], cand=cand[0], files=files, seed=seed)
    if mode == "smoke":
        return dict(base, cells=SMOKE, checks=SMOKE_CHECKS, blocks=4, rmin=8)
    if mode == "heldout":
        return dict(base, cells=HELDOUT, checks=[], blocks=6, rmin=12)
    if mode == "fresh_heldout":
        return dict(base, cells=json.loads((LEDGER / "coord_only" / "fresh_heldout_cells.json").read_text()),
                    checks=[], blocks=6, rmin=12)
    if mode in ("cold", "fresh"):
        return dict(base, cells=SCORED, checks=[], blocks=8, cache=mode, rmin=12)
    return dict(base, cells=SCORED, checks=STRESS, blocks=10)


def do_judge(spec, note=""):
    res = fn("judge").remote(spec)
    spend("judge", res.get("seconds", 120) or 120, f"{limits()['loop']} {note}")
    return res


def summary(res):
    out = []
    if res.get("valid"):
        se = res.get("score_log_se", 0)
        out.append(f"VALID  score x{res['score']:.4f}  ({100 * (res['score'] - 1):+.2f}%, +/- {100 * se:.2f}% s.e.)")
    else:
        out.append(f"INVALID: {res.get('reason', '')[:1500]}")
    for n, c in res.get("cells", {}).items():
        out.append(f"  {n:16s} x{c['speedup']:.4f} +/- {100 * c['log_se']:.2f}%   control {c['t_ctrl_ms'] * 1e3:9.1f} us"
                   f"   candidate {c['t_cand_ms'] * 1e3:9.1f} us   {c['pct_peak_cand']:5.1f}% of peak")
    bad = [c for c in res.get("checks", []) if not c["pass"]]
    for c in bad[:10]:
        out.append(f"  WRONG {c['cell']} ({c['tag']}): candidate max {c['cand']['max']:.2e} mean {c['cand']['mean']:.2e}"
                   f" | control max {c['ctrl']['max']:.2e} mean {c['ctrl']['mean']:.2e} {c.get('lse', '')}")
    n = len(res.get("checks", []))
    j = res.get("jit", {})
    jt = {k: round(sum(v.get("first_call_s", {}).values()), 1) for k, v in j.items()}
    out.append(f"  checks passed {n - len(bad)}/{n}   gpu {res.get('gpu')}   {res.get('seconds')} s   "
               f"first-call (JIT) s: {jt}")
    return "\n".join(out)


def record(kind, idea, source, mode, tree, key, control, res, promoted=False, extra=None):
    LEDGER.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    hid = mode in ("heldout", "fresh_heldout")
    full = LEDGER / ("coord_only" if hid else "evals") / f"{stamp}_{key}_{mode}.json"
    full.parent.mkdir(exist_ok=True)
    slim = {k: v for k, v in (res or {}).items()}
    full.write_text(json.dumps(slim, indent=1))
    lim = limits()
    row = dict(ts=now(), kind=kind, idea=idea, idea_source=source, loop=lim["loop"], round=lim["round"], mode=mode,
               key=key, control=control, tree=str(tree), valid=bool(res and res.get("valid")),
               reason=(res or {}).get("reason", "")[:300], score=(res or {}).get("score"),
               score_log_se=(res or {}).get("score_log_se"), promoted=promoted,
               cells={} if hid else {n: round(c["speedup"], 5) for n, c in (res or {}).get("cells", {}).items()},
               file=full.name, **(extra or {}))
    locked_append(LEDGER / "evals.jsonl", json.dumps(row))
    return full


# ------------------------------------------------------------------------------------------------- commands
def cmd_eval(a):
    check_budget()
    files, key = pack(a.tree)
    ctl = current()
    if key == ctl["key"]:
        sys.exit("this tree is identical to the control; nothing to evaluate")
    cfiles, _ = pack(ctl["dir"])
    print(f"[{now()}] {key}: {len(files)} changed file(s) vs stock: {', '.join(sorted(files)) or '(none)'}; "
          f"racing control {ctl['name']} ({ctl['key']}), mode {a.mode}", flush=True)
    spec = spec_for(a.mode, (ctl["key"], cfiles), (key, files), a.seed or int(time.time()) % 100000)
    if a.cache != "repeat":
        spec["cache"] = a.cache
    res = do_judge(spec, a.mode)
    full = record("eval", a.idea, a.source, a.mode, a.tree, key, ctl["key"], res)
    print(summary(res))
    print(f"full result: {full}")
    sys.exit(0 if res.get("valid") else 3)


def cmd_sweep(a):
    """Several candidates at once, each in its own B200 container, each raced against the control.
    Trees and ideas come in pairs: --pair <tree>=<idea> (repeatable)."""
    check_budget()
    ctl = current()
    cf, _ = pack(ctl["dir"])
    jobs = []
    t = int(time.time()) % 100000
    for i, pr in enumerate(a.pair):
        tree, idea = pr.split("=", 1)
        files, key = pack(tree)
        if key == ctl["key"]:
            print(f"skip {tree}: identical to control")
            continue
        spec = spec_for(a.mode, (ctl["key"], cf), (key, files), t + 17 * i)
        jobs.append((tree, idea, key, fn("judge").spawn(spec)))
    print(f"[{now()}] {len(jobs)} races spawned against {ctl['name']} ({ctl['key']}), mode {a.mode}", flush=True)
    for tree, idea, key, c in jobs:
        res = c.get()
        spend("judge", res.get("seconds", 120) or 120, f"{limits()['loop']} {a.mode}")
        record("eval", idea, a.source, a.mode, tree, key, ctl["key"], res)
        s = summary(res).splitlines()
        cells = " ".join(f"{n}:{c2['speedup']:.4f}" for n, c2 in res.get("cells", {}).items())
        print(f"--- {Path(tree).name} {key}: {s[0]}\n    {cells}\n    {s[-1].strip()[:160]}", flush=True)


SHOW = ("gpu__time_duration.sum", "launch__grid_size", "launch__block_size", "launch__registers_per_thread",
        "launch__shared_mem_per_block", "launch__cluster", "sm__throughput.avg.pct", "sm__cycles_elapsed.avg.per_second",
        "dram__bytes_read.sum", "dram__throughput.avg.pct", "lts__t_bytes.sum", "smsp__inst_executed.sum",
        "sm__pipe_tensor", "sm__inst_executed_pipe_xu", "sm__pipe_fma", "sm__pipe_alu", "smsp__issue_active.avg.pct",
        "smsp__average_warp_latency_issue_stalled", "smsp__warps_issue_stalled", "sm__warps_active.avg.pct",
        "local_st", "local_ld", "tensor_op")


BRIEF = ["gpu__time_duration.sum", "sm__cycles_elapsed.avg.per_second", "launch__grid_size", "launch__block_size",
         "launch__cluster_size", "launch__registers_per_thread", "launch__shared_mem_per_block",
         "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
         "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
         "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
         "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
         "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
         "smsp__issue_active.avg.pct_of_peak_sustained_active", "smsp__inst_executed.sum",
         "dram__throughput.avg.pct_of_peak_sustained_elapsed", "dram__bytes_read.sum", "lts__t_bytes.sum",
         "sm__warps_active.avg.pct_of_peak_sustained_active"]


def brief(m, grep=""):
    out = []
    for k in BRIEF:
        if k in m and (not grep or grep in k):
            out.append(f"  {k:72s} {m[k]:.5g}")
    st = sorted(((v, k) for k, v in m.items() if k.startswith("smsp__average_warps_issue_stalled_")
                 and k.endswith("_per_issue_active.ratio") and isinstance(v, float)), reverse=True)[:7]
    out.append("  stalls per issue: " + ", ".join(f"{k[34:-23]} {v:.2f}" for v, k in st))
    if grep:
        out += [f"  {k:72s} {v:.5g}" for k, v in sorted(m.items()) if grep in k and k not in BRIEF
                and isinstance(v, float) and "peak_sustained_elapsed.per_second" not in k][:40]
    return "\n".join(out)


def cmd_profile(a):
    check_budget()
    files, key = pack(a.tree)
    cells = {c["name"]: c for c in SCORED + STRESS}
    if a.cell not in cells:
        sys.exit(f"unknown cell {a.cell}; one of {', '.join(cells)}")
    t0 = time.time()
    r = fn("profile").remote(dict(key=key, files=files, cell=cells[a.cell], set=a.set))
    wall = time.time() - t0
    spend("profile", r.get("seconds") or 120, f"{limits()['loop']} profile")
    out = LEDGER / "profiles" / f"{time.strftime('%Y%m%d_%H%M%S')}_{key}_{a.cell}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    r["laptop_wall_s"] = round(wall, 1)
    out.write_text(json.dumps(r, indent=1))
    locked_append(LEDGER / "profiles.jsonl", json.dumps(dict(ts=now(), key=key, cell=a.cell, ok=r.get("ok"),
                                                             seconds=r.get("seconds"), ncu_seconds=r.get("ncu_seconds"),
                                                             laptop_wall_s=round(wall, 1), file=out.name)))
    if not r.get("ok"):
        print("profile failed:", r.get("error", "")[:2500])
        sys.exit(3)
    m = r["metrics"]
    print(brief(m, a.grep))
    print(f"kernel: {str(m.get('Function Name', m.get('Kernel Name', '')))[:160]}  others: {r.get('other_kernels')}")
    print(f"ncu {r.get('ncu_seconds')} s, function {r.get('seconds')} s, laptop wall {wall:.1f} s; "
          f"all metrics ({len(m)}): {out}")


def cmd_newtree(a):
    dst = Path(a.dir).resolve()
    if dst.exists() and any(dst.iterdir()):
        sys.exit(f"{dst} exists and is not empty")
    src = Path(a.src).resolve() if a.src else Path(current()["dir"])
    shutil.copytree(src / "cute", dst / "cute", ignore=shutil.ignore_patterns("__pycache__"))
    print(f"copied {src.name} to {dst}")


def cmd_status(a):
    p = LEDGER / "evals.jsonl"
    rows = [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []
    ctl = current()
    lim = limits()
    print(f"control: {ctl.get('name')} ({ctl.get('key')})  product of steps over stock FA4: x{ctl.get('total', 1.0):.4f}")
    print(f"spend (estimate): ${spent():.2f} of ${lim['cap_usd']:.0f}  (inner ${spent('inner'):.2f}, outer "
          f"${spent('outer'):.2f})   loop {lim['loop']} round {lim['round']}   rows: {len(rows)}")
    for r in rows[-(a.n or 30):]:
        s = (f"x{r['score']:.4f}" if r.get("score") and r.get("valid") else "INVALID")
        print(f"{r['ts'][5:16]} {r['loop'][:2]} {r['round']:4s} {r['kind']:7s} {r.get('mode', ''):7s} {r['key']} {s:9s} "
              f"{'P ' if r.get('promoted') else ''}{(r.get('idea') or '')[:80]}")


def cmd_init(a):
    d = CONTROL / "c00_fa4"
    files, key = pack(d)
    assert not files, files
    if (CONTROL / "CURRENT.json").exists():
        sys.exit("already initialised")
    (CONTROL / "CURRENT.json").write_text(json.dumps(dict(
        name="c00_fa4", key=key, dir=str(d), total=1.0, parent=None, since=now(),
        what="FlashAttention-4 4.0.0b37 (flash-attn-4 on PyPI), stock CuTe-DSL sources"), indent=1))
    locked_append(CONTROL / "HISTORY.jsonl", json.dumps(dict(
        ts=now(), name="c00_fa4", key=key, step=1.0, total=1.0, kind="", loop="", source="",
        what="FlashAttention-4 4.0.0b37, stock")))
    print(f"control c00_fa4 key {key}")


def cmd_deploy(a):
    r = subprocess.run(["modal", "deploy", str(LAB / "judge" / "fa4_app.py")], env=os.environ)
    sys.exit(r.returncode)


def cmd_aa(a):
    """Control against itself: the judge's noise."""
    check_budget()
    ctl = current()
    cf, _ = pack(ctl["dir"])
    calls = [fn("judge").spawn(spec_for(a.mode, (ctl["key"], cf), (ctl["key"], cf), 1000 + i + int(time.time()) % 997))
             for i in range(a.n)]
    for i, c in enumerate(calls):
        res = c.get()
        spend("judge", res.get("seconds", 120) or 120, f"{limits()['loop']} aa")
        full = record("aa", f"A/A run {i} ({ctl['name']} vs itself)", "judge", a.mode, ctl["dir"], ctl["key"],
                      ctl["key"], res)
        print(f"--- A/A {i}\n{summary(res)}\nfull result: {full}", flush=True)


def cmd_confirm(a):
    """Promotion gate: `runs` independent full races, each >= x(1+floor), plus a held-out race >= x(1-slack)."""
    check_budget()
    files, key = pack(a.tree)
    ctl = current()
    cf, _ = pack(ctl["dir"])
    t = int(time.time()) % 1000
    calls = [fn("judge").spawn(spec_for("full", (ctl["key"], cf), (key, files), 5000 + 97 * i + t))
             for i in range(a.runs)]
    held = fn("judge").spawn(spec_for("heldout", (ctl["key"], cf), (key, files), 9000 + t))
    scores, ok = [], True
    for i, c in enumerate(calls):
        res = c.get()
        spend("judge", res.get("seconds", 120) or 120, f"{limits()['loop']} confirm")
        record("confirm", f"confirm run {i}: {a.idea}", a.source, "full", a.tree, key, ctl["key"], res)
        print(f"--- confirm {i}\n{summary(res)}", flush=True)
        ok = ok and bool(res.get("valid"))
        scores.append(res.get("score") or 0.0)
    hres = held.get()
    spend("judge", hres.get("seconds", 120) or 120, f"{limits()['loop']} confirm-heldout")
    record("confirm", f"held-out: {a.idea}", a.source, "heldout", a.tree, key, ctl["key"], hres)
    print(f"--- held-out: " + summary(hres).splitlines()[0], flush=True)
    step = math.exp(sum(math.log(s) for s in scores) / len(scores)) if ok and all(scores) else None
    agree = bool(ok and all(s >= 1 + a.floor for s in scores))
    hok = bool(hres.get("valid")) and (hres.get("score") or 0) >= 1 - a.heldout_slack
    verdict = dict(key=key, scores=scores, step=step, heldout=hres.get("score"), heldout_valid=hres.get("valid"),
                   floor=a.floor, agree=agree, heldout_ok=hok, promote=bool(agree and hok))
    print(json.dumps(verdict, indent=1))
    locked_append(LEDGER / "confirms.jsonl", json.dumps(dict(ts=now(), idea=a.idea, source=a.source,
                                                             loop=limits()["loop"], control=ctl["key"], **verdict)))
    if a.promote and verdict["promote"]:
        d = CONTROL / a.promote
        if d.exists():
            sys.exit(f"{d} exists")
        shutil.copytree(Path(a.tree).resolve() / "cute", d / "cute", ignore=shutil.ignore_patterns("__pycache__"))
        total = ctl.get("total", 1.0) * step
        dx = diff_excerpt(ctl["dir"], d)
        (CONTROL / "CURRENT.json").write_text(json.dumps(dict(
            name=a.promote, key=key, dir=str(d), total=total, parent=ctl["key"], since=now(), what=a.idea), indent=1))
        locked_append(CONTROL / "HISTORY.jsonl", json.dumps(dict(
            ts=now(), name=a.promote, key=key, step=step, total=total, what=a.idea, kind=a.kind,
            port_of=a.port_of, source=a.source, loop=limits()["loop"], label=a.label or a.idea, scores=scores,
            heldout=hres.get("score"), diff_excerpt=dx)))
        # mark the ledger rows of this key as promoted
        p = LEDGER / "evals.jsonl"
        rows = [json.loads(ln) for ln in p.read_text().splitlines()]
        for r in rows:
            if r["key"] == key and r["kind"] in ("eval", "confirm"):
                r["promoted"] = True
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"PROMOTED {a.promote}: step x{step:.4f}, product over stock FA4 x{total:.4f}\n{dx}")


def cmd_final(a):
    """The current control against stock FA4, directly: n scored races, held-out races, fresh held-out races."""
    ctl = current()
    base = CONTROL / "c00_fa4"
    _, bkey = pack(base)
    cf, ckey = pack(ctl["dir"])
    if ckey == bkey:
        sys.exit("the control is still stock FA4")
    t = int(time.time()) % 1000
    modes = ["full"] * a.n + ["heldout"] * a.held
    if (LEDGER / "coord_only" / "fresh_heldout_cells.json").exists():
        modes += ["fresh_heldout"] * a.fresh
    runs = [(m, fn("judge").spawn(spec_for(m, (bkey, {}), (ckey, cf), 7000 + 131 * i + t))) for i, m in enumerate(modes)]
    out, cells = {}, {}
    for mode, c in runs:
        res = c.get()
        spend("judge", res.get("seconds", 120) or 120, f"{limits()['loop']} final")
        record("final", f"final: {ctl['name']} against stock FA4 directly", "judge", mode, ctl["dir"], ckey, bkey, res)
        print(f"--- {mode}: " + summary(res).splitlines()[0], flush=True)
        if res.get("valid"):
            out.setdefault(mode, []).append(res["score"])
            for n, c2 in res["cells"].items():
                cells.setdefault(n, []).append(c2["speedup"])
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None   # noqa: E731
    verdict = dict(ts=now(), control=ctl["name"], key=ckey, product_of_steps=ctl.get("total"),
                   runs=out, direct={m: gm(v) for m, v in out.items()},
                   cells={n: round(gm(v), 5) for n, v in cells.items()})
    locked_append(LEDGER / "coord_only" / "finals.jsonl", json.dumps(verdict))
    print(json.dumps(verdict, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("eval")
    s.add_argument("tree")
    s.add_argument("--idea", required=True)
    s.add_argument("--source", default="inner")
    s.add_argument("--mode", default="full", choices=["full", "smoke"])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--cache", default="repeat", choices=["repeat", "cold", "fresh"])
    s.set_defaults(f=cmd_eval)
    s = sub.add_parser("sweep")
    s.add_argument("--pair", action="append", required=True)
    s.add_argument("--source", default="inner")
    s.add_argument("--mode", default="full", choices=["full", "smoke"])
    s.set_defaults(f=cmd_sweep)
    s = sub.add_parser("profile")
    s.add_argument("tree")
    s.add_argument("--cell", default="nc4096")
    s.add_argument("--set", default="full")
    s.add_argument("--grep", default="")
    s.set_defaults(f=cmd_profile)
    s = sub.add_parser("newtree")
    s.add_argument("dir")
    s.add_argument("--src", default="")
    s.set_defaults(f=cmd_newtree)
    s = sub.add_parser("status")
    s.add_argument("-n", type=int, default=30)
    s.set_defaults(f=cmd_status)
    for name, f in (("init", cmd_init), ("deploy", cmd_deploy)):
        s = sub.add_parser(name)
        s.set_defaults(f=f)
    s = sub.add_parser("aa")
    s.add_argument("--n", type=int, default=2)
    s.add_argument("--mode", default="full", choices=["full", "smoke", "heldout", "cold", "fresh"])
    s.set_defaults(f=cmd_aa)
    s = sub.add_parser("final")
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--held", type=int, default=2)
    s.add_argument("--fresh", type=int, default=2)
    s.set_defaults(f=cmd_final)
    s = sub.add_parser("confirm")
    s.add_argument("tree")
    s.add_argument("--idea", required=True)
    s.add_argument("--source", default="inner")
    s.add_argument("--runs", type=int, default=3)
    s.add_argument("--floor", type=float, default=0.003)
    s.add_argument("--heldout-slack", type=float, default=0.005)
    s.add_argument("--promote", default="")
    s.add_argument("--kind", default="", choices=["", "knob", "port", "new"])
    s.add_argument("--port-of", default="")
    s.add_argument("--label", default="")
    s.set_defaults(f=cmd_confirm)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
