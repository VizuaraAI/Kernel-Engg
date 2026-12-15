#!/usr/bin/env python3
"""The fa-rsi lab's one entry point. Nothing here runs a GPU on this Mac; every measurement is a Modal call.

    python3 lab.py eval <tree> --agent A1 --note "one line: what changed and why"     build + race against control
    python3 lab.py eval <tree> --agent A1 --note "..." --mode smoke                   2 cells, 3 blocks (cheap)
    python3 lab.py profile <tree> --cell nc4096                                       Nsight Compute, one call
    python3 lab.py status                                                             ledger and spend
    python3 lab.py newtree <dir>                                                      a fresh copy of the control tree

Coordinator only:
    python3 lab.py deploy | hub | aa [--n 3] | confirm <tree> [--promote NAME] | final

A tree is a folder of FlashAttention-3 hopper/ sources (.h .hpp .cu .cpp). Only files that differ from upstream at
the pinned commit are sent. The score is the geometric mean, over the scored cells, of control time / candidate
time; above 1 is faster. A candidate with any wrong answer has no score.
"""
import argparse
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
UP = LAB / "upstream" / "flash-attention" / "hopper"
LEDGER = LAB / "ledger"
CONTROL = LAB / "control"
APP = "fa-rsi"
FA_COMMIT = "bb25ba3ce4b1c8df5d4ef6a94807f0d3910599ca"
JUDGE_VERSION = "j1"
ALLOWED_EXT = (".h", ".hpp", ".cu", ".cpp")
HUB_FA3 = "hub:kernels-community/flash-attn3@5c1595fb99d468080bf9a18e760b0e6e5e26dc08"
RATE_GPU = 4.40 / 3600        # $ per second of an H100 function, with its CPU and memory (estimate)
RATE_CPU = 0.50 / 3600        # $ per second of the 8-core build function (estimate)
STARTUP_S = 25                # billed seconds per call that the function's own timer does not see (estimate)


def cell(name, N, causal, B=1, H=32, kind="randn"):
    return dict(name=name, B=B, H=H, N=N, D=128, causal=causal, kind=kind)


# The scored cells: the Kernel lectures' shape (batch 1, 32 heads, head dimension 128, BF16).
SCORED = [cell("nc1024", 1024, False), cell("nc2048", 2048, False), cell("nc4096", 4096, False),
          cell("nc8192", 8192, False), cell("nc16384", 16384, False),
          cell("c2048", 2048, True), cell("c4096", 4096, True), cell("c16384", 16384, True)]
# Untimed stress checks: every eval must get these right too.
STRESS = [cell("x_peaky", 2048, False, kind="peaky"), cell("x_flat", 2048, False, kind="flat"),
          cell("x_bigv", 2048, True, kind="bigv"), cell("x_shift_pos", 2048, False, kind="shift_pos"),
          cell("x_shift_neg", 2048, True, kind="shift_neg"), cell("x_mixed", 3072, True, kind="mixed"),
          cell("x_mixed_nc", 3072, False, kind="mixed"), cell("x_dup", 2048, False, kind="dup"),
          cell("x_odd_tiles", 1100, False), cell("x_n1000", 1000, False), cell("x_n1500c", 1500, True),
          cell("x_n200c", 200, True), cell("x_n77", 77, False), cell("x_b4h8", 1024, True, B=4, H=8),
          cell("x_b3h5", 640, False, B=3, H=5),
          # query and key lengths differ (key length NK); with the causal mask and NK < N some queries see no key
          dict(cell("x_cross_c_short_k", 1024, True), NK=600), dict(cell("x_cross_c_long_k", 700, True), NK=1500),
          dict(cell("x_cross_nc", 500, False), NK=1300), dict(cell("x_cross_c_tiny_k", 2048, True), NK=100),
          dict(cell("x_cross_c_b2h4", 1300, True, B=2, H=4), NK=900)]
SMOKE = [cell("nc1024", 1024, False), cell("c2048", 2048, True)]
# Held out: never shown in an eval; run only when a candidate is up for promotion, and at the end.
HELDOUT = [cell("h_nc3000", 3000, False), cell("h_nc3200_odd", 3200, False), cell("h_nc6144", 6144, False),
           cell("h_nc12288", 12288, False), cell("h_nc32768", 32768, False), cell("h_c1536", 1536, True),
           cell("h_c8192", 8192, True), cell("h_nc4096_b4h8", 4096, False, B=4, H=8),
           cell("h_nc1024_b8h12", 1024, False, B=8, H=12), cell("h_c2048_b2h16", 2048, True, B=2, H=16),
           cell("h_nc4096_peaky", 4096, False, kind="peaky"), cell("h_c4096_mixed", 4096, True, kind="mixed"),
           cell("h_nc8192_mixed", 8192, False, kind="mixed")]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def locked_append(path, line):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(line.rstrip("\n") + "\n")
        fcntl.flock(fh, fcntl.LOCK_UN)


def spend(fn, seconds):
    usd = (seconds + STARTUP_S) * (RATE_CPU if fn == "build" else RATE_GPU)
    locked_append(LEDGER / "spend.tsv", f"{now()}\t{fn}\t{seconds:.1f}\t{usd:.4f}")
    return usd


def spent():
    p = LEDGER / "spend.tsv"
    if not p.exists():
        return 0.0
    return sum(float(ln.split("\t")[3]) for ln in p.read_text().splitlines() if ln.strip())


def limits():
    p = LAB / "swarm" / "limits.json"
    d = dict(cap_usd=150.0, per_agent_evals=1000, per_agent_profiles=1000, round="r0")
    if p.exists():
        d.update(json.loads(p.read_text()))
    return d


def pack(tree):
    """Files of the tree that differ from upstream at the pinned commit, and the build key."""
    tree = Path(tree).resolve()
    if not tree.is_dir():
        sys.exit(f"not a folder: {tree}")
    files = {}
    for p in sorted(tree.rglob("*")):
        if not p.is_file() or p.suffix not in ALLOWED_EXT:
            continue
        rel = p.relative_to(tree).as_posix()
        if rel.startswith((".", "build/")) or "/." in rel:
            continue
        text = p.read_text()
        up = UP / rel
        if up.exists() and up.read_text() == text:
            continue
        files[rel] = text
    h = hashlib.sha256(f"{JUDGE_VERSION}|{FA_COMMIT}".encode())
    for rel in sorted(files):
        h.update(rel.encode() + b"\0" + hashlib.sha256(files[rel].encode()).digest())
    return files, h.hexdigest()[:12]


def fn(name):
    import modal
    return modal.Function.from_name(APP, name)


def current():
    p = CONTROL / "CURRENT.json"
    if not p.exists():
        sys.exit("no control yet: run `python3 lab.py init`")
    return json.loads(p.read_text())


def do_build(files, key):
    free = shutil.disk_usage("/").free
    if free < 1.5e9:
        sys.exit(f"the Mac's disk has only {free / 1e9:.1f} GB free; stop, write your checkpoint and tell the coordinator")
    cap = limits()["cap_usd"]
    if spent() >= cap:
        sys.exit(f"spend cap reached (${spent():.2f} of ${cap:.0f}); stop and report to the coordinator")
    meta = fn("build").remote(files, key, bool(os.environ.get("FA_FORCE")))
    if not meta.get("cached"):
        spend("build", meta.get("seconds", 0))
    return meta


def spec_for(mode, control, cand, seed):
    if mode == "smoke":
        return dict(control=control, cand=cand, cells=SMOKE, checks=STRESS[:6] + [c for c in STRESS if c["name"] in ("x_cross_c_short_k", "x_cross_c_tiny_k")], blocks=4, seed=seed, rmin=8)
    if mode == "heldout":
        return dict(control=control, cand=cand, cells=HELDOUT, checks=[], blocks=8, seed=seed, rmin=12)
    if mode in ("cold", "fresh"):      # the scored cells in another cache regime (see judge/worker.py block())
        return dict(control=control, cand=cand, cells=SCORED, checks=[], blocks=8, seed=seed, cache=mode, rmin=12)
    return dict(control=control, cand=cand, cells=SCORED, checks=STRESS, blocks=10, seed=seed)


def do_judge(spec):
    res = fn("judge").remote(spec)
    spend("judge", res.get("seconds", 60) or 60)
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
                   f"   candidate {c['t_cand_ms'] * 1e3:9.1f} us   {c['pct_peak_cand']:5.1f}% of BF16 peak")
    bad = [c for c in res.get("checks", []) if not c["pass"]]
    for c in bad[:10]:
        out.append(f"  WRONG {c['cell']} ({c['tag']}): candidate max {c['cand']['max']:.2e} mean {c['cand']['mean']:.2e}"
                   f" | control max {c['ctrl']['max']:.2e} mean {c['ctrl']['mean']:.2e}")
    n = len(res.get("checks", []))
    out.append(f"  checks passed {n - len(bad)}/{n}   gpu {res.get('gpu')}   {res.get('seconds')} s")
    return "\n".join(out)


def record(kind, agent, note, mode, tree, key, control, meta, res):
    LEDGER.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    # held-out results name the held-out shapes: they go in a folder the agents are told not to open
    full = LEDGER / ("coord_only" if mode == "heldout" else "evals") / f"{stamp}_{key}_{mode}.json"
    full.parent.mkdir(exist_ok=True)
    full.write_text(json.dumps(dict(build=meta, judge=res), indent=1))
    row = dict(ts=now(), kind=kind, round=limits()["round"], agent=agent, note=note, mode=mode, key=key,
               control=control, tree=str(tree), built=bool(meta.get("ok")), valid=bool(res and res.get("valid")),
               reason=(res or {}).get("reason", "") if meta.get("ok") else "build failed",
               score=(res or {}).get("score"), score_log_se=(res or {}).get("score_log_se"),
               cells={} if mode == "heldout" else
               {n: round(c["speedup"], 5) for n, c in (res or {}).get("cells", {}).items()},
               file=full.name, files=sorted(meta.get("files", [])))
    locked_append(LEDGER / "evals.jsonl", json.dumps(row))
    return full


def save_tree(files, key):
    d = LEDGER / "trees" / key
    if d.exists():
        return
    for rel, text in files.items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_text(text)
    d.mkdir(parents=True, exist_ok=True)


def count(agent, kind):
    p = LEDGER / "evals.jsonl"
    if not p.exists():
        return 0
    rnd = limits()["round"]
    n = 0
    for ln in p.read_text().splitlines():
        r = json.loads(ln)
        if r["agent"] == agent and r["round"] == rnd and r["kind"] == kind and r.get("mode") != "smoke":
            n += 1
    return n


# ------------------------------------------------------------------------------------------------- commands
def cmd_eval(a):
    lim = limits()
    files, key = pack(a.tree)
    ctl = current()
    if a.mode == "full" and count(a.agent, "eval") >= lim["per_agent_evals"]:
        sys.exit(f"{a.agent} has used its {lim['per_agent_evals']} full evals for round {lim['round']}")
    if key == ctl["key"]:
        sys.exit("this tree is identical to the control; nothing to evaluate")
    save_tree(files, key)
    print(f"[{now()}] build {key}: {len(files)} changed file(s): {', '.join(sorted(files)) or '(none)'}", flush=True)
    meta = do_build(files, key)
    if not meta.get("ok"):
        record("eval", a.agent, a.note, a.mode, a.tree, key, ctl["key"], meta, None)
        print(f"BUILD FAILED ({meta.get('seconds')} s)\n{meta.get('error_tail', '')}")
        sys.exit(2)
    print(f"[{now()}] built in {meta.get('seconds')} s{' (cached)' if meta.get('cached') else ''}; "
          f"racing against control {ctl['name']} ({ctl['key']}), mode {a.mode}", flush=True)
    for ln in meta.get("resource_usage", [])[-6:]:
        print("   " + ln)
    spec = spec_for(a.mode, ctl["key"], key, a.seed or int(time.time()) % 100000)
    if a.cache != "repeat":
        spec["cache"] = a.cache
        a.note = f"[{a.cache} cache] {a.note}"
    res = do_judge(spec)
    full = record("eval", a.agent, a.note, a.mode, a.tree, key, ctl["key"], meta, res)
    print(summary(res))
    print(f"full result: {full}")
    sys.exit(0 if res.get("valid") else 3)


def cmd_profile(a):
    lim = limits()
    files, key = pack(a.tree)
    if count(a.agent, "profile") >= lim["per_agent_profiles"]:
        sys.exit(f"{a.agent} has used its {lim['per_agent_profiles']} profiles for round {lim['round']}")
    cells = {c["name"]: c for c in SCORED + STRESS}
    if a.cell not in cells:
        sys.exit(f"unknown cell {a.cell}; one of {', '.join(cells)}")
    save_tree(files, key)
    meta = do_build(files, key)
    if not meta.get("ok"):
        print(f"BUILD FAILED\n{meta.get('error_tail', '')}")
        sys.exit(2)
    r = fn("profile").remote(key, cells[a.cell])
    spend("profile", r.get("seconds") or 90)
    LEDGER.mkdir(exist_ok=True)
    out = LEDGER / "profiles" / f"{time.strftime('%Y%m%d_%H%M%S')}_{key}_{a.cell}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    locked_append(LEDGER / "evals.jsonl", json.dumps(dict(
        ts=now(), kind="profile", round=lim["round"], agent=a.agent, note=a.cell, mode="profile", key=key,
        control=current()["key"], tree=str(a.tree), built=True, valid=bool(r.get("ok")), file=out.name)))
    if not r.get("ok"):
        print("profile failed:", r.get("error", "")[:2000])
        sys.exit(3)
    m = r["metrics"]
    show = [k for k in m if any(s in k for s in (
        "gpu__time_duration", "launch__", "sm__throughput", "pipe_tensor_cycles", "inst_executed_pipe_xu",
        "pipe_fma_cycles", "pipe_alu_cycles", "warp_issue_stalled", "smsp__cycles_active.avg",
        "smsp__inst_executed.sum", "sm__cycles_elapsed.avg.per_second", "op_local_st", "op_shared",
        "issue_active", "dram__bytes_read", "lts__t_bytes.sum", "warps_active", "sm__ops_path_tensor"))]
    for k in sorted(show):
        print(f"  {k:78s} {m[k]:.6g}")
    print(f"kernel: {m.get('Function Name', '')[:200]}\nall metrics ({len(m)}): {out}")


def cmd_newtree(a):
    dst = Path(a.dir).resolve()
    if dst.exists() and any(dst.iterdir()):
        sys.exit(f"{dst} exists and is not empty")
    src = Path(current()["dir"])
    shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"copied control {current()['name']} to {dst}")


def cmd_status(a):
    p = LEDGER / "evals.jsonl"
    rows = [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []
    ctl = json.loads((CONTROL / "CURRENT.json").read_text()) if (CONTROL / "CURRENT.json").exists() else {}
    print(f"control: {ctl.get('name')} ({ctl.get('key')})  total over FA3: x{ctl.get('total', 1.0):.4f}")
    print(f"spend (estimate): ${spent():.2f} of ${limits()['cap_usd']:.0f}   evals: {len(rows)}")
    for r in rows[-(a.n or 30):]:
        s = (f"x{r['score']:.4f}" if r.get("score") and r.get("valid") else
             "profile" if r["kind"] == "profile" else "build-fail" if not r.get("built") else "INVALID")
        print(f"{r['ts'][5:16]} {r['round']:4s} {r['agent']:8s} {r['kind']:8s} {r.get('mode', ''):7s} {r['key']} {s:10s} "
              f"{(r.get('note') or '')[:70]}")


def cmd_init(a):
    """The first control: upstream FA3 at the pinned commit, its hopper/ C++ sources as the seed tree."""
    head = subprocess.run(["git", "-C", str(UP), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != FA_COMMIT:
        sys.exit(f"upstream checkout is at {head}, not the pinned {FA_COMMIT}")
    d = CONTROL / "c00_fa3"
    if d.exists():
        sys.exit("control/c00_fa3 already exists")
    d.mkdir(parents=True)
    for p in sorted(UP.iterdir()):
        if p.is_file() and p.suffix in ALLOWED_EXT and "bwd" not in p.name:
            shutil.copy(p, d / p.name)
    (d / "instantiations").mkdir()
    shutil.copy(UP / "instantiations" / "flash_fwd_hdim128_bf16_sm90.cu", d / "instantiations")
    files, key = pack(d)
    assert not files, files
    (CONTROL / "CURRENT.json").write_text(json.dumps(dict(
        name="c00_fa3", key=key, dir=str(d), total=1.0, parent=None, since=now(),
        what="FlashAttention-3 3.0.1, upstream, unchanged"), indent=1))
    locked_append(CONTROL / "HISTORY.jsonl", json.dumps(dict(ts=now(), name="c00_fa3", key=key, step=1.0, total=1.0,
                                                             what="FlashAttention-3 3.0.1, upstream, unchanged")))
    print(f"control c00_fa3 key {key}")
    meta = do_build(files, key)
    print(json.dumps({k: v for k, v in meta.items() if k != "files"}, indent=1)[:3000])


def cmd_disasm(a):
    """Coordinator: SASS of a built tree's kernels into evidence/SASS_<name>.txt."""
    import gzip
    files, key = pack(a.tree)
    r = fn("disasm").remote(key)
    if not r.get("ok"):
        sys.exit(f"disasm failed: {r.get('error') or r.get('err')}")
    out = LAB / "evidence" / f"SASS_{a.name}.txt"
    out.write_bytes(gzip.decompress(r["gz"]))
    print(f"wrote {out} ({r['bytes']} bytes)")


def cmd_deploy(a):
    r = subprocess.run(["modal", "deploy", str(LAB / "judge" / "fa_app.py")], env=os.environ)
    sys.exit(r.returncode)


def cmd_hub(a):
    """Our from-source build of FA3 against the prebuilt FA3 of Lecture 17 (control arm = prebuilt)."""
    ctl = current()
    res = do_judge(spec_for("full", HUB_FA3, ctl["key"], 17))
    full = record("hub", "coord", "from-source FA3 vs the kernels-hub FA3 of Lecture 17", "full", ctl["dir"],
                  ctl["key"], HUB_FA3, dict(ok=True, files=[]), res)
    print(summary(res), f"\nfull result: {full}")


def cmd_aa(a):
    """Control against itself: the judge's noise."""
    ctl = current()
    calls = [fn("judge").spawn(spec_for(a.mode, ctl["key"], ctl["key"], 1000 + i)) for i in range(a.n)]
    for i, c in enumerate(calls):
        res = c.get()
        spend("judge", res.get("seconds", 60) or 60)
        full = record("aa", "coord", f"A/A run {i}", a.mode, ctl["dir"], ctl["key"], ctl["key"],
                      dict(ok=True, files=[]), res)
        print(f"--- A/A {i}\n{summary(res)}\nfull result: {full}", flush=True)


def cmd_final(a):
    """The current control against FlashAttention-3 itself, directly: `n` scored races and `held` held-out races in
    separate containers. This checks the total that the graph gets by multiplying the confirmed steps."""
    ctl = current()
    base = json.loads((CONTROL / "HISTORY.jsonl").read_text().splitlines()[0])["key"]
    if ctl["key"] == base:
        sys.exit("the control is still FlashAttention-3")
    t = int(time.time()) % 1000
    runs = [("full", fn("judge").spawn(spec_for("full", base, ctl["key"], 7000 + 131 * i + t))) for i in range(a.n)]
    runs += [("heldout", fn("judge").spawn(spec_for("heldout", base, ctl["key"], 8000 + 137 * i + t)))
             for i in range(a.held)]
    out = {"full": [], "heldout": []}
    cells = {}
    for mode, c in runs:
        res = c.get()
        spend("judge", res.get("seconds", 60) or 60)
        record("final", "coord", f"final: {ctl['name']} against FA3 directly", mode, ctl["dir"], ctl["key"], base,
               dict(ok=True, files=[]), res)
        print(f"--- {mode}: " + summary(res).splitlines()[0], flush=True)
        if res.get("valid"):
            out[mode].append(res["score"])
            for n, c in res["cells"].items():
                cells.setdefault(n, []).append(c["speedup"])
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None
    verdict = dict(ts=now(), control=ctl["name"], key=ctl["key"], product_of_steps=ctl.get("total"),
                   direct_scored=gm(out["full"]), scored_runs=out["full"], direct_heldout=gm(out["heldout"]),
                   heldout_runs=out["heldout"], cells={n: round(gm(v), 5) for n, v in cells.items()})
    locked_append(LEDGER / "coord_only" / "finals.jsonl", json.dumps(verdict))
    print(json.dumps(verdict, indent=1))


def cmd_confirm(a):
    """Promotion gate: `runs` independent full races plus the held-out race, all in separate containers."""
    files, key = pack(a.tree)
    ctl = current()
    save_tree(files, key)
    meta = do_build(files, key)
    if not meta.get("ok"):
        sys.exit("build failed")
    calls = [fn("judge").spawn(spec_for("full", ctl["key"], key, 5000 + 97 * i + int(time.time()) % 1000))
             for i in range(a.runs)]
    held = fn("judge").spawn(spec_for("heldout", ctl["key"], key, 9000 + int(time.time()) % 1000))
    regimes = {m: fn("judge").spawn(spec_for(m, ctl["key"], key, 9500 + i + int(time.time()) % 1000))
               for i, m in enumerate(("cold", "fresh"))}
    scores, ok = [], True
    for i, c in enumerate(calls):
        res = c.get()
        spend("judge", res.get("seconds", 60) or 60)
        record("confirm", "coord", f"confirm run {i}: {a.note}", "full", a.tree, key, ctl["key"], meta, res)
        print(f"--- confirm {i}\n{summary(res)}", flush=True)
        ok = ok and bool(res.get("valid"))
        scores.append(res.get("score") or 0.0)
    hres = held.get()
    spend("judge", hres.get("seconds", 60) or 60)
    record("confirm", "coord", f"held-out: {a.note}", "heldout", a.tree, key, ctl["key"], meta, hres)
    print(f"--- held-out\n{summary(hres)}", flush=True)
    reg = {}
    for m, c in regimes.items():
        r = c.get()
        spend("judge", r.get("seconds", 60) or 60)
        record("confirm", "coord", f"{m}-cache regime: {a.note}", m, a.tree, key, ctl["key"], meta, r)
        print(f"--- {m} cache\n{summary(r)}", flush=True)
        reg[m] = r.get("score") if r.get("valid") else None
    thr = a.threshold
    step = math.exp(sum(math.log(s) for s in scores) / len(scores)) if ok and scores else None
    agree = bool(ok and all(s >= 1 + a.floor for s in scores) and step >= 1 + thr)
    hok = bool(hres.get("valid")) and (hres.get("score") or 0) >= 1 - a.heldout_slack
    rok = all(v is not None and v >= 1 - a.regime_slack for v in reg.values())
    verdict = dict(key=key, scores=scores, step=step, heldout=hres.get("score"), heldout_valid=hres.get("valid"),
                   threshold=thr, floor=a.floor, agree=agree, heldout_ok=hok, regimes=reg, regimes_ok=rok,
                   promote=bool(agree and hok and rok))
    print(json.dumps(verdict, indent=1))
    locked_append(LEDGER / "confirms.jsonl", json.dumps(dict(ts=now(), note=a.note, control=ctl["key"], **verdict)))
    if a.promote and verdict["promote"]:
        d = CONTROL / a.promote
        d.mkdir(parents=True)
        src = Path(a.tree).resolve()
        for p in sorted(src.rglob("*")):
            if p.is_file() and p.suffix in ALLOWED_EXT:
                (d / p.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, d / p.relative_to(src))
        total = ctl.get("total", 1.0) * step
        (CONTROL / "CURRENT.json").write_text(json.dumps(dict(
            name=a.promote, key=key, dir=str(d), total=total, parent=ctl["key"], since=now(), what=a.note), indent=1))
        locked_append(CONTROL / "HISTORY.jsonl", json.dumps(dict(
            ts=now(), name=a.promote, key=key, step=step, total=total, what=a.note, agent=a.agent,
            type=a.type, label=a.label or a.note, scores=scores, heldout=hres.get("score"), regimes=reg,
            audited=bool(a.audit), audit=a.audit)))
        print(f"PROMOTED {a.promote}: step x{step:.4f}, total over FA3 x{total:.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("eval")
    s.add_argument("tree")
    s.add_argument("--agent", required=True)
    s.add_argument("--note", required=True)
    s.add_argument("--mode", default="full", choices=["full", "smoke"])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--cache", default="repeat", choices=["repeat", "cold", "fresh"])
    s.set_defaults(f=cmd_eval)
    s = sub.add_parser("profile")
    s.add_argument("tree")
    s.add_argument("--agent", default="coord")
    s.add_argument("--cell", default="nc4096")
    s.set_defaults(f=cmd_profile)
    s = sub.add_parser("newtree")
    s.add_argument("dir")
    s.set_defaults(f=cmd_newtree)
    s = sub.add_parser("status")
    s.add_argument("-n", type=int, default=30)
    s.set_defaults(f=cmd_status)
    for name, f in (("init", cmd_init), ("deploy", cmd_deploy), ("hub", cmd_hub)):
        s = sub.add_parser(name)
        s.set_defaults(f=f)
    s = sub.add_parser("disasm")
    s.add_argument("tree")
    s.add_argument("--name", required=True)
    s.set_defaults(f=cmd_disasm)
    s = sub.add_parser("aa")
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--mode", default="full", choices=["full", "smoke", "heldout", "cold", "fresh"])
    s.set_defaults(f=cmd_aa)
    s = sub.add_parser("final")
    s.add_argument("--n", type=int, default=5)
    s.add_argument("--held", type=int, default=2)
    s.set_defaults(f=cmd_final)
    s = sub.add_parser("confirm")
    s.add_argument("tree")
    s.add_argument("--note", required=True)
    s.add_argument("--agent", default="")
    s.add_argument("--runs", type=int, default=3)
    s.add_argument("--threshold", type=float, default=0.003)
    s.add_argument("--floor", type=float, default=0.001)
    s.add_argument("--regime-slack", type=float, default=0.003)
    s.add_argument("--heldout-slack", type=float, default=0.005)
    s.add_argument("--promote", default="")
    s.add_argument("--type", default="", choices=["", "K", "P", "N", "PN"])
    s.add_argument("--label", default="")
    s.add_argument("--audit", default="")
    s.set_defaults(f=cmd_confirm)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
