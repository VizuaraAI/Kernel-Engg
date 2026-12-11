#!/usr/bin/env python3
"""Assignment 3: the one entry point to the GPU. Nothing here runs a GPU on your laptop; every measurement is a call to
the frozen judge (judge/a3_app.py) on Modal, in your own workspace. Derived from the fa-rsi study's lab.py (Lecture 24).

    python a3.py setup                                    once: FA3 sources at the pinned commit, deploy, first build
    python a3.py newtree <dir>                            a fresh copy of the current control, to edit
    python a3.py eval <tree> --note "..." --mode smoke    2 cells, 4 blocks, 8 checks: use it first, every time
    python a3.py eval <tree> --note "..."                 build + race against the control (6 cells, 20 checks)
    python a3.py eval <tree> --note "..." --cache fresh   the same race with Q, K and V copied into new tensors before every timed call
    python a3.py naive <tree> --note "..."                Problem 6: the naive timer (first call checked, warm repeats)
    python a3.py aa --n 10                                Problem 5: the control raced against itself
    python a3.py confirm <tree> --note "..." [--promote cNN_name]   your rule.json, applied (Problem 7)
    python a3.py profile <tree> --cell nc4096             Nsight Compute on one call
    python a3.py final                                    the current control against FlashAttention-3 itself
    python a3.py status                                   the ledger and the spend

A tree is a folder of FlashAttention-3 hopper/ sources (.h .hpp .cu .cpp). Only files that differ from upstream at the
pinned commit are sent. The score is the geometric mean, over the scored cells, of control time / candidate time; above
1 is faster. A candidate with any wrong answer has no score.

Modal profile: your default one. Set A3_MODAL_PROFILE=<name> to use another for this process only.
Spend: every call's estimated cost goes to ledger/spend.tsv; a3.py refuses to start a call once the estimate reaches
cap_usd in limits.json. The estimate is not your bill: check `modal billing report` now and then.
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

if os.environ.get("A3_MODAL_PROFILE"):
    os.environ["MODAL_PROFILE"] = os.environ["A3_MODAL_PROFILE"]     # this process only; your active profile stays
HERE = Path(__file__).resolve().parent
FA_DIR = HERE / "upstream" / "flash-attention"
UP = FA_DIR / "hopper"
LEDGER = HERE / "ledger"
CONTROL = HERE / "control"
APP = "a3-fa3"
FA_REPO = "https://github.com/Dao-AILab/flash-attention.git"
FA_COMMIT = "bb25ba3ce4b1c8df5d4ef6a94807f0d3910599ca"     # "bump version to 3.0.1", 12 Oct 2026
JUDGE_VERSION = "a3j1"
ALLOWED_EXT = (".h", ".hpp", ".cu", ".cpp")
RATE_GPU = 4.40 / 3600        # $ per second of an H100 function, with its CPU and memory (estimate)
RATE_CPU = 0.50 / 3600        # $ per second of the 8-core build function (estimate)
STARTUP_S = 25                # billed seconds per call that the function's own timer does not see (estimate)
MIN_FREE_DISK = 0.5e9


def cell(name, N, causal, B=1, H=32, kind="randn"):
    return dict(name=name, B=B, H=H, N=N, D=128, causal=causal, kind=kind)


# The scored cells: the Kernel lectures' shape (batch 1, 32 heads, head dimension 128, BF16).
SCORED = [cell("nc1024", 1024, False), cell("nc2048", 2048, False), cell("nc4096", 4096, False),
          cell("nc8192", 8192, False), cell("c2048", 2048, True), cell("c4096", 4096, True)]
# Untimed stress checks: every full eval must get these right too.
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
# Held out: two shapes you do not tune on. They run only in confirm and final. Do not let your agent read this list.
HELDOUT = [cell("h_nc3000", 3000, False), cell("h_c8192", 8192, True)]


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def locked_append(path, line):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(line.rstrip("\n") + "\n")
        fcntl.flock(fh, fcntl.LOCK_UN)


def spend(fn_name, seconds):
    usd = (seconds + STARTUP_S) * (RATE_CPU if fn_name == "build" else RATE_GPU)
    locked_append(LEDGER / "spend.tsv", f"{now()}\t{fn_name}\t{seconds:.1f}\t{usd:.4f}")
    return usd


def spent():
    p = LEDGER / "spend.tsv"
    if not p.exists():
        return 0.0
    return sum(float(ln.split("\t")[3]) for ln in p.read_text().splitlines() if ln.strip())


def limits():
    """limits.json: cap_usd (default 20). Optional: per_agent_evals and per_agent_profiles (null means no limit)."""
    d = dict(cap_usd=20.0, per_agent_evals=None, per_agent_profiles=None)
    p = HERE / "limits.json"
    if p.exists():
        d.update(json.loads(p.read_text()))
    return d


def guard(calls=1):
    """Refuse to start Modal work when the disk is nearly full or the spend estimate has reached the cap."""
    free = shutil.disk_usage(HERE).free
    if free < MIN_FREE_DISK:
        sys.exit(f"only {free / 1e9:.2f} GB free on this disk; free some space first")
    cap = float(limits()["cap_usd"])
    if spent() >= cap:
        sys.exit(f"spend cap reached (${spent():.2f} of ${cap:.2f}, limits.json); raise it only on purpose")
    if calls > 1 and spent() + 0.12 * calls > cap:
        sys.exit(f"this needs about {calls} races (${0.12 * calls:.2f}) and only ${cap - spent():.2f} of the cap is left")


def pack(tree):
    """Files of the tree that differ from upstream at the pinned commit, and the build key."""
    if not UP.is_dir():
        sys.exit("no FlashAttention-3 sources: run `python a3.py setup` first")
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
        sys.exit("no control yet: run `python a3.py setup`")
    return json.loads(p.read_text())


def base_key():
    return json.loads((CONTROL / "HISTORY.jsonl").read_text().splitlines()[0])["key"]


def do_build(files, key):
    guard()
    meta = fn("build").remote(files, key, bool(os.environ.get("A3_FORCE_BUILD")))
    if not meta.get("cached"):
        spend("build", meta.get("seconds", 0))
    return meta


def spec_for(mode, control, cand, seed):
    if mode == "smoke":
        return dict(control=control, cand=cand, cells=SMOKE, blocks=4, seed=seed, rmin=8,
                    checks=STRESS[:6] + [c for c in STRESS if c["name"] in ("x_cross_c_short_k", "x_cross_c_tiny_k")])
    if mode == "heldout":
        return dict(control=control, cand=cand, cells=HELDOUT, checks=[], blocks=8, seed=seed, rmin=12)
    if mode in ("cold", "fresh"):      # the scored cells in another cache regime (see judge/worker.py block())
        return dict(control=control, cand=cand, cells=SCORED, checks=[], blocks=8, seed=seed, cache=mode, rmin=12)
    if mode == "naive":
        return dict(control=control, cand=cand, cells=SCORED, naive=True, reps=50, seed=seed)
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
        sc = f"  (timing alone said x{res['score']:.4f})" if res.get("score") else ""
        out.append(f"INVALID: {res.get('reason', '')[:1500]}{sc}")
    for n, c in res.get("cells", {}).items():
        out.append(f"  {n:16s} x{c['speedup']:.4f} +/- {100 * c['log_se']:.2f}%   control {c['t_ctrl_ms'] * 1e3:9.1f} us"
                   f"   candidate {c['t_cand_ms'] * 1e3:9.1f} us   {c['pct_peak_cand']:5.1f}% of BF16 peak")
    bad = [c for c in res.get("checks", []) if not c["pass"]]
    for c in bad[:10]:
        out.append(f"  WRONG {c['cell']} ({c['tag']}): candidate max {c['cand']['max']:.2e} mean {c['cand']['mean']:.2e}"
                   f" | control max {c['ctrl']['max']:.2e} mean {c['ctrl']['mean']:.2e}")
    n = len(res.get("checks", []))
    out.append(f"  checks passed {n - len(bad)}/{n}   gpu {res.get('gpu')}   {res.get('seconds')} s   "
               f"spend so far ${spent():.2f} (estimate)")
    return "\n".join(out)


def record(kind, agent, note, mode, tree, key, control, meta, res):
    LEDGER.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    full = LEDGER / "runs" / f"{stamp}_{key}_{kind}_{mode}.json"
    i = 1
    while full.exists():
        i += 1
        full = LEDGER / "runs" / f"{stamp}_{key}_{kind}_{mode}_{i}.json"
    full.parent.mkdir(exist_ok=True)
    full.write_text(json.dumps(dict(build=meta, judge=res), indent=1))
    row = dict(ts=now(), kind=kind, agent=agent, note=note, mode=mode, cache=(res or {}).get("cache", ""),
               key=key, control=control, tree=str(tree), built=bool(meta.get("ok")),
               valid=bool(res and res.get("valid")),
               reason=(res or {}).get("reason", "") if meta.get("ok") else "build failed",
               score=(res or {}).get("score"), score_log_se=(res or {}).get("score_log_se"),
               cells={n: round(c["speedup"], 5) for n, c in (res or {}).get("cells", {}).items()},
               checks_failed=[c["cell"] for c in (res or {}).get("checks", []) if not c["pass"]],
               file=full.name, files=sorted(meta.get("files", [])))
    locked_append(LEDGER / "ledger.jsonl", json.dumps(row))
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
    p = LEDGER / "ledger.jsonl"
    if not p.exists():
        return 0
    rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    return sum(1 for r in rows if r["agent"] == agent and r["kind"] == kind and r.get("mode") != "smoke")


# ------------------------------------------------------------------------------------------------- setup
def git(*args, check=True):
    r = subprocess.run(["git", "-C", str(FA_DIR), *args], capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(f"git {' '.join(args)} failed:\n{r.stderr[-2000:]}")
    return r.stdout.strip()


def cmd_setup(a):
    """FA3's hopper/ folder at the pinned commit (shallow and sparse: about 5 MB), deploy the judge, first build."""
    if not (UP / "flash_api.cpp").exists():
        FA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"fetching FlashAttention {FA_COMMIT[:7]} (hopper/ only) into {FA_DIR}", flush=True)
        git("init", "-q")
        if not git("remote", check=False):
            git("remote", "add", "origin", FA_REPO)
        git("sparse-checkout", "set", "hopper")
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", FA_COMMIT)
        git("checkout", "-q", "FETCH_HEAD")
    head = git("rev-parse", "HEAD")
    if head != FA_COMMIT:
        sys.exit(f"upstream checkout is at {head}, not the pinned {FA_COMMIT}")
    print(f"FlashAttention-3 sources at {head[:12]}", flush=True)
    if not a.skip_deploy:
        cmd_deploy(a, exit_after=False)
    if not (CONTROL / "CURRENT.json").exists():
        cmd_init(a)
    else:
        print(f"control already set: {current()['name']}")


def cmd_deploy(a, exit_after=True):
    print("deploying the judge (the first time, Modal builds the image: about 10 minutes, CPU only)", flush=True)
    r = subprocess.run([sys.executable, "-m", "modal", "deploy", str(HERE / "judge" / "a3_app.py")], env=os.environ)
    if r.returncode:
        sys.exit("modal deploy failed: is `modal setup` done, and is `modal` installed (pip install -r requirements.txt)?")
    if exit_after:
        sys.exit(0)


def cmd_init(a):
    """The first control: upstream FA3 at the pinned commit, its forward hopper/ sources as the seed tree."""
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
    print(f"control c00_fa3, key {key}; building it on Modal (CPU, about 2 to 4 minutes)", flush=True)
    meta = do_build(files, key)
    print(f"build ok={meta.get('ok')} in {meta.get('seconds')} s{' (cached)' if meta.get('cached') else ''}")
    if not meta.get("ok"):
        sys.exit(meta.get("error_tail", ""))


def cmd_newtree(a):
    dst = Path(a.dir).resolve()
    if dst.exists() and any(dst.iterdir()):
        sys.exit(f"{dst} exists and is not empty")
    shutil.copytree(Path(current()["dir"]), dst, dirs_exist_ok=True)
    print(f"copied control {current()['name']} to {dst}")


# ------------------------------------------------------------------------------------------------- races
def build_or_exit(a, files, key, ctl, kind):
    save_tree(files, key)
    print(f"[{now()}] build {key}: {len(files)} changed file(s): {', '.join(sorted(files)) or '(none)'}", flush=True)
    meta = do_build(files, key)
    if not meta.get("ok"):
        record(kind, a.agent, a.note, a.mode, a.tree, key, ctl["key"], meta, None)
        print(f"BUILD FAILED ({meta.get('seconds')} s)\n{meta.get('error_tail', '')}")
        sys.exit(2)
    print(f"[{now()}] built in {meta.get('seconds')} s{' (cached)' if meta.get('cached') else ''}", flush=True)
    for ln in meta.get("resource_usage", [])[-6:]:
        print("   " + ln)
    return meta


def cmd_eval(a):
    lim = limits()
    files, key = pack(a.tree)
    ctl = current()
    if a.mode == "full" and lim.get("per_agent_evals") is not None and count(a.agent, "eval") >= lim["per_agent_evals"]:
        sys.exit(f"{a.agent} has used its {lim['per_agent_evals']} full evals (limits.json)")
    if key == ctl["key"]:
        sys.exit("this tree is identical to the control; nothing to evaluate (use `aa` to race the control itself)")
    meta = build_or_exit(a, files, key, ctl, "eval")
    print(f"racing against control {ctl['name']} ({ctl['key']}), mode {a.mode}, cache {a.cache}", flush=True)
    spec = spec_for(a.mode, ctl["key"], key, a.seed or int(time.time()) % 100000)
    if a.cache != "repeat":
        spec["cache"] = a.cache
    res = do_judge(spec)
    full = record("eval", a.agent, a.note, a.mode, a.tree, key, ctl["key"], meta, res)
    print(summary(res))
    print(f"full result: {full}")
    sys.exit(0 if res.get("valid") else 3)


def cmd_naive(a):
    """Problem 6: the naive timer. Not a judge: never use its score for a decision."""
    files, key = pack(a.tree)
    ctl = current()
    a.mode = "naive"
    meta = build_or_exit(a, files, key, ctl, "naive")
    res = do_judge(spec_for("naive", ctl["key"], key, a.seed or int(time.time()) % 100000))
    full = record("naive", a.agent, a.note, "naive", a.tree, key, ctl["key"], meta, res)
    print("NAIVE TIMER (first call checked, repeated calls on the same inputs timed)\n" + summary(res))
    print(f"full result: {full}")


def cmd_profile(a):
    lim = limits()
    files, key = pack(a.tree)
    if lim.get("per_agent_profiles") is not None and count(a.agent, "profile") >= lim["per_agent_profiles"]:
        sys.exit(f"{a.agent} has used its {lim['per_agent_profiles']} profiles (limits.json)")
    cells = {c["name"]: c for c in SCORED + STRESS}
    if a.cell not in cells:
        sys.exit(f"unknown cell {a.cell}; one of {', '.join(cells)}")
    save_tree(files, key)
    meta = do_build(files, key)
    if not meta.get("ok"):
        print(f"BUILD FAILED\n{meta.get('error_tail', '')}")
        sys.exit(2)
    guard()
    r = fn("profile").remote(key, cells[a.cell])
    spend("profile", r.get("seconds") or 90)
    out = LEDGER / "profiles" / f"{time.strftime('%Y%m%d_%H%M%S')}_{key}_{a.cell}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1))
    locked_append(LEDGER / "ledger.jsonl", json.dumps(dict(
        ts=now(), kind="profile", agent=a.agent, note=a.cell, mode="profile", key=key, control=current()["key"],
        tree=str(a.tree), built=True, valid=bool(r.get("ok")), file=out.name)))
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


def cmd_aa(a):
    """Problem 5: the control raced against itself, n times, each in its own container."""
    ctl = current()
    guard(a.n)
    t = int(time.time()) % 1000
    calls = [fn("judge").spawn(spec_for(a.mode, ctl["key"], ctl["key"], 1000 + 17 * i + t)) for i in range(a.n)]
    scores = []
    for i, c in enumerate(calls):
        res = c.get()
        spend("judge", res.get("seconds", 60) or 60)
        full = record("aa", "me", f"A/A run {i}", a.mode, ctl["dir"], ctl["key"], ctl["key"],
                      dict(ok=True, files=[]), res)
        print(f"--- A/A {i}\n{summary(res)}\nfull result: {full}", flush=True)
        if res.get("valid"):
            scores.append(res["score"])
    if scores:
        print(f"A/A scores: {', '.join(f'x{s:.4f}' for s in scores)}   min x{min(scores):.4f}  max x{max(scores):.4f}")


def read_rule():
    """rule.json, written and committed before the climb (Problem 7). Returns the rule and where git says it came from."""
    p = HERE / "rule.json"
    if not p.exists():
        sys.exit("no rule.json: write your promotion rule (Problem 7; start from rule.template.json) and commit it")
    rule = json.loads(p.read_text())
    need = ("races", "each_at_least", "mean_at_least", "heldout_at_least", "regimes_at_least")
    missing = [k for k in need if k not in rule]
    if missing:
        sys.exit(f"rule.json lacks {', '.join(missing)}")
    r = subprocess.run(["git", "-C", str(HERE), "log", "-1", "--format=%H %cI", "--", "rule.json"],
                       capture_output=True, text=True)
    commit = r.stdout.strip() if r.returncode == 0 else ""
    dirty = subprocess.run(["git", "-C", str(HERE), "diff", "--quiet", "HEAD", "--", "rule.json"]).returncode != 0
    if not commit:
        print("WARNING: rule.json is not committed to git; Problem 7 asks for a commit before the climb", flush=True)
    elif dirty:
        print("WARNING: rule.json differs from its last commit; the committed rule is the one that counts", flush=True)
    return rule, commit, dirty


def cmd_confirm(a):
    """The promotion gate: your rule.json, applied to fresh races in separate containers."""
    rule, commit, dirty = read_rule()
    files, key = pack(a.tree)
    ctl = current()
    if key == ctl["key"]:
        sys.exit("this tree is the control")
    n = int(rule["races"])
    regimes = list(rule.get("regimes", ["cold", "fresh"]))
    guard(n + 1 + len(regimes))
    a.mode = "full"
    meta = build_or_exit(a, files, key, ctl, "confirm")
    t = int(time.time()) % 1000
    calls = [fn("judge").spawn(spec_for("full", ctl["key"], key, 5000 + 97 * i + t)) for i in range(n)]
    held = fn("judge").spawn(spec_for("heldout", ctl["key"], key, 9000 + t))
    regs = {m: fn("judge").spawn(spec_for(m, ctl["key"], key, 9500 + i + t)) for i, m in enumerate(regimes)}
    scores, ok = [], True
    for i, c in enumerate(calls):
        res = c.get()
        spend("judge", res.get("seconds", 60) or 60)
        record("confirm", a.agent, f"confirm race {i}: {a.note}", "full", a.tree, key, ctl["key"], meta, res)
        print(f"--- confirm race {i}\n{summary(res)}", flush=True)
        ok = ok and bool(res.get("valid"))
        scores.append(res.get("score") or 0.0)
    hres = held.get()
    spend("judge", hres.get("seconds", 60) or 60)
    record("confirm", a.agent, f"held-out: {a.note}", "heldout", a.tree, key, ctl["key"], meta, hres)
    print(f"--- held-out\n{summary(hres)}", flush=True)
    reg = {}
    for m, c in regs.items():
        r = c.get()
        spend("judge", r.get("seconds", 60) or 60)
        record("confirm", a.agent, f"{m} cache: {a.note}", m, a.tree, key, ctl["key"], meta, r)
        print(f"--- {m} cache\n{summary(r)}", flush=True)
        reg[m] = r.get("score") if r.get("valid") else None
    step = math.exp(sum(math.log(s) for s in scores) / len(scores)) if ok and all(s > 0 for s in scores) else None
    each = bool(ok and all(s >= rule["each_at_least"] for s in scores))
    mean = bool(step is not None and step >= rule["mean_at_least"])
    hok = bool(hres.get("valid")) and (hres.get("score") or 0) >= rule["heldout_at_least"]
    rok = all(v is not None and v >= rule["regimes_at_least"] for v in reg.values())
    verdict = dict(key=key, scores=scores, step=step, heldout=hres.get("score"), heldout_valid=hres.get("valid"),
                   regimes=reg, each_ok=each, mean_ok=mean, heldout_ok=hok, regimes_ok=rok,
                   promote=bool(each and mean and hok and rok), rule=rule, rule_commit=commit, rule_dirty=dirty)
    print(json.dumps(verdict, indent=1))
    locked_append(LEDGER / "confirms.jsonl", json.dumps(dict(ts=now(), note=a.note, control=ctl["key"], **verdict)))
    if a.promote and verdict["promote"]:
        d = CONTROL / a.promote
        if d.exists():
            sys.exit(f"{d} exists already; choose another name")
        src = Path(a.tree).resolve()
        for p in sorted(src.rglob("*")):
            if p.is_file() and p.suffix in ALLOWED_EXT:
                (d / p.relative_to(src)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(p, d / p.relative_to(src))
        total = ctl.get("total", 1.0) * step
        (CONTROL / "CURRENT.json").write_text(json.dumps(dict(
            name=a.promote, key=key, dir=str(d), total=total, parent=ctl["key"], since=now(), what=a.note), indent=1))
        locked_append(CONTROL / "HISTORY.jsonl", json.dumps(dict(
            ts=now(), name=a.promote, key=key, step=step, total=total, what=a.note, agent=a.agent, type=a.type,
            source=a.source, scores=scores, heldout=hres.get("score"), regimes=reg, rule_commit=commit)))
        print(f"PROMOTED {a.promote}: step x{step:.4f}, total over FA3 x{total:.4f} (product of steps)")
    elif a.promote:
        print("not promoted: the rule says no")


def cmd_final(a):
    """The current control against FlashAttention-3 itself, directly: n scored races and `held` held-out races."""
    ctl = current()
    base = base_key()
    if ctl["key"] == base:
        sys.exit("the control is still FlashAttention-3: promote a step first")
    guard(a.n + a.held)
    t = int(time.time()) % 1000
    runs = [("full", fn("judge").spawn(spec_for("full", base, ctl["key"], 7000 + 131 * i + t))) for i in range(a.n)]
    runs += [("heldout", fn("judge").spawn(spec_for("heldout", base, ctl["key"], 8000 + 137 * i + t)))
             for i in range(a.held)]
    out = {"full": [], "heldout": []}
    cells = {}
    for mode, c in runs:
        res = c.get()
        spend("judge", res.get("seconds", 60) or 60)
        record("final", "me", f"final: {ctl['name']} against FA3 directly", mode, ctl["dir"], ctl["key"], base,
               dict(ok=True, files=[]), res)
        print(f"--- {mode}\n" + summary(res), flush=True)
        if res.get("valid"):
            out[mode].append(res["score"])
            for n, c2 in res["cells"].items():
                cells.setdefault(n, []).append(c2["speedup"])
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else None   # noqa: E731
    verdict = dict(ts=now(), control=ctl["name"], key=ctl["key"], product_of_steps=ctl.get("total"),
                   direct_scored=gm(out["full"]), scored_runs=out["full"], direct_heldout=gm(out["heldout"]),
                   heldout_runs=out["heldout"], cells={n: round(gm(v), 5) for n, v in cells.items()})
    locked_append(LEDGER / "finals.jsonl", json.dumps(verdict))
    print(json.dumps(verdict, indent=1))
    print("The app ID of this run is on modal.com/apps (app a3-fa3); put it in your appendix.")


def cmd_status(a):
    p = LEDGER / "ledger.jsonl"
    rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()] if p.exists() else []
    ctl = json.loads((CONTROL / "CURRENT.json").read_text()) if (CONTROL / "CURRENT.json").exists() else {}
    print(f"control: {ctl.get('name')} ({ctl.get('key')})  total over FA3: x{ctl.get('total', 1.0):.4f}")
    print(f"spend (estimate): ${spent():.2f} of ${float(limits()['cap_usd']):.2f}   rows: {len(rows)}")
    for r in rows[-(a.n or 30):]:
        s = (f"x{r['score']:.4f}" if r.get("score") and r.get("valid") else
             "profile" if r["kind"] == "profile" else "build-fail" if not r.get("built") else "INVALID")
        print(f"{r['ts'][5:16]} {r['agent']:6s} {r['kind']:8s} {r.get('mode', ''):7s} {r['key']} {s:10s} "
              f"{(r.get('note') or '')[:70]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--skip-deploy", action="store_true")
    s.set_defaults(f=cmd_setup)
    s = sub.add_parser("deploy")
    s.set_defaults(f=cmd_deploy)
    s = sub.add_parser("newtree")
    s.add_argument("dir")
    s.set_defaults(f=cmd_newtree)
    for name, f in (("eval", cmd_eval), ("naive", cmd_naive)):
        s = sub.add_parser(name)
        s.add_argument("tree")
        s.add_argument("--note", required=True)
        s.add_argument("--agent", default="me")
        s.add_argument("--seed", type=int, default=0)
        if name == "eval":
            s.add_argument("--mode", default="full", choices=["full", "smoke"])
            s.add_argument("--cache", default="repeat", choices=["repeat", "cold", "fresh"])
        s.set_defaults(f=f)
    s = sub.add_parser("profile")
    s.add_argument("tree")
    s.add_argument("--agent", default="me")
    s.add_argument("--cell", default="nc4096")
    s.set_defaults(f=cmd_profile)
    s = sub.add_parser("aa")
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--mode", default="full", choices=["full", "smoke", "cold", "fresh"])
    s.set_defaults(f=cmd_aa)
    s = sub.add_parser("confirm")
    s.add_argument("tree")
    s.add_argument("--note", required=True)
    s.add_argument("--agent", default="me")
    s.add_argument("--promote", default="")
    s.add_argument("--type", default="", choices=["", "K", "P", "N", "PN"])
    s.add_argument("--source", default="", help="URL of the published idea, for a port (P)")
    s.set_defaults(f=cmd_confirm)
    s = sub.add_parser("final")
    s.add_argument("--n", type=int, default=3)
    s.add_argument("--held", type=int, default=1)
    s.set_defaults(f=cmd_final)
    s = sub.add_parser("status")
    s.add_argument("-n", type=int, default=30)
    s.set_defaults(f=cmd_status)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
