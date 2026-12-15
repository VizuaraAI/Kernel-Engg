#!/usr/bin/env python3
"""Round o2 coordinator driver (14 Dec 2026). Races PRE-BUILT keys under the lab's FROZEN judge.

lab.py's eval/confirm always rebuild a tree with the judge app's own CUDA 13.0 image, so they cannot race a build
made with another toolchain. This driver reuses lab.py itself for everything that defines the protocol — spec_for()
(cells, blocks, seeds layout, stress checks), fn("judge") (the frozen deployed judge), record() (the ledger),
spend() — and only swaps WHICH PRE-BUILT KEYS the spec names. Nothing about timing, checks or promotion thresholds
is redefined here; confirmkey copies cmd_confirm's verdict logic with lab.py's own default thresholds.

    python3 tools/o2.py tcbuild stock --key tc51_784d6759              build stock FA3 with the new toolchain
    python3 tools/o2.py tcbuild <tree> --key tc51_xxxxxxx              build a tree with the new toolchain
    python3 tools/o2.py race <control_key> <cand_key> --agent O2tc --note "..." [--mode smoke|full] [--seed N]
    python3 tools/o2.py confirmkey <cand_key> --note "..." [--control KEY]     3 races + held-out + cold + fresh
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import lab  # noqa: E402  (sets MODAL_PROFILE for this process only)


def tc_fn():
    import modal
    return modal.Function.from_name("fa-rsi-tc", "build_tc")


def cmd_tcbuild(a):
    files = {} if a.tree == "stock" else lab.pack(a.tree)[0]
    if a.tree != "stock":
        base_key = lab.pack(a.tree)[1]
        print(f"tree {a.tree}: {len(files)} changed file(s), lab key {base_key}")
    print(f"[{lab.now()}] toolchain build {a.key}: {len(files)} changed file(s)", flush=True)
    meta = tc_fn().remote(files, a.key, bool(a.force))
    if not meta.get("cached"):
        lab.spend("build", meta.get("seconds", 0))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("files",)}, indent=1)[:4000])
    if not meta.get("ok"):
        print("BUILD FAILED\n" + meta.get("error_tail", ""))
        sys.exit(2)
    for ln in meta.get("resource_usage", [])[-8:]:
        print("   " + ln)


def cmd_race(a):
    spec = lab.spec_for(a.mode, a.control, a.cand, a.seed or int(time.time()) % 100000)
    if a.cache != "repeat":
        spec["cache"] = a.cache
        a.note = f"[{a.cache} cache] {a.note}"
    print(f"[{lab.now()}] race: control {a.control} vs cand {a.cand}, mode {a.mode}", flush=True)
    res = lab.do_judge(spec)
    meta = dict(ok=True, files=[], prebuilt=True)
    full = lab.record("eval", a.agent, a.note, a.mode, f"key:{a.cand}", a.cand, a.control, meta, res)
    print(lab.summary(res))
    print(f"full result: {full}")
    sys.exit(0 if res.get("valid") else 3)


def cmd_confirmkey(a):
    """cmd_confirm's protocol and verdict logic, for a key that is already built (no rebuild, nothing else changed):
    `runs` full races + held-out + cold + fresh in separate containers, lab.py's own default thresholds."""
    ctl = a.control or lab.current()["key"]
    meta = dict(ok=True, files=[], prebuilt=True)
    calls = [lab.fn("judge").spawn(lab.spec_for("full", ctl, a.cand, 5000 + 97 * i + int(time.time()) % 1000))
             for i in range(a.runs)]
    held = lab.fn("judge").spawn(lab.spec_for("heldout", ctl, a.cand, 9000 + int(time.time()) % 1000))
    regimes = {m: lab.fn("judge").spawn(lab.spec_for(m, ctl, a.cand, 9500 + i + int(time.time()) % 1000))
               for i, m in enumerate(("cold", "fresh"))}
    scores, ok = [], True
    for i, c in enumerate(calls):
        res = c.get()
        lab.spend("judge", res.get("seconds", 60) or 60)
        lab.record("confirm", a.agent, f"confirm run {i}: {a.note}", "full", f"key:{a.cand}", a.cand, ctl, meta, res)
        print(f"--- confirm {i}\n{lab.summary(res)}", flush=True)
        ok = ok and bool(res.get("valid"))
        scores.append(res.get("score") or 0.0)
    hres = held.get()
    lab.spend("judge", hres.get("seconds", 60) or 60)
    lab.record("confirm", a.agent, f"held-out: {a.note}", "heldout", f"key:{a.cand}", a.cand, ctl, meta, hres)
    print(f"--- held-out\n{lab.summary(hres)}", flush=True)
    reg = {}
    for m, c in regimes.items():
        r = c.get()
        lab.spend("judge", r.get("seconds", 60) or 60)
        lab.record("confirm", a.agent, f"{m}-cache regime: {a.note}", m, f"key:{a.cand}", a.cand, ctl, meta, r)
        print(f"--- {m} cache\n{lab.summary(r)}", flush=True)
        reg[m] = r.get("score") if r.get("valid") else None
    thr, floor, regime_slack, heldout_slack = 0.003, 0.001, 0.003, 0.005   # lab.py cmd_confirm defaults, unchanged
    step = math.exp(sum(math.log(s) for s in scores) / len(scores)) if ok and scores and min(scores) > 0 else None
    agree = bool(ok and step and all(s >= 1 + floor for s in scores) and step >= 1 + thr)
    hok = bool(hres.get("valid")) and (hres.get("score") or 0) >= 1 - heldout_slack
    rok = all(v is not None and v >= 1 - regime_slack for v in reg.values())
    verdict = dict(key=a.cand, scores=scores, step=step, heldout=hres.get("score"), heldout_valid=hres.get("valid"),
                   threshold=thr, floor=floor, agree=agree, heldout_ok=hok, regimes=reg, regimes_ok=rok,
                   promote=bool(agree and hok and rok))
    print(json.dumps(verdict, indent=1))
    lab.locked_append(lab.LEDGER / "confirms.jsonl", json.dumps(dict(ts=lab.now(), note=a.note, control=ctl, **verdict)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("tcbuild")
    s.add_argument("tree")
    s.add_argument("--key", required=True)
    s.add_argument("--force", action="store_true")
    s.set_defaults(f=cmd_tcbuild)
    s = sub.add_parser("race")
    s.add_argument("control")
    s.add_argument("cand")
    s.add_argument("--agent", default="O2tc")
    s.add_argument("--note", required=True)
    s.add_argument("--mode", default="full", choices=["full", "smoke"])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--cache", default="repeat", choices=["repeat", "cold", "fresh"])
    s.set_defaults(f=cmd_race)
    s = sub.add_parser("confirmkey")
    s.add_argument("cand")
    s.add_argument("--control", default="")
    s.add_argument("--note", required=True)
    s.add_argument("--agent", default="O2tc")
    s.add_argument("--runs", type=int, default=3)
    s.set_defaults(f=cmd_confirmkey)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
