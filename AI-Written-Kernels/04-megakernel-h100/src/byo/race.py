"""Outer-loop race driver (14 Dec 2026): interleaved A/B blocks of the lab's own measurement, unchanged.

byo.py stays the judge and the stopwatch: build/reference/judge/timeit are imported and called as they are.
A race is two built kernels, each of which must first pass byo's token-exact judge on both attention paths
(short and wide, all 53 positions) exactly as byo.main runs it. Only then are they timed, in interleaved
blocks (default X Y Y X Y X X Y); one block = one byo.timeit call (5 warm-up calls, median of `samples`
synced calls, mean of `samples` back-to-back calls). Per arm we report the median over its blocks of
pipelined_call_us (the climb's headline number) and complete_call_us; after timing, each arm is judged
again. Arms are deduplicated across races, so a chain of races shares one build of each kernel.

    python /lab/byo/race.py --model HuggingFaceTB/SmolLM-135M --out $OUT/races.json \
        --races-file /lab/byo/cands/races_r1.json

Each race: {"name": ..., "x": ARM, "y": ARM}; ARM = {"name", "kernel" (path relative to this folder),
"define" (list of NAME=VALUE for -DCFG_*), optional "G", "T", "per_sm"}. Give every arm a TAG=... define of
its own: two arms that compile to the same hash would otherwise share one .so and its device pointers.
"""
import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import byo


def mkargs(spec):
    return argparse.Namespace(kernel=spec.get("kernel", "byo_kernel.cu"), G=spec.get("G", 132),
                              T=spec.get("T", 1024), define=spec.get("define", []), per_sm=spec.get("per_sm", 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--races", default=None, help="JSON list of {name, x: ARM, y: ARM}")
    ap.add_argument("--races-file", default=None)
    ap.add_argument("--pattern", default="XYYXYXXY")
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--cap", type=int, default=512)
    args = ap.parse_args()
    races = json.loads(Path(args.races_file).read_text() if args.races_file else args.races)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    cfg = model.config

    arms = {}   # one build per distinct arm spec
    for r in races:
        for k in ("x", "y"):
            key = json.dumps(r[k], sort_keys=True)
            if key not in arms:
                arms[key] = {"spec": r[k], "name": r[k].get("name", "?")}
    for a in arms.values():
        try:
            # an arm may ask for another toolchain on PATH (e.g. a newer nvcc): byo.build's compile step is
            # untouched, it just resolves `nvcc` through the environment like always
            prepend = a["spec"].get("path_prepend")
            old_path = os.environ["PATH"]
            if prepend:
                if not os.path.isdir(prepend):
                    raise SystemExit(f"path_prepend missing: {prepend}")
                os.environ["PATH"] = prepend + ":" + old_path
            try:
                lib, bufs, info = byo.build(model, cfg, mkargs(a["spec"]), args.cap)
            finally:
                os.environ["PATH"] = old_path
            a.update(lib=lib, bufs=bufs, info=info, built=True)
            print("BUILT", a["name"], json.dumps(a["spec"]), flush=True)
        except BaseException as e:            # nvcc or fit failure: record it, race the rest
            a.update(built=False, error=str(e)[:2000])
            print("BUILD FAILED", a["name"], a["error"][:200], flush=True)

    seq, scores = byo.reference(model, tok)   # plain PyTorch float32, greedy: the frozen reference
    del model
    torch.cuda.empty_cache()

    for a in arms.values():
        if not a.get("built"):
            continue
        lib, bufs = a["lib"], a["bufs"]
        try:
            lib.mk_set_wide(1 << 30)          # judge the short-conversation path ...
            j = byo.judge(lib, bufs, seq, scores)
            lib.mk_set_wide(0)                # ... and the long-conversation path, same tokens
            jw = byo.judge(lib, bufs, seq, scores)
            j["passed"] = bool(j["passed"] and jw["passed"])
            j["wide_same"], j["wide_err"] = jw["same_next_token"], jw["worst_rel_error"]
            lib.mk_set_wide(192)
        except BaseException as e:            # a kernel error or a hung barrier is a fail, not a crash
            j = {"passed": False, "error": str(e)[:500]}
        a["judge"] = j
        print("ARM", a["name"], json.dumps(j), flush=True)

    out = {"model": args.model, "gpu": torch.cuda.get_device_name(), "pattern": args.pattern,
           "samples": args.samples, "races": []}
    for r in races:
        X = arms[json.dumps(r["x"], sort_keys=True)]
        Y = arms[json.dumps(r["y"], sort_keys=True)]
        row = {"name": r["name"], "x": X["name"], "y": Y["name"],
               "x_judge": X.get("judge", {"passed": False, "error": X.get("error", "build failed")}),
               "y_judge": Y.get("judge", {"passed": False, "error": Y.get("error", "build failed")})}
        if X.get("built") and Y.get("built") and X["judge"]["passed"] and Y["judge"]["passed"]:
            blocks = []
            for c in args.pattern:
                a = X if c.upper() == "X" else Y
                # an arm may run its production path with a different wide-at switch (judged on BOTH paths
                # above, unchanged); the lab's default is 192, like byo.main
                a["lib"].mk_set_wide(int(a["spec"].get("wide_at", 192)))
                t = byo.timeit(a["lib"], a["bufs"], args.samples)
                blocks.append({"arm": a["name"], "pipelined_us": t["pipelined_call_us"],
                               "complete_us": t["complete_call_us"], "event_us": t["kernel_event_us"]})
                print("BLOCK", r["name"], a["name"], round(t["pipelined_call_us"], 2),
                      round(t["complete_call_us"], 2), flush=True)
            row["blocks"] = blocks
            for key in ("pipelined_us", "complete_us"):
                xs = [b[key] for b in blocks if b["arm"] == X["name"]]
                ys = [b[key] for b in blocks if b["arm"] == Y["name"]]
                row[key] = {"x_blocks": xs, "y_blocks": ys,
                            "x_median": statistics.median(xs), "y_median": statistics.median(ys),
                            "y_vs_x": statistics.median(ys) / statistics.median(xs)}
            for a in (X, Y):                  # judge again after timing: the race never loosens the check
                a["lib"].mk_set_wide(1 << 30)
                jj = byo.judge(a["lib"], a["bufs"], seq, scores)
                a["lib"].mk_set_wide(192)
                row.setdefault("rejudge", {})[a["name"]] = {"same": jj["same_next_token"], "passed": jj["passed"]}
            print("RACE", r["name"], X["name"], round(row["pipelined_us"]["x_median"], 1), "vs",
                  Y["name"], round(row["pipelined_us"]["y_median"], 1),
                  "ratio", round(row["pipelined_us"]["y_vs_x"], 4), flush=True)
        else:
            print("RACE", r["name"], "skipped: a kernel failed to build or to pass the judge", flush=True)
        out["races"].append(row)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", args.out, flush=True)


main()
