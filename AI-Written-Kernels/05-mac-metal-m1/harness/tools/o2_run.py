#!/usr/bin/env python3
"""Outer-loop round 2 overnight runner (14 Dec 2026).

The machine ran other heavy work all evening (loadavg 5-9, swap 9-11 GB), and the lab's rules
gate every timing block: the frozen judge's wait_for_swap holds below 5.5 GB of swap, and this
round additionally waits for loadavg < 4. This runner does the waiting, then judges the three
round-2 engine candidates with the UNMODIFIED tools/e2e_ab.py sandwich rule (3 won sandwiches,
256/256 tokens exact in every candidate run), chains promotions, re-runs the final staircase in
one quiet session, and regenerates the deliverable JSON after every state change. If the machine
never quiets before the 05:00 deadline, everything stays honestly marked pending.

It never edits the judge; it only calls the existing tools.
"""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "judge"))
import judge  # read-only use: swap_mb (same import e2e_ab.py makes)

SESS = os.path.join(ROOT, "ledger/sessions.jsonl")
DEADLINE = time.mktime((2026, 12, 15, 5, 0, 0, 0, 0, -1))   # 05:00 IST, 15 Dec (lecture 07:00)
PY = sys.executable or "python3"

EVALS = [  # (id, flag, slug for staircase, idea text, source)
    ("o2-E7", "--fuse-glu", "fused gate/up GLU (llama.cpp 5e2a182)",
     "[outer:o2-E7] fused gate/up GLU: one matvec_glu kernel computes the gate and up row dots "
     "(k03's exact math) and stores silu(g)*u, replacing gate matvec + up matvec + silu_mul "
     "(-60 dispatches/token), ported from llama.cpp's OpenCL decode-path fusion (raced, 13 Dec)",
     "https://github.com/ggml-org/llama.cpp/commit/5e2a182"),
    ("o2-E6", "--fuse-add", "matvec-store residual add (llama.cpp MUL_MAT_ADD)",
     "[outer:o2-E6] residual add folded into the matvec store: matvec_add writes "
     "y[row] = y[row] + W.x for the o and down projections (-60 dispatches/token), ported from "
     "llama.cpp Metal's MUL_MAT_ADD fusion ('residual added in the few-row MMA store')",
     "https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-fusion.h"),
    ("o2-E8", "--fuse-qkv", "fused q|k|v (metalSPARSE)",
     "[outer:o2-E8] q|k|v as one 960-row matvec (-60 dispatches/token): E4's qkv half retried "
     "alone on top of the round-2 control, per its published source (fused QKV GEMV)",
     "https://arxiv.org/abs/2611.14545"),
]


def log(what, **kw):
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "what": what,
           "loadavg": round(os.getloadavg()[0], 2), "swap_mb": judge.swap_mb(), **kw}
    with open(SESS, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    return row


def wait_quiet(tag):
    """Hold until loadavg < 4 AND swap < 5.5 GB (the lab's timing-session conditions), or deadline."""
    waited = False
    while time.time() < DEADLINE:
        la, sw = os.getloadavg()[0], judge.swap_mb()
        if la < 4.0 and sw < 5500:
            log("quiet", tag=tag, waited=waited)
            return True
        if not waited:
            log("waiting", tag=tag)
            waited = True
        time.sleep(60)
    log("deadline", tag=tag)
    return False


def last_ledger_row():
    with open(os.path.join(ROOT, "ledger/attempts.jsonl")) as f:
        return json.loads(f.readlines()[-1])


def regen_json():
    subprocess.run([PY, os.path.join(ROOT, "tools/make_o2_json.py")], cwd=ROOT)


def main():
    log("o2_run start")
    control = "--lookahead"
    promoted_flags, promoted_steps, results = [], [], []
    for eid, flag, slug, idea, src in EVALS:
        if not wait_quiet(eid):
            results.append((eid, "skipped: deadline before a quiet session"))
            continue
        cand = control + " " + flag
        log("eval start", id=eid, control=control, cand=cand)
        r = subprocess.run([PY, os.path.join(ROOT, "tools/e2e_ab.py"), "--binary", "bench/engine_next",
                            f"--control={control}", f"--cand={cand}", "--idea", idea, "--source", src,
                            "--id", eid], cwd=ROOT, capture_output=True, text=True)
        print(r.stdout[-2000:], r.stderr[-500:], flush=True)
        row = last_ledger_row()
        ok = row.get("idea_id") == eid
        prom = bool(ok and row.get("promoted"))
        log("eval done", id=eid, promoted=prom, tps=row.get("tps") if ok else None,
            wins=row.get("sandwich_wins") if ok else None)
        results.append((eid, "promoted" if prom else "not promoted"))
        if prom:
            control = cand
            promoted_flags.append(flag)
            promoted_steps.append((slug, list(promoted_flags)))
        regen_json()

    # ---- final staircase: old steps + one cumulative row per promoted round-2 step ----------
    base = [
        {"name": "v0: k00_plain, CPU waits each token", "kernel": "kernels/k00_plain.metal", "flags": ["--sync"]},
        {"name": "k01_simd_row", "kernel": "kernels/k01_simd_row.metal", "flags": ["--sync"]},
        {"name": "k02_half4", "kernel": "kernels/k02_half4.metal", "flags": ["--sync"]},
        {"name": "k03_unroll_k", "kernel": "kernels/k03_unroll_k.metal", "flags": ["--sync"]},
        {"name": "k03 + one-token lookahead (E1)", "kernel": "kernels/k03_unroll_k.metal", "flags": ["--lookahead"]},
    ]
    for slug, flags in promoted_steps:
        base.append({"name": "+ " + slug, "kernel": "kernels/k03_unroll_k.metal",
                     "flags": ["--lookahead"] + flags})
    for eid, flag, slug, _, _ in EVALS:   # unpromoted candidates shown as info rows, like 10 Dec did
        if flag not in promoted_flags and any(x[0] == eid and x[1] == "not promoted" for x in results):
            base.append({"name": f"info: + {slug} (not promoted)", "kernel": "kernels/k03_unroll_k.metal",
                         "flags": ["--lookahead"] + promoted_flags + [flag]})
    json.dump(base, open(os.path.join(ROOT, "bench/staircase_configs.json"), "w"), indent=1)

    if wait_quiet("staircase"):
        log("staircase start", configs=len(base))
        r = subprocess.run([PY, os.path.join(ROOT, "tools/staircase.py")], cwd=ROOT,
                           capture_output=True, text=True)
        print(r.stdout[-2500:], r.stderr[-500:], flush=True)
        log("staircase", note="final staircase re-run in one session (interleaved, median of 3)")

    # ---- freeze the promoted configuration and rebuild ./engine ----------------------------
    if promoted_flags:
        with open(os.path.join(ROOT, "kernels/ENGINE_FLAGS"), "w") as f:
            f.write(" ".join(promoted_flags) + "\n")
    r = subprocess.run(["clang", "-O2", "-fobjc-arc", "-framework", "Metal", "-framework",
                        "Foundation", "-framework", "CoreGraphics", "src/engine.m", "-o", "engine"],
                       cwd=ROOT, capture_output=True, text=True)
    ver = subprocess.run([os.path.join(ROOT, "engine"), "--ref", "ref/ref.json", "--reps", "1",
                          "--json"], cwd=ROOT, capture_output=True, text=True)
    try:
        exact = json.loads(ver.stdout.strip().splitlines()[-1])["exact"]
    except Exception:
        exact = False
    log("rebuild", default_flags=promoted_flags, exact=bool(exact))

    regen_json()
    with open(os.path.join(ROOT, "STATUS.md"), "a") as f:
        f.write(f"\n## Overnight judged results (written by tools/o2_run.py, "
                f"{time.strftime('%a %d %b %H:%M IST')})\n")
        for eid, res in results:
            f.write(f"- {eid}: {res}\n")
        f.write(f"- Promoted default flags: {' '.join(promoted_flags) if promoted_flags else 'none'} "
                f"(kernels/ENGINE_FLAGS); ./engine rebuilt, 256/256 exact: {bool(exact)}.\n")
        f.write("- Judged by the unmodified sandwich rule; losses recorded in the ledger. "
                "Final staircase in bench/staircase.json; deliverable JSON regenerated.\n")
    log("o2_run done", results=dict(results))


if __name__ == "__main__":
    main()
