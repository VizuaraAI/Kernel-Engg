#!/usr/bin/env python3
"""The knob-only arm: no model in the loop. It turns the settings FlashAttention-3 already exposes and nothing else.

    python3 knobs.py make            write one tree per configuration under swarm/knobs/
    python3 knobs.py run [--par 3]   evaluate every tree against the control with lab.py (agent id KNOB)
    python3 knobs.py table           per-cell table of what each configuration did

The settings (all are constants in FA3's own source, hopper/tile_size.h and hopper/flash_fwd_launch_template.h):
  kBlockM x kBlockN   rows of Q and of K per tile
  RS                  P V product reads P from registers (true) or from shared memory (false)
  OVL                 softmax of one tile overlaps the GEMMs of the next inside a warp group (IntraWGOverlap)
  stages              tiles of K and V the TMA loader may hold ahead
  cluster             two programs share one K/V broadcast (non-causal only)
Causal and non-causal attention are separate kernels, so each tree carries one non-causal and one causal setting and
the per-cell scores tell them apart.
"""
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LAB = Path(__file__).resolve().parent
OUT = LAB / "swarm" / "knobs"
BASE = dict(M=128, N=176, RS=True, OVL=True, S=2, cluster=True)
BASE_C = dict(M=128, N=128, RS=True, OVL=True, S=2)

NC = [  # non-causal settings
    dict(N=128), dict(N=144), dict(N=160), dict(N=192), dict(N=192, OVL=False), dict(N=176, OVL=False),
    dict(N=144, RS=False), dict(N=128, RS=False), dict(M=192, N=128, RS=False), dict(N=112, S=3), dict(N=96, S=3),
    dict(cluster=False), dict(N=160, cluster=False), dict(M=192, N=112, RS=False),
]
CA = [  # causal settings
    dict(N=96), dict(N=112), dict(N=144), dict(N=160), dict(N=176), dict(N=192, OVL=False), dict(OVL=False),
    dict(RS=False), dict(N=144, RS=False), dict(M=192, N=128, RS=False), dict(N=112, S=3), dict(N=96, S=3),
    dict(N=80, S=3), dict(M=192, N=112, RS=False),
]


def b(x):
    return "true" if x else "false"


def patch(text, old, new, name):
    if text.count(old) != 1:
        raise SystemExit(f"{name}: expected exactly one match for {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def make_tree(dst, nc, ca):
    src = Path(json.loads((LAB / "control" / "CURRENT.json").read_text())["dir"])
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    n, c = {**BASE, **nc}, {**BASE_C, **ca}
    p = dst / "tile_size.h"
    p.write_text(patch(
        p.read_text(), "return {128, use_blockN_128 ? 128 : 176, true, true};",
        f"return is_causal ? std::tuple<int, int, bool, bool>{{{c['M']}, {c['N']}, {b(c['RS'])}, {b(c['OVL'])}}} "
        f": std::tuple<int, int, bool, bool>{{{n['M']}, {n['N']}, {b(n['RS'])}, {b(n['OVL'])}}};", "tile_size.h"))
    p = dst / "flash_fwd_launch_template.h"
    t = patch(p.read_text(), "static constexpr int kStages = Arch >= 90 ? 2 : std::get<3>(kBlockMN_kNWarps_Stages_RS);",
              f"static constexpr int kStages = Arch >= 90 ? (Is_causal ? {c['S']} : {n['S']}) : "
              f"std::get<3>(kBlockMN_kNWarps_Stages_RS);", "launch template stages")
    if not n["cluster"]:
        t = patch(t, "static constexpr bool Enable_cluster = Arch == 90 &&",
                  "static constexpr bool Enable_cluster = false && Arch == 90 &&", "launch template cluster")
    p.write_text(t)
    (dst / "KNOBS.json").write_text(json.dumps(dict(noncausal=n, causal=c)))
    return n, c


def label(d, base):
    ch = {k: v for k, v in d.items() if base.get(k) != v}
    return ", ".join(f"{k}={v}" for k, v in ch.items()) or "FA3's own"


def configs():
    k = max(len(NC), len(CA))
    return [(f"k{i:02d}", NC[i % len(NC)], CA[i % len(CA)]) for i in range(k)]


def cmd_make():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, nc, ca in configs():
        n, c = make_tree(OUT / name, nc, ca)
        print(name, "| non-causal:", label(n, BASE), "| causal:", label(c, BASE_C))


def run_one(name):
    d = OUT / name
    kn = json.loads((d / "KNOBS.json").read_text())
    note = f"knob sweep: non-causal [{label(kn['noncausal'], BASE)}], causal [{label(kn['causal'], BASE_C)}]"
    r = subprocess.run([sys.executable, str(LAB / "lab.py"), "eval", str(d), "--agent", "KNOB", "--note", note],
                       capture_output=True, text=True)
    (d / "eval.out").write_text(r.stdout + "\n" + r.stderr)
    print(f"=== {name} rc={r.returncode}  {note}\n{r.stdout[-1800:]}", flush=True)
    return name, r.returncode


def cmd_run(par, only):
    names = [n for n, _, _ in configs() if (not only or n in only) and (OUT / n).exists()]
    with ThreadPoolExecutor(max_workers=par) as ex:
        list(ex.map(run_one, names))


def cmd_table():
    rows = [json.loads(ln) for ln in (LAB / "ledger" / "evals.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["agent"] == "KNOB" and r["kind"] == "eval"]
    for r in rows:
        cells = "  ".join(f"{k}:{v:.3f}" for k, v in r.get("cells", {}).items())
        st = f"x{r['score']:.4f}" if r.get("score") else ("build-fail" if not r["built"] else "INVALID")
        print(f"{r['key']} {st:11s} {r['note'][12:]}\n      {cells}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["make"]:
        cmd_make()
    elif a[:1] == ["run"]:
        par = int(a[a.index("--par") + 1]) if "--par" in a else 3
        only = a[a.index("--only") + 1].split(",") if "--only" in a else None
        cmd_run(par, only)
    elif a[:1] == ["table"]:
        cmd_table()
    else:
        print(__doc__)
