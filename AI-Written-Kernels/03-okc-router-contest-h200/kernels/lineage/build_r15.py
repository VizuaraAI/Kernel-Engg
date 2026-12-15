"""Build kernels/r15_round3.py: r14_round2 plus the verified round-3 sections, stacked.

    python3 kernels/build_r15.py          # r14 + tile's tl_r3 + router's router_r5
    python3 kernels/build_r15.py --wg     # the same plus gemm's gm_r4wg routing (pooler 65-128 tokens on r14's wg),
                                          # written to kernels/r15wg_round3.py for the one-run comparison

Round-3 entries are r14_round2 verbatim followed by a section that saves r14's prepare/run/default/CONFIG under its
owner's own prefix (`_tile3_prev_*`, `_router3_prev_*`, `_gemm3_prev_*`), so unlike build_r13.py nothing needs renaming:
the builder only asserts that each entry starts with r14 verbatim, that no section rebinds a generic saved name or
another section's, and that a name two sections both define is the same code. Sections go in the order listed, so a
later section's routing wins on a shape both route (gemm's pooler m128 after tile's).
"""

import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R14 = os.path.join(HERE, "r14_round2.py")
SECTIONS = [   # (owner, entry file whose part after r14 is the section)
    ("tile", os.path.join(HERE, "lab", "tile", "tl_r3.py")),
    ("router", os.path.join(HERE, "lab", "router", "router_r5.py")),
]
GEMM_WG = ("gemm", os.path.join(HERE, "lab", "gemm", "gm_r4wg.py"))
WRAPPERS = {"prepare", "run", "default", "kernel_fn", "configs_for", "CONFIG"}

DOC = '''# okc: problem=muse_bf16_proj
"""r15 (round 3 merged): r14_round2, plus the round-3 sections whose claim runs (each file listed twice, against r14
in one container) beat r14:

- qkv_gate at 128 tokens, pooler at 128 and 256 tokens, o at 256 tokens (tile, lab/notebook/tile.md, tl_r3): quack's
  GEMM through a subclass that loads W evict-first and, on pooler, folds the split-k sum into the GEMM's own epilogue
  (one kernel, the k split skewed toward the finalizing split).
- the router at 33-256 tokens (router, lab/notebook/router.md, router_r5): rkq, 64 W rows x 128 or 256 tokens a CTA,
  the peer's half pushed through DSMEM while the CTA's own wgmmas run; a grid that cannot be co-resident runs r12's
  two-kernel rkw instead of failing.
GEMM_LINE
Every other shape runs r14_round2's code and CONFIG. Built by kernels/build_r15.py: r14_round2 verbatim, then each
section exactly as in its owner's entry.
"""
'''
GEMM_LINE = ("- pooler at 65-128 tokens (gemm, lab/notebook/gemm.md, gm_r4wg): back on r14's round-1 BF16 wgmma kernel "
             "(wg, split 3\n  over a cluster), one kernel that reads fewer bytes than quack at every level.")


def after_doc(src):
    """Everything after the file's first docstring, without the blank lines that follow it."""
    p = src.index('"""')
    return src[src.index('"""', p + 3) + 3:].lstrip("\n")


def top_level(src):
    """name -> source of each top-level def or assignment (last one wins)."""
    lines = src.split("\n")
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = "\n".join(lines[node.lineno - 1:node.end_lineno])
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = "\n".join(lines[node.lineno - 1:node.end_lineno])
    return out


def main(argv):
    sections = SECTIONS + ([GEMM_WG] if "--wg" in argv else [])
    out_path = os.path.join(HERE, "r15wg_round3.py" if "--wg" in argv else "r15_round3.py")
    doc = DOC.replace("GEMM_LINE\n", GEMM_LINE + "\n" if "--wg" in argv else "")
    build(sections, out_path, doc)


def build(sections, out_path, doc, base=R14, rnd="round-3"):
    """The base entry (r14_round2 unless given) verbatim, then each (owner, entry) section in order; asserts as in
    the module docstring. `rnd` names the round in each section's header line."""
    r14 = after_doc(open(base).read()).rstrip("\n")
    out = doc + "\n" + r14 + "\n"
    secs, saved_by = {}, {}
    for owner, path in sections:
        body = after_doc(open(path).read())
        assert body.startswith(r14), f"{owner}: its entry does not start with {os.path.basename(base)} verbatim"
        sec = body[len(r14):]
        names = top_level(sec)
        for n in names:            # the previous functions must be saved under this owner's prefix only
            if re.fullmatch(r"_[a-z0-9]+_prev_[a-z_]+|[A-Z0-9]+_PREV_CONFIG", n):
                assert n not in saved_by, f"{n} saved by both {saved_by[n]} and {owner}"
                assert not re.match(r"_r1[0-9]_|R1[0-9]_", n), f"{owner} uses a generic saved name {n}"
                saved_by[n] = owner
        secs[owner] = names
        out += f"\n\n# ==== {owner}'s {rnd} section (from {os.path.relpath(path, HERE)}) " + "=" * 40 + "\n" + sec.lstrip("\n")
    owners = list(secs)
    for i, o1 in enumerate(owners):  # a name two sections define must be the same code
        for o2 in owners[i + 1:]:
            for n in (set(secs[o1]) & set(secs[o2])) - WRAPPERS - set(saved_by):
                assert secs[o1][n] == secs[o2][n], f"{n} differs between {o1} and {o2}"
    compile(out, out_path, "exec")
    open(out_path, "w").write(out)
    print("wrote", out_path, len(out.splitlines()), "lines; sections:", ", ".join(owners))


if __name__ == "__main__":
    main(sys.argv[1:])
