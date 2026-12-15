"""Build kernels/r14_round2.py: r13_round2's stack (r12 + compress + tile + router) plus skinny's round-2 section.

    python3 kernels/build_r14.py

Same rules as kernels/build_r13.py (each section exactly as in its owner's entry, only the globals that save r12's
functions renamed). skinny's section (lab/skinny/sk_r2.py) saves its predecessors under its own `_s12_*` names and
repeats compress's format helpers (ccompress, cverify, CCAP, ...) byte for byte; the builder asserts they are
identical, so redefining them changes nothing for compress's section.
"""

import ast
import os

import build_r13 as b

OUT = os.path.join(b.HERE, "r14_round2.py")
SKINNY = ("skinny", os.path.join(b.HERE, "lab", "skinny", "sk_r2.py"), "_s12")

DOC = b.DOC.replace('"""r13 (round 2 merged): r12_round1, plus the round-2 kernels of compress, tile and router,',
                    '"""r14 (round 2 merged): r12_round1, plus the round-2 kernels of compress, tile, router and skinny,')
DOC = DOC.replace("Every other shape runs r12_round1's code and CONFIG. Built by kernels/build_r13.py:",
                  "- pooler and unpooler at 9-16 tokens, unpooler at 17-32 tokens (skinny, lab/notebook/skinny.md): the same\n"
                  "  lossless 12-bit weights in skinny's layout, x read once per 32 rows (in registers at 16 tokens, halves\n"
                  "  swapped between two warps at 32).\n"
                  "Every other shape runs r12_round1's code and CONFIG. Built by kernels/build_r14.py (kernels/build_r13.py's rules):")
assert "r14 (round 2 merged)" in DOC and "build_r14.py" in DOC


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


def main():
    b.SECTIONS.append(SKINNY)
    b.OUT, b.DOC = OUT, DOC
    b.main()
    # a name defined by two sections must be the same code, or the later one would change the earlier one's behaviour
    r12 = b.after_doc(open(b.R12).read()).rstrip("\n")
    secs = {o: top_level(b.after_doc(open(p).read())[len(r12):]) for o, p, _ in b.SECTIONS}
    wrappers = {"prepare", "run", "default", "kernel_fn", "configs_for", "CONFIG"} | set(b.SAVED)
    owners = list(secs)
    for i, o1 in enumerate(owners):
        for o2 in owners[i + 1:]:
            for n in (set(secs[o1]) & set(secs[o2])) - wrappers:
                assert secs[o1][n] == secs[o2][n], f"{n} differs between {o1} and {o2}"
    print("shared names across sections are identical")


if __name__ == "__main__":
    main()
