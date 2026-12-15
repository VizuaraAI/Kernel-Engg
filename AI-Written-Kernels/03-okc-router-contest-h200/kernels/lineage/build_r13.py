"""Build kernels/r13_round2.py: r12_round1 plus the round-2 sections of compress, tile and router, stacked.

    python3 kernels/build_r13.py

Each researcher built their entry as r12_round1 verbatim followed by a section that wraps r12's prepare(), run()
and default() and extends CONFIG. Their shapes do not overlap (compress: the BF16 layers at 1-8 tokens on 12-bit
weights; tile: qkv_gate m128, pooler m65-256 via quack; router: the router at 33-256 tokens on wgmma), so the
sections stack in any order. Two of them saved r12's functions under the same globals (`_r12_prepare`, `_r12_run`,
`_r12_default`, `R12_CONFIG`); stacked as they are, a later section would rebind those names and an earlier
section's run() would call itself. So each section's saved names are renamed to its own prefix; nothing else in
any section changes (asserted), and every load_inline module keeps its name and source.
"""

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
R12 = os.path.join(HERE, "r12_round1.py")
OUT = os.path.join(HERE, "r13_round2.py")
SECTIONS = [   # (owner, entry file whose part after r12 is the section, prefix for its saved names)
    ("compress", os.path.join(HERE, "lab", "compress", "c_r2.py"), "_cmp_prev"),
    ("tile", os.path.join(HERE, "lab", "tile", "tl_r2.py"), "_tq_prev"),
    ("router", os.path.join(HERE, "lab", "router", "router_r4.py"), "_rt4_prev"),
]
SAVED = ["_r12_prepare", "_r12_run", "_r12_default", "R12_CONFIG"]

DOC = '''# okc: problem=muse_bf16_proj
"""r13 (round 2 merged): r12_round1, plus the round-2 kernels of compress, tile and router, each on the shapes
where its claim run (each file listed twice, against r12 in one container) beat r12:

- BF16 layers at 1-8 tokens (compress, lab/notebook/compress.md): lossless 12-bit weights. prepare() stores qkv_gate,
  o, pooler and the unpooler's first 1,024 rows as the BF16 low byte plus a nibble of sign and exponent index in a
  16-exponent window per 16-row block, with an exact escape table per block, verifies every layer bit for bit and
  keeps any layer that does not compress on r12's path. The kernel is r12's proj_cta reading 25% fewer bytes of W
  and decoding them in registers. (unpooler at 1 token stays on skinny's gemv1.)
- qkv_gate at 128 tokens, pooler at 65-256 tokens (tile, lab/notebook/tile.md): quack's CuTe-DSL SM90 GEMM (in the
  judge's image, JIT-compiled in prepare()), W rows as wgmma's M side, split-k with tile's own reduce kernel.
- the router at 33-256 tokens (router, lab/notebook/router.md): wgmma from swizzled shared memory, k split over 128
  co-resident CTAs in clusters of 2, half of each pair's partial swapped through DSMEM, the rest summed through an
  L2 workspace with a per-tile counter.
Every other shape runs r12_round1's code and CONFIG. Built by kernels/build_r13.py: r12_round1 verbatim, then each
section exactly as in its owner's entry, with only the globals that save the previous functions renamed.
"""
'''


def after_doc(src):
    """Everything after the file's first docstring, without the blank lines that follow it."""
    p = src.index('"""')
    return src[src.index('"""', p + 3) + 3:].lstrip("\n")


def main():
    r12 = after_doc(open(R12).read()).rstrip("\n")
    out = DOC + "\n" + r12 + "\n"
    for owner, path, prefix in SECTIONS:
        body = after_doc(open(path).read())
        assert body.startswith(r12), f"{owner}: its entry does not start with r12_round1 verbatim"
        sec = body[len(r12):]
        renamed = sec
        for name in SAVED:
            new = prefix + name[len("_r12"):] if name.startswith("_r12") else prefix.lstrip("_").upper() + "_CONFIG"
            renamed = re.sub(r"\b" + re.escape(name) + r"\b", new, renamed)
        for name in SAVED:                       # nothing of r12's saved names may survive in a stacked section
            assert not re.search(r"\b" + re.escape(name) + r"\b", renamed), (owner, name)
        assert renamed.count("\n") == sec.count("\n"), owner
        out += f"\n\n# ==== {owner}'s round-2 section (from {os.path.relpath(path, HERE)}) " + "=" * 40 + "\n" + renamed.lstrip("\n")
    compile(out, OUT, "exec")
    open(OUT, "w").write(out)
    print("wrote", OUT, len(out.splitlines()), "lines")


if __name__ == "__main__":
    main()
