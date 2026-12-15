"""Build kernels/r16_round3.py: r15's sections (tile tl_r3, router router_r5) plus gemm's gm_r6 and compress's c_r3c.

    python3 kernels/build_r16.py && python3 kernels/fold.py r16_round3      # -> r16_round3.py, r16f_round3.py

Same rules as kernels/build_r15.py (each section exactly as in its owner's entry, stacked on r14_round2 in this order;
gemm's after tile's, so its routing wins on pooler at 65-128 tokens). The folded r16f is the file for the judge.
"""

import os
import sys

import build_r15 as b

SECTIONS = b.SECTIONS + [
    ("gemm", os.path.join(b.HERE, "lab", "gemm", "gm_r6.py")),
    ("compress", os.path.join(b.HERE, "lab", "compress", "c_r3c.py")),
]

DOC = b.DOC.replace('"""r15 (round 3 merged): r14_round2, plus the round-3 sections',
                    '"""r16 (round 3 merged): r14_round2, plus the round-3 sections')
DOC = DOC.replace("GEMM_LINE\n", (
    "- pooler at 65-128 tokens (gemm, lab/notebook/gemm.md, gm_r6): r14's round-1 wgmma mainloop with a rebuilt k-split\n"
    "  epilogue: partial sums pushed through DSMEM into a receive buffer outside the stage ring, one mbarrier per token\n"
    "  group, each group summed and stored as its sums land (one kernel; no cluster barrier after the mainloop).\n"
    "- pooler at 1-8 tokens (compress, lab/notebook/compress.md, c_r3c): lossless 11-bit weights (~11.33 bits a weight\n"
    "  with every overhead: an 8-exponent window per block, escapes as 16-bit patches or a per-block FP32 table),\n"
    "  verified bit for bit in prepare(), falling back to the 12-bit path per layer.\n"))
DOC = DOC.replace("Built by kernels/build_r15.py:", "Built by kernels/build_r16.py (kernels/build_r15.py's rules):")
assert "r16 (round 3 merged)" in DOC and "gm_r6" in DOC and "build_r16.py" in DOC


def main():
    b.build(SECTIONS, os.path.join(b.HERE, "r16_round3.py"), DOC)


if __name__ == "__main__":
    main()
