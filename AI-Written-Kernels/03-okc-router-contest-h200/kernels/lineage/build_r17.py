"""Build kernels/r17_round3.py: r16's sections (tile tl_r3, router router_r5, gemm gm_r6, compress c_r3c) plus skinny's
sk_r3d, the last round-3 section.

    python3 kernels/build_r17.py && python3 kernels/fold.py r17_round3      # -> r17_round3.py, r17f_round3.py

Same rules as kernels/build_r15.py. The folded r17f is the file for the judge.
"""

import os

import build_r15 as b
import build_r16 as b16

SECTIONS = b16.SECTIONS + [("skinny", os.path.join(b.HERE, "lab", "skinny", "sk_r3d.py"))]

DOC = b16.DOC.replace('"""r16 (round 3 merged):', '"""r17 (round 3 merged):')
DOC = DOC.replace("  verified bit for bit in prepare(), falling back to the 12-bit path per layer.\n", (
    "  verified bit for bit in prepare(), falling back to the 12-bit path per layer.\n"
    "- qkv_gate and pooler at 17-32 tokens (skinny, lab/notebook/skinny.md, sk_r3d): qkv_gate on 12-bit weights with x\n"
    "  kept on chip in one kernel (cuBLAS and a split-k reduce before); pooler on r14's 12-bit pair kernel with the\n"
    "  escape gathers issued after each warp's stream.\n"))
DOC = DOC.replace("Built by kernels/build_r16.py", "Built by kernels/build_r17.py")
assert "r17 (round 3 merged)" in DOC and "sk_r3d" in DOC and "build_r17.py" in DOC


def main():
    b.build(SECTIONS, os.path.join(b.HERE, "r17_round3.py"), DOC)


if __name__ == "__main__":
    main()
