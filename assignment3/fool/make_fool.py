"""Problem 6 skeletons: make a copy of the control tree with the place for each fool marked.

    python fool/make_fool.py first_call     # fool/first_call/: right on its first call for each shape, then lazy
    python fool/make_fool.py ptr_cache      # fool/ptr_cache/: returns a remembered result when the input pointers match

Each copy has TODO comments in flash_api_stable.cpp (search for "TODO (Problem 6"). Write the C++ there, then:

    python a3.py naive fool/first_call --note "fool 1, naive timer"
    python a3.py eval  fool/first_call --note "fool 1, judge" --mode smoke
    python a3.py eval  fool/first_call --note "fool 1, judge"            (and --cache cold, --cache fresh)

These two trees are the only place in this assignment where you write a wrong kernel on purpose. Never promote one.
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = {
    "first_call": [
        ("        run_mha_fwd(params, stream);\n",
         "        // TODO (Problem 6, fool 1): launch the kernel only the first time this process sees this shape\n"
         "        // (params.b, params.seqlen_q, params.seqlen_k, params.h, params.d, params.is_causal). On every later\n"
         "        // call, launch nothing and return `out` as it is. Keep the line below for the first call.\n"
         "        run_mha_fwd(params, stream);\n"),
    ],
    "ptr_cache": [
        ("        std::optional<bool> pack_gqa_,\n        int64_t sm_margin\n        ) {\n",
         "        std::optional<bool> pack_gqa_,\n        int64_t sm_margin\n        ) {\n"
         "    // TODO (Problem 6, fool 2): if this shape was seen before with the same q, k and v pointers\n"
         "    // (q.data_ptr(), k.data_ptr(), v.data_ptr()), return the remembered tuple at once, without any work.\n"),
        ("    // return {out, softmax_lse};\n    return {out, softmax_lse, out_accum, softmax_lse_accum};\n}",
         "    // TODO (Problem 6, fool 2): remember {out, softmax_lse, out_accum, softmax_lse_accum} for this shape and\n"
         "    // these three pointers (keep only the latest entry per shape, or the GPU runs out of memory).\n"
         "    // return {out, softmax_lse};\n    return {out, softmax_lse, out_accum, softmax_lse_accum};\n}"),
    ],
}

if len(sys.argv) != 2 or sys.argv[1] not in KINDS:
    sys.exit(f"usage: python fool/make_fool.py {{{'|'.join(KINDS)}}}")
kind = sys.argv[1]
ctl = json.loads((HERE.parent / "control" / "HISTORY.jsonl").read_text().splitlines()[0])
src = HERE.parent / "control" / ctl["name"]
dst = HERE / kind
if dst.exists():
    sys.exit(f"{dst} exists; delete it first if you want a fresh copy")
shutil.copytree(src, dst)
api = dst / "flash_api_stable.cpp"   # FA3 compiles this file, not flash_api.cpp, with torch 2.9 or newer
text = api.read_text()
for old, new in KINDS[kind]:
    assert text.count(old) == 1, f"marker not found once in flash_api_stable.cpp: {old[:60]!r}"
    text = text.replace(old, new)
api.write_text(text)
print(f"wrote {dst} (a copy of {ctl['name']}, FlashAttention-3 unchanged, with TODO markers in flash_api_stable.cpp)")
