#!/usr/bin/env python3
"""Make a candidate tree: a copy of the control (or --src) with exact string replacements.
    python3 tools/mk.py <dst> <file.py> <old> <new> [<file.py> <old> <new> ...] [--src dir]"""
import json, shutil, sys
from pathlib import Path
LAB = Path(__file__).resolve().parent.parent
args = sys.argv[1:]
src = None
if "--src" in args:
    i = args.index("--src"); src = Path(args[i + 1]).resolve(); del args[i:i + 2]
dst = Path(args[0]).resolve()
if src is None:
    src = Path(json.loads((LAB / "control" / "CURRENT.json").read_text())["dir"])
if dst.exists():
    sys.exit(f"{dst} exists")
shutil.copytree(src / "cute", dst / "cute", ignore=shutil.ignore_patterns("__pycache__"))
rest = args[1:]
for i in range(0, len(rest), 3):
    f, old, new = rest[i:i + 3]
    p = dst / "cute" / f
    s = p.read_text()
    n = s.count(old)
    if n != 1:
        shutil.rmtree(dst); sys.exit(f"{f}: pattern found {n} times: {old[:80]!r}")
    p.write_text(s.replace(old, new))
print(f"made {dst} from {src.name}")
