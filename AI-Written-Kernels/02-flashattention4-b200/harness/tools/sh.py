#!/usr/bin/env python3
"""One shell command in the deployed fa4-rsi image (CPU container, /vol mounted), logged to ledger/spend.tsv.
    python3 tools/sh.py [--note "spend note"] '<command>'
The judge app is not changed; this only calls the already-deployed `sh` function (coordinator's shell)."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lab import fn, spend  # noqa: E402

args = sys.argv[1:]
note = "outer sh"
if args and args[0] == "--note":
    note = args[1]
    args = args[2:]
if len(args) != 1:
    sys.exit(__doc__)
t0 = time.time()
r = fn("sh").remote(args[0])
secs = time.time() - t0
spend("sh", secs, note)
print(f"rc={r['rc']}  ({secs:.1f}s laptop wall)")
print(r["out"])
if r.get("err"):
    sys.stderr.write("STDERR: " + r["err"][-3000:] + "\n")
sys.exit(0 if r["rc"] == 0 else 1)
