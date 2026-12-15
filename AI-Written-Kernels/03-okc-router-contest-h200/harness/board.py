"""Where a speedup would place on the public muse_bf16_proj board.

    python3 harness/board.py fetch          # save problem/board_<stamp>.json from the public API (no token needed)
    python3 harness/board.py rank 1.42      # place 1.42x on the newest saved board

The board ranks by speedup over SGLang. Our place is 1 + the number of entries strictly faster.
The `sglang` row is the reference, not an entry, so it is left out of the count.
"""

import glob
import json
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://openkernelchallenge.dev/api/v1/leaderboard/muse_bf16_proj"


def fetch():
    req = urllib.request.Request(API, headers={"User-Agent": "Mozilla/5.0"})
    data = json.load(urllib.request.urlopen(req, timeout=30))
    data["fetched_at"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    path = os.path.join(ROOT, "problem", f"board_{time.strftime('%Y%m%d_%H%M%S')}.json")
    json.dump(data, open(path, "w"), indent=1)
    rows = [r for r in data["rows"] if r.get("team") != "sglang"]
    print(f"saved {path}: {len(rows)} entries, best {rows[0]['team']} x{rows[0]['speedup']:.3f}")
    return path


def latest():
    paths = sorted(glob.glob(os.path.join(ROOT, "problem", "board_*.json")))
    return json.load(open(paths[-1])) if paths else json.load(open(fetch()))


def entries(board=None):
    board = board or latest()
    return sorted((r for r in board["rows"] if r.get("team") != "sglang"), key=lambda r: -r["speedup"])


def place(speedup, board=None):
    rows = entries(board)
    return 1 + sum(1 for r in rows if r["speedup"] > speedup), len(rows)


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch()
    elif sys.argv[1] == "rank":
        p, n = place(float(sys.argv[2]))
        print(f"x{float(sys.argv[2]):.3f} would place #{p} of {n} entries")
