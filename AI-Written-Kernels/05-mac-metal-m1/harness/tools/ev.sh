#!/bin/bash
# tools/ev.sh CAND IDEA SOURCE LOOP SLUG : run the frozen judge, print a short summary
cd "$(dirname "$0")/.."
sysctl -n vm.swapusage
python3 judge/judge.py eval "$1" --idea "$2" --source "$3" --loop "$4" --slug "$5" > /private/tmp/claude-501/s/989012982157/scratchpad/ev.log 2>&1
python3 - <<'PY'
import json
s=open('/private/tmp/claude-501/s/989012982157/scratchpad/ev.log').read()
try:
    d=json.loads(s[s.index('{'):])
    print({k:d[k] for k in ['valid','kernel_err','geomean','sandwich_wins','kernel_us','matvec_us_per_token','control_matvec_us_per_token','tps','control_tps','e2e_no_drop','promoted','kept_as','seconds'] if k in d})
except Exception as e: print(s[-2000:])
PY
