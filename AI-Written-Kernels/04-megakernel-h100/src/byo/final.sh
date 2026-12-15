#!/bin/bash
# Final measurements for one model, all on one GPU:  bash /lab/byo/final.sh <hf model id>
# ours (before)  ->  MegaBake's own benchmark  ->  ours (after), plus the climb and the ideas that were undone.
M=$1
B="python /lab/byo/byo.py --model $M"
F='^RUN|^PROFILE|^CONTEXTS|rror|failed|assert|fit per|Traceback'
cd /tmp
echo "== climb"
for O in 0 1 3 7 15 31; do $B --out $OUT/climb_$O.json --define OPT=$O --repeats 2 2>&1 | grep -E "$F" | python /lab/byo/show.py; done
echo "== ideas tried on top of the best"
$B --out $OUT/try_unroll2.json --define UNROLL=2 --repeats 2 2>&1 | grep -E "$F" | python /lab/byo/show.py
$B --out $OUT/try_dot2.json --define DOT=2 --repeats 2 2>&1 | grep -E "$F" | python /lab/byo/show.py
$B --out $OUT/try_t512.json --T 512 --repeats 2 2>&1 | grep -E "$F" | python /lab/byo/show.py
$B --out $OUT/try_g66.json --G 66 --repeats 2 2>&1 | grep -E "$F" | python /lab/byo/show.py
$B --out $OUT/try_g264.json --G 264 --per-sm 2 --repeats 2 2>&1 | grep -E "$F" | python /lab/byo/show.py
echo "== profile"
for O in 15 31; do $B --out $OUT/profile_$O.json --define OPT=$O TIMER=1 2>&1 | grep -E "$F" | python /lab/byo/show.py; done
echo "== ours, before"
for O in 15 31; do $B --out $OUT/before_$O.json --define OPT=$O --repeats 5 --cap 4400 --contexts 128 1024 4096 2>&1 | grep -E "$F" | python /lab/byo/show.py; done
echo "== megabake"
cd /opt/megabake && python benchmarks/full_model.py --model $M --modes decode --hf-attentions eager flex_attention --samples 100 --contexts 0 1024 4096 --out $OUT/megabake 2>&1 | grep -E "^decode_|^wrote|Error" | cut -c1-400
cd /tmp
echo "== ours, after"
for O in 15 31; do $B --out $OUT/after_$O.json --define OPT=$O --repeats 5 --cap 4400 --contexts 128 1024 4096 2>&1 | grep -E "$F" | python /lab/byo/show.py; done
echo "== done"
