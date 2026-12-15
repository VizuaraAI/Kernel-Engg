#!/bin/bash
# Tune, then race, one model on one GPU:  bash /lab/byo/final2.sh <hf model id>
# 1. try the 8 settings of three switches; each must pass the judge; keep the fastest
# 2. ours (before)  ->  MegaBake's own benchmark  ->  ours (after)
M=$1
B="python /lab/byo/byo.py --model $M"
F='^RUN|^PROFILE|^CONTEXTS|rror|failed|assert|fit per|Traceback'
cd /tmp
echo "== tune"
for O in 15 31; do for U in 1 2; do for D in 1 2; do
  $B --out $OUT/auto_${O}_${U}_${D}.json --define OPT=$O UNROLL=$U DOT=$D --repeats 2 2>&1 | grep -E "$F" | python /lab/byo/show.py
done; done; done
BEST=$(python /lab/byo/pick.py $OUT)
echo "== best: $BEST"
echo "$BEST" > $OUT/best.txt
echo "== ours, before"
$B --out $OUT/before.json --define $BEST --repeats 5 --cap 4400 --contexts 128 1024 4096 2>&1 | grep -E "$F" | python /lab/byo/show.py
echo "== megabake"
cd /opt/megabake && python benchmarks/full_model.py --model $M --modes decode --hf-attentions eager flex_attention --samples 100 --contexts 0 1024 4096 --out $OUT/megabake 2>&1 | grep -E "^decode_|^wrote|Error" | cut -c1-400
cd /tmp
echo "== ours, after"
$B --out $OUT/after.json --define $BEST --repeats 5 --cap 4400 --contexts 128 1024 4096 2>&1 | grep -E "$F" | python /lab/byo/show.py
echo "== profile"
$B --out $OUT/profile.json --define $BEST TIMER=1 2>&1 | grep -E "$F" | python /lab/byo/show.py
echo "== done"
