#!/bin/bash
# Suite A: our own megakernel against the same jobs launched one by one. Writes $OUT/tiny.jsonl
set -e
cd /lab && nvcc -O3 -arch=sm_90 -o /tmp/tinymega tinymega.cu
: > $OUT/tiny.jsonl
echo "== width sweep, L=200 (1,000 launches) =="
for d in 128 256 512 1024 2048 4096 8192; do /tmp/tinymega $d 200 132 100 | tee -a $OUT/tiny.jsonl; done
echo "== depth sweep, d=1024 =="
for L in 1 2 5 10 20 50 100 500 1000; do /tmp/tinymega 1024 $L 132 100 | tee -a $OUT/tiny.jsonl; done
echo "== repeat of the headline point, three times =="
for i in 1 2 3; do /tmp/tinymega 1024 200 132 200 | tee -a $OUT/tiny.jsonl; done
