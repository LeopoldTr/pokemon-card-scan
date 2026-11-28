#!/bin/sh
# eval_run.sh <run> <size>...: ONNX fp32 and static INT8 of runs/<run>/weights/best.pt at each size, scored by score.py.
HERE=$(cd "$(dirname "$0")" && pwd)
cd "${WORK_DIR:-work}" || exit 1
P=python
run=$1; shift
for s in "$@"; do
  m=models/distill/$run-$s.onnx
  [ -f $m ] || $P $HERE/export.py runs/$run/weights/best.pt $s $m > /dev/null 2>&1
  $P $HERE/score.py $run-$s $m 2>&1 | tail -1
  q=models/distill/$run-$s-int8.onnx
  [ -f $q ] || $P $HERE/quantize.py $m $q 200 1 > /dev/null 2>&1
  $P $HERE/score.py $run-$s-int8 $q 2>&1 | tail -1
done
