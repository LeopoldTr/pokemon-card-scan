#!/bin/sh
# Recipe of the shipped student (ft-n640-640): synthetic warm-up, then distillation fine-tune; plus the 416 / ablation points. Run from anywhere.
# WORK_DIR holds data/ (build_dataset.py, synth.py), runs/, models/distill/, results/. One run at a time (MPS).
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=${WORK_DIR:-work}
mkdir -p "$WORK/logs" && cd "$WORK" || exit 1
T="python $HERE/train.py"
D=data/distill
$T data/v1/data.yaml synth-n 10 yolo11n-pose.pt 640 > logs/synth-n.log 2>&1
S=runs/synth-n/weights/last.pt
$T $D/full.yaml ft-n640 25 $S 640 > logs/ft-n640.log 2>&1
$T $D/full.yaml ft-n416 20 $S 416 > logs/ft-n416.log 2>&1
$T $D/no_pseudo.yaml abl416-nopseudo 20 $S 416 > logs/abl416-nopseudo.log 2>&1
$T $D/no_hard.yaml abl416-nohard 20 $S 416 > logs/abl416-nohard.log 2>&1
$T $D/no_synth_mix.yaml abl416-nosynth 20 yolo11n-pose.pt 416 > logs/abl416-nosynth.log 2>&1
