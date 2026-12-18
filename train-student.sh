#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：在学生访问状态上蒸馏动捕策略，独立验证固定及切换工况。
# 用法：bash train-student.sh runs/teacher.pt runs/vision-b0 cuda:1
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
teacher=${1:?Missing teacher checkpoint}
root=${2:-runs/vision-b0}
device=${3:-cuda:1}
test -f "$teacher"
mkdir "$root"
git rev-parse HEAD >"$root/commit"
sha256sum "$teacher" >"$root/teacher.sha256"
job="$root/student"
python -u -m pushmimic.g1.train runs/accepted "$job" --mode distill --seed 0 --device "$device" \
    --worlds 4096 --iterations 2400 --horizon 24 --teacher "$teacher" --nominal-reset 0.5 >"$root/train.log" 2>&1
python -m pushmimic.g1.evaluate runs/accepted "$job/latest.pt" --switches --save-states >"$job/evaluate.log" 2>&1
python -m pushmimic.g1.evaluate runs/accepted "$job/latest.pt" --save-states >>"$job/evaluate.log" 2>&1
python -m pushmimic.g1.metrics runs/accepted "$job/grid.csv" >"$job/metrics.json"
