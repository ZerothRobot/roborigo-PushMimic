#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：依次训练视觉蒸馏策略和混合重置策略，并评估固定与切换工况。
# 用法：bash train-vision.sh runs/accepted runs/vision0 cuda:1
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
data=${1:-runs/accepted}
root=${2:-runs/vision0}
device=${3:-cuda:1}
mkdir -p "$(dirname "$root")"
mkdir "$root"
git rev-parse HEAD >"$root/commit"
for mode in distill mixed; do
    job="$root/$mode"
    options=(--iterations 10000)
    if [[ $mode == mixed ]]; then
        options=(--iterations 2400 --initial "$root/distill/latest.pt" --nominal-reset 0.5)
    fi
    python -u -m pushmimic.g1.train "$data" "$job" --mode distill --seed 0 --device "$device" \
        --worlds 4096 --horizon 24 "${options[@]}" >"$job.log" 2>&1
    python -m pushmimic.g1.evaluate "$data" "$job/latest.pt" --switches --save-states >"$job/evaluate.log" 2>&1
    python -m pushmimic.g1.evaluate "$data" "$job/latest.pt" --save-states >>"$job/evaluate.log" 2>&1
    python -m pushmimic.g1.metrics "$data" "$job/grid.csv" >"$job/metrics.json"
done
