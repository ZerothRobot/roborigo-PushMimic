#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：从随机初始化训练模拟动捕策略，分阶段评估统一起姿的固定与切换工况。
# 用法：bash train-mocap.sh cuda:0 0 runs/mocap0
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
device=${1:-cuda:0}
seed=${2:-0}
root=${3:-runs/mocap$seed}
mkdir -p "$root"
git rev-parse HEAD > "$root/commit.txt"
for phase in distill mixed; do
    out="$root/$phase"
    options=(--iterations 10000)
    if [[ $phase == mixed ]]; then
        options=(--iterations 2400 --initial "$root/distill/latest.pt" --nominal-reset 0.5)
    fi
    python -u -m pushmimic.g1.train runs/accepted "$out" --mode distill --worlds 4096 --horizon 24 \
        --profile mild --device "$device" --seed "$seed" "${options[@]}" > "$root/$phase.log" 2>&1
    for profile in mild strong; do
        python -m pushmimic.g1.evaluate runs/accepted "$out/latest.pt" --profile "$profile" \
            --save-states --output "$out/$profile-grid.csv"
        python -m pushmimic.g1.evaluate runs/accepted "$out/latest.pt" --profile "$profile" \
            --switches --save-states --output "$out/$profile-switch.csv"
    done
done
