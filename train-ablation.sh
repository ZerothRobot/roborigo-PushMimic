#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：按配对种子训练消融组并独立评估。
# 用法：bash train-ablation.sh runs/ablation
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
root=${1:?Missing experiment directory}
mkdir -p "$root"
initial=runs/mocap0/mixed/latest.pt
for seed in 0 1 2; do
    for group in dual-on dual-off fast-on fast-off slow-on slow-off; do
        dir="$root/$group/$seed"
        if [[ -f "$dir/metrics.csv" ]]; then continue; fi
        mkdir -p "$dir"
        guide=$initial
        weight=40
        if [[ $group == *-off ]]; then weight=0; fi
        args=(--anchor "$guide" --anchor-weight "$weight" --history "${group%-*}")
        if [[ ! -e "$dir/train" ]]; then
            git rev-parse HEAD >"$dir/commit"
            sha256sum "$initial" "$guide" >"$dir/sources.sha256"
            python -u -m pushmimic.g1.train runs/accepted "$dir/train" --mode distill --dynamic --initial "$initial" \
                "${args[@]}" --device cuda:0 --seed "$seed" --nominal-reset 0.5 --iterations 2400 --worlds 4096 --horizon 24 >"$dir/train.log" 2>&1
        fi
        test -f "$dir/train/policy_2400.pt"
        python -u -m pushmimic.g1.ablation "$root" --job "$group/$seed" >"$dir/evaluate.log" 2>&1
    done
done
