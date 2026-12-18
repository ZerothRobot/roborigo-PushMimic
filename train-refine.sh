#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：启动动捕精度微调并执行独立回放。
# 用法：bash train-refine.sh runs/dynamic/seed1/latest.pt runs/mocap0/mixed/latest.pt runs/refine/full
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
initial=${1:?Missing initial policy}
guide=${2:?Missing guide policy}
root=${3:?Missing output folder}
mkdir "$root"
git rev-parse HEAD >"$root/commit"
sha256sum "$initial" "$guide" >"$root/sources.sha256"
python -u -m pushmimic.g1.train runs/accepted "$root/train" --mode distill --dynamic --initial "$initial" \
    --anchor "$guide" --device cuda:0 --seed 0 --nominal-reset 0.5 --iterations 2400 --worlds 4096 --horizon 24 >"$root/train.log" 2>&1
for kind in switches friction grid ramp; do
    flag="--$kind"
    if [[ $kind == grid ]]; then flag=""; fi
    python -m pushmimic.g1.evaluate runs/accepted "$root/train/latest.pt" $flag --save-states \
        --output "$root/$kind.csv" >>"$root/evaluate.log" 2>&1
done
