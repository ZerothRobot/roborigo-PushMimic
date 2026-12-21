#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：按种子执行统一训练预算、独立评估和结果核验。
# 用法：bash train-ablation.sh runs/ablation4800
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
root=${1:?Missing experiment directory}
mkdir -p "$root"
exec 9>"$root/queue.lock"
flock -n 9
exec python -u -m pushmimic.g1.study "$root"
