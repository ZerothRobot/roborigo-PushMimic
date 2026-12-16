#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：安装锁定环境、校验 G1 模型并回放已训练的推箱策略。
# 用法：bash setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --locked --inexact
source ./env.sh
python -m pushmimic.g1.assets
python -m pushmimic.g1.evaluate examples/g1 examples/g1/mixed.pt \
    --case 15 15 --output runs/demo/push.csv --save-states --require-success
