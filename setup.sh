#!/usr/bin/env bash
# Copyright (c) 2026-2027 zh
# 内容：安装锁定环境、校验 G1 模型并验证视觉观测。
# 用法：bash setup.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --locked --inexact
source ./env.sh
python -m pushmimic.g1.assets
python -m unittest discover -s tests -v
