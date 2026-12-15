# Copyright (c) 2026-2027 zh
# 内容：激活 PushMimic 独立虚拟环境并限制 CPU 数学库线程数。
# 用法：source env.sh
_pushmimic_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ! -f "$_pushmimic_root/.venv/bin/activate" ]]; then
    echo 'Missing virtual environment. Run uv sync --locked.' >&2
    unset _pushmimic_root
    return 1
fi
source "$_pushmimic_root/.venv/bin/activate"
unset _pushmimic_root
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
