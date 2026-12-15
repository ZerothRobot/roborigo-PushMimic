# Copyright (c) 2026-2027 zh
# 内容：设置本地仿真解释器与机器人描述搜索路径。
# 用法：source env.sh
export ROBORIGO_DESCRIPTION="${ROBORIGO_DESCRIPTION:-/home/zero/Zeroth-roborigo/roborigo-description}"
export PYTHONPATH="$ROBORIGO_DESCRIPTION/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${PUSHMIMIC_VENV:-/home/zero/Zeroth-roborigo/roborigo-rl-mjlab/.venv}/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
