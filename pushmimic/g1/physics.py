# Copyright (c) 2026-2027 zh
"""内容：按 G1 控制周期批量积分并汇总接触。"""

import mujoco as mj
import numpy as np
from mujoco.rollout import Rollout

from .model import SUB


class Physics:
    def __init__(self, model, threads=4):
        self.pool = Rollout(nthread=threads)
        self.data = [mj.MjData(model) for _ in range(threads)]

    def run(self, models, state, targets):
        # 状态顺序为时间、广义位置、广义速度。传感器记录积分前的接触。
        control = np.repeat(targets, SUB, axis=1)
        states, sensors = self.pool.rollout(models, self.data, state, control)
        out = sensors[:, SUB - 1 :: SUB].copy()
        out[..., 16:] = sensors[..., 16:].reshape(*targets.shape[:2], SUB, -1).max(2)
        return states[:, SUB - 1 :: SUB], out
