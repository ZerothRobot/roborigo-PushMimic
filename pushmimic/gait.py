# Copyright (c) 2026-2027 zh
"""内容：按交替支撑时序求解腿部逆运动学并构造基础推箱参考。"""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .motion import Motion, contact_fixture
from .scene import DT, SIDES, scene


def nominal_motion(steps=6, frames=16, speed=0.16):
    model = scene()
    data = mj.MjData(model)
    q = contact_fixture(model).state[0, 1:36].copy()
    q[2] -= 0.008
    q[[20, 23, 24, 27]] = [-0.85, 0.8, 0.85, -0.8]
    data.qpos[:] = q
    angles = np.array([-0.24, 0.0, 0.0, 0.44, -0.20, 0.0, 0.24, 0.0, 0.0, -0.44, 0.20, 0.0])
    ankles = [model.body(side + "_ankle_roll_link").id for side in SIDES]
    limits = model.jnt_range[1:13]
    length = speed * DT * frames
    foot = np.zeros((2, 3))

    def error(legs):
        data.qpos[7:19] = legs
        mj.mj_kinematics(model, data)
        rot = Rotation.from_quat(data.xquat[ankles], scalar_first=True)
        return np.r_[(data.xpos[ankles] - foot).ravel(), 0.16 * rot.as_rotvec().ravel()]

    path = []
    for k in range(steps * frames + 1):
        phase = k / frames
        data.qpos[0] = phase * length
        data.qpos[1] = -0.021 * np.sin(np.pi * phase)
        for i, sign in enumerate((1, -1)):
            u = (phase - i) % 2
            swing = np.clip((u - 0.12) / 0.76, 0, 1)
            stride = 2 * (3 * swing**2 - 2 * swing**3) - 0.5
            foot[i] = [
                length * (phase - u + stride) + 0.009,
                sign * 0.095,
                0.04287 + 0.013 * np.sin(np.pi * swing) ** 2,
            ]
        sol = least_squares(error, angles, bounds=limits.T, max_nfev=20)
        angles = sol.x
        data.qpos[7:19] = angles
        mj.mj_forward(model, data)
        data.qpos[28] = max(data.sensordata[0], data.sensordata[3]) + 0.25
        path.append(data.qpos.copy())
    path = np.stack(path)
    path[:, 28] = np.maximum.accumulate(path[:, 28])
    velocity = np.zeros((len(path), model.nv))
    for i in range(1, len(path)):
        mj.mj_differentiatePos(model, velocity[i], DT, path[i - 1], path[i])
    velocity[0] = velocity[1]
    return Motion(np.c_[np.arange(len(path)) * DT, path, velocity], 1.0, 0.0)
