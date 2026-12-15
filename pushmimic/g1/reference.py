# Copyright (c) 2026-2027 zh
"""内容：周期步态的双腿逆运动学、平板姿态和单调箱体参考。"""

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .model import DT, NQ, NV, SIDES, build


def nominal(steps=24, mass=10, slope=0, shift=0.0, lift=0.038):
    m = build()
    d = mj.MjData(m)
    feet = [m.body(s + "_ankle_roll_link").id for s in SIDES]
    target = np.zeros((2, 3))
    legs = np.tile([-0.65, 0, 0, 0.7, -0.3, 0], 2)
    pitch = 0.32 + np.deg2rad(slope) * (1 + 0.1 * (mass - 10)) + 0.017 * (mass - 10)
    d.qpos[2] = 0.74 - 0.002 * slope - 0.004 * max(slope - 9, 0)
    d.qpos[3:7] = [np.cos(pitch / 2), 0, np.sin(pitch / 2), 0]
    for a, sign in ((20, 1), (26, -1)):
        d.qpos[a : a + 6] = [-1.0, sign * 0.22, sign * 0.08, 0.68 - (pitch - 0.32) * 0.65, 0.0, 0.0]

    def residual(x):
        d.qpos[7:19] = x
        mj.mj_kinematics(m, d)
        rot = Rotation.from_quat(d.xquat[feet], scalar_first=True)
        return np.r_[(d.xpos[feet] - target).ravel(), 0.25 * rot.as_rotvec().ravel()]

    path = []
    for k in range(451):
        phase = steps * k / 450
        d.qpos[0] = k / 150
        d.qpos[1] = -0.024 * np.sin(phase * np.pi)
        for i, sign in enumerate((1, -1)):
            u = (phase - i) % 2
            t = np.clip((u - 0.1) / 0.8, 0, 1)
            x = (
                (phase - u + 2 * t * t * (3 - 2 * t) - 0.5) * 3 / steps
                - 0.07
                - 0.009 * (mass - 10)
                - 0.011 * slope
                - 0.003 * max(slope - 6, 0)
                - shift
            )
            target[i] = [x, sign * 0.119, 0.035 + lift * np.sin(t * np.pi) ** 2]
        legs = least_squares(residual, legs, bounds=m.jnt_range[1:13].T, max_nfev=12).x
        d.qpos[7:19] = legs
        mj.mj_forward(m, d)
        d.qpos[32] = max(d.sensordata[[0, 3]]) + 0.45
        path.append(d.qpos.copy())
    path = np.stack(path)
    path[:, 32] = np.maximum.accumulate(path[:, 32])
    vel = np.zeros((len(path), NV))
    for i in range(1, len(path)):
        mj.mj_differentiatePos(m, vel[i], DT, path[i - 1], path[i])
    vel[0] = vel[1]
    return np.c_[np.arange(len(path)) * DT, path, vel]


def features(m, frames):
    d = mj.MjData(m)
    out = []
    for f in frames:
        d.qpos[:] = f[1 : 1 + NQ]
        mj.mj_forward(m, d)
        out.append(d.sensordata.copy())
    return np.stack(out)


def compensation(model, frames, mass, slope):
    """用静力平衡近似两脚支撑力和手部负载，只用于初始化关节控制采样均值。"""
    from .model import V

    angle = np.deg2rad(slope)
    push = mass * 9.81 * (np.sin(angle) + 0.5 * np.cos(angle))
    support = -model.opt.gravity * model.body_subtreemass[1] + [push, 0, 0]
    data = mj.MjData(model)
    jac = np.zeros((3, NV))
    values = []
    for frame in frames:
        data.qpos[:] = frame[1:40]
        data.qvel[:] = frame[40:]
        mj.mj_forward(model, data)
        torque = data.qfrc_bias.copy()
        weights = np.exp(-np.clip((data.sensordata[[8, 11]] - 0.035) * 300, 0, 20))
        for side, weight in zip(SIDES, weights / weights.sum()):
            ankle = data.body(side + "_ankle_roll_link")
            mj.mj_jac(model, data, jac, None, ankle.xpos + [0.025, 0, -0.035], ankle.id)
            torque -= weight * (support @ jac)
            mj.mj_jacSite(model, data, jac, None, model.site(side).id)
            torque += 0.5 * push * jac[0]
        values.append((torque[V] - model.actuator_biasprm[:, 2] * data.qvel[V]) / model.actuator_gainprm[:, 0])
    return np.clip(values, -0.25, 0.25)
