# Copyright (c) 2026-2027 zh
"""内容：周期步态的双腿逆运动学、平板姿态和单调箱体参考。"""
import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .model import build, SIDES, DT, NQ, NV


def nominal(steps=24, mass=10, slope=0):
    m = build()
    d = mj.MjData(m)
    feet = [m.body(s+"_ankle_roll_link").id for s in SIDES]
    target = np.zeros((2, 3))
    legs = np.tile([-.65, 0, 0, .7, -.3, 0], 2)
    pitch = .32 + np.deg2rad(slope)*(1+.1*(mass-10)) + .017*(mass-10)
    d.qpos[2] = .74-.002*slope-.004*max(slope-9,0)
    d.qpos[3:7] = [np.cos(pitch/2), 0, np.sin(pitch/2), 0]
    for a, sign in ((20, 1), (26, -1)):
        d.qpos[a:a+6] = [-1., sign*.22, sign*.08, .68-(pitch-.32)*.65, 0., 0.]

    def residual(x):
        d.qpos[7:19] = x
        mj.mj_kinematics(m, d)
        rot = Rotation.from_quat(d.xquat[feet], scalar_first=True)
        return np.r_[(d.xpos[feet]-target).ravel(), .25*rot.as_rotvec().ravel()]

    path = []
    for k in range(451):
        phase = steps*k/450
        d.qpos[0] = k/150
        d.qpos[1] = -.024*np.sin(phase*np.pi)
        for i, sign in enumerate((1, -1)):
            u = (phase-i)%2
            t = np.clip((u-.1)/.8, 0, 1)
            x = (phase-u+2*t*t*(3-2*t)-.5)*3/steps-.07-.009*(mass-10)-.011*slope-.003*max(slope-6,0)
            target[i] = [x, sign*.119, .035+.038*np.sin(t*np.pi)**2]
        legs = least_squares(residual, legs, bounds=m.jnt_range[1:13].T, max_nfev=12).x
        d.qpos[7:19] = legs
        mj.mj_forward(m, d)
        d.qpos[32] = max(d.sensordata[[0, 3]])+.45
        path.append(d.qpos.copy())
    path = np.stack(path)
    path[:, 32] = np.maximum.accumulate(path[:, 32])
    vel = np.zeros((len(path), NV))
    for i in range(1, len(path)):
        mj.mj_differentiatePos(m, vel[i], DT, path[i-1], path[i])
    vel[0] = vel[1]
    return np.c_[np.arange(len(path))*DT, path, vel]


def features(m, frames):
    d = mj.MjData(m)
    out = []
    for f in frames:
        d.qpos[:] = f[1:1+NQ]
        mj.mj_forward(m, d)
        out.append(d.sensordata.copy())
    return np.stack(out)
