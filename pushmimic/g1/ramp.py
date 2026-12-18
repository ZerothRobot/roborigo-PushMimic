# Copyright (c) 2026-2027 zh
"""内容：将自由关节和动捕测量在坡面标定系与竖直重力世界系之间转换。"""

import numpy as np


def vector(v, angle):
    x, z = v[:, 0].copy(), v[:, 2].copy()
    c, s = np.cos(angle), np.sin(angle)
    v[:, 0], v[:, 2] = c * x + s * z, c * z - s * x


def quaternion(q, angle):
    w, x, y, z = q.copy().T
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    q[:] = np.stack((c * w - s * y, c * x + s * z, c * y + s * w, c * z - s * x), 1)


def transform(state, angle):
    out = state.copy()
    for i in (1, 33, 40, 71):
        vector(out[:, i : i + 3], angle)
    for i in (4, 36):
        quaternion(out[:, i : i + 4], angle)
    return out


def calibrate(readings, angle):
    for i in (53, 60):
        vector(readings[:, i : i + 3], angle)
    for i in (49, 56, 63):
        quaternion(readings[:, i : i + 4], angle)
