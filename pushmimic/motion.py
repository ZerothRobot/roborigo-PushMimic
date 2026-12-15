# Copyright (c) 2026-2027 zh
"""内容：参考帧格式、工况校验与论文第 III-B 节的参考动作分配。"""
from dataclasses import dataclass
from pathlib import Path

import mujoco as mj
import numpy as np

from .scene import DT, NQ


@dataclass(frozen=True)
class Motion:
    state: np.ndarray
    mass: float
    slope: float

    def __post_init__(self):
        s = self.state
        if s.ndim != 2 or s.shape[1] != 69 or len(s) < 2 or not np.isfinite(s).all():
            raise ValueError("Expected finite [T,69] states")
        if not np.allclose(s[:, 0], np.arange(len(s))*DT, atol=1e-6):
            raise ValueError("Invalid phase clock")
        for q in (s[:, 4:8], s[:, 32:36]):
            if not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5):
                raise ValueError("Invalid quaternion")

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["state"], float(data["mass"]), float(data["slope"]))

    def save(self, path: Path):
        np.savez_compressed(path, state=self.state, mass=self.mass, slope=self.slope)


def reference(nominal, augmented, mass, slope, mode):
    if mode == "baseline":
        return nominal
    if mode != "distill" or augmented is None:
        raise ValueError("Distillation requires an augmented reference")
    if (augmented.mass, augmented.slope) != (mass, slope) or len(nominal.state) != len(augmented.state):
        raise ValueError("Scenario or phase mismatch")
    return augmented


def contact_fixture(model):
    """仅用于接口检查，两个相同姿态不代表推箱示范。"""
    q = model.qpos0.copy()
    for side, sign in (("left", 1), ("right", -1)):
        for suffix, angle in (("arm_pitch", -1.1), ("elbow_pitch", .55)):
            q[model.joint(f"{side}_{suffix}_joint").qposadr[0]] = sign * angle
    q[28] = .536
    states = np.tile(np.r_[0., q, np.zeros(model.nv)], (2, 1))
    states[1, 0] = DT
    return Motion(states, .5, 0.)


def restore(model, data, frame):
    mj.mj_resetData(model, data)
    data.time = frame[0]
    data.qpos[:] = frame[1:NQ+1]
    data.qvel[:] = frame[NQ+1:]
    data.ctrl[:] = data.qpos[7:28]
    mj.mj_forward(model, data)
