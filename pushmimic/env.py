# Copyright (c) 2026-2027 zh
"""内容：非对称观测、参考跟踪与推箱任务终止条件。"""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .motion import reference, restore
from .scene import SUB, scene


def rotation(q):
    return Rotation.from_quat(q, scalar_first=True)


def torso(data):
    body = data.body("torso_link")
    return body.xpos, rotation(body.xquat)


def observe(model, data, nominal, goal, previous, condition):
    pos, rot = torso(data)
    ref_pos, ref_rot = torso(nominal)
    q, v = data.qpos, data.qvel
    base = rotation(q[3:7])
    box = rotation(q[31:35])
    # 角速度由箱体局部系转至坡面系，再转至躯干系。
    actor = np.r_[q[7:28], v[6:27], base.inv().apply(v[:3]), v[3:6],
                  base.inv().apply(model.opt.gravity / 9.81), previous,
                  rot.inv().apply(q[28:31]-pos), (rot.inv()*box).as_rotvec(),
                  rot.inv().apply(v[27:30]), rot.inv().apply(box.apply(v[30:33])),
                  nominal.qpos[7:28], nominal.qvel[6:27], rot.inv().apply(ref_pos-pos),
                  (rot.inv()*ref_rot).as_rotvec()]
    critic = np.r_[actor, condition, goal.qpos, goal.qvel]
    return actor.astype(np.float32), critic.astype(np.float32)


def tracking(data, goal, action, previous, forbidden, cfg):
    pos, rot = torso(data)
    ref_pos, ref_rot = torso(goal)
    box_err = np.linalg.norm(data.qpos[28:31]-goal.qpos[28:31])
    box_angle = (rotation(data.qpos[31:35]).inv()*rotation(goal.qpos[31:35])).magnitude()
    tilt = np.linalg.norm(rot.apply([0, 0, 1])-ref_rot.apply([0, 0, 1]))
    height = abs(pos[2]-ref_pos[2])
    link_err = rot.inv().apply(data.xpos[2:-1]-pos)-ref_rot.inv().apply(goal.xpos[2:-1]-ref_pos)
    terms = {
        "torso": np.exp(-np.sum((pos-ref_pos)**2)/.01 - (rot.inv()*ref_rot).magnitude()**2/.16),
        "links": np.exp(-np.mean(link_err**2)/.0025),
        "box": np.exp(-(box_err/.08)**2 - (box_angle/.3)**2),
        "velocity": np.exp(-np.mean((data.qvel[27:]-goal.qvel[27:])**2)/.25),
        "smooth": -.02*np.mean((action-previous)**2),
    }
    failed = (forbidden or height > cfg["height_limit_m"] or
              tilt > 2*np.sin(cfg["tilt_limit_rad"]/2) or box_err > cfg["box_error_m"]
              or box_angle > cfg["box_angle_rad"])
    return terms, bool(failed)


class PushEnv:
    def __init__(self, nominal, augmented, mass, slope, mode, cfg):
        self.goal = reference(nominal, augmented, mass, slope, mode)
        self.nominal, self.condition, self.cfg = nominal, (mass, slope), cfg
        self.model = scene(mass, slope)
        self.data, self.ref, self.target = (mj.MjData(self.model) for _ in range(3))
        self.done = True

    def _frames(self):
        restore(self.model, self.ref, self.nominal.state[self.k])
        restore(self.model, self.target, self.goal.state[self.k])

    def observations(self):
        return observe(self.model, self.data, self.ref, self.target, self.previous, self.condition)

    def reset(self, k=0):
        if not 0 <= k < len(self.nominal.state)-1:
            raise ValueError("Invalid reset phase")
        self.k, self.done, self.previous = k, False, np.zeros(21)
        self._frames()
        restore(self.model, self.data, self.goal.state[k])
        return self.observations()

    def step(self, action):
        if self.done:
            raise RuntimeError("Reset required")
        action = np.asarray(action, dtype=float)
        if action.shape != (21,) or not np.isfinite(action).all():
            raise ValueError("Expected 21 finite actions")
        self.k += 1
        self._frames()
        limits = self.model.jnt_range[1:22]
        self.data.ctrl[:] = np.clip(self.ref.qpos[7:28]+self.cfg["residual_rad"]*action, *limits.T)
        forbidden = False
        hands = np.zeros(2, bool)
        for _ in range(SUB):
            mj.mj_step(self.model, self.data)
            forbidden |= bool(self.data.sensordata[18:].any())
            hands |= self.data.sensordata[16:18] > 0
        mj.mj_forward(self.model, self.data)
        forbidden |= bool(self.data.sensordata[18:].any())
        terms, failed = tracking(self.data, self.target, action, self.previous, forbidden, self.cfg)
        self.previous = action.copy()
        self.done = failed or self.k == len(self.nominal.state)-1
        return self.observations(), sum(terms.values()), self.done, dict(terms=terms, failed=failed, hands=hands)
