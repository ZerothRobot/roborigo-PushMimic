# Copyright (c) 2026-2027 zh
"""内容：按质量与坡度分配 G1 仿真环境，分离基础参考与训练目标。"""

import json

import mujoco as mj
import numpy as np
import torch

from .model import SUB, Q, V
from .onboard import Onboard
from .parallel import simulation
from .refine import Refine
from .student import Student
from .tracking import relative, reward
from .vision import SENSOR_DIM


def dataset(folder, cases, mode):
    ref = np.load(folder / "nominal.npy")
    if ref.shape != (451, 77) or not np.isfinite(ref).all():
        raise ValueError("Invalid nominal reference")
    if mode == "baseline":
        return ref, ref[None]
    targets = []
    for m, s in cases:
        with np.load(folder / f"m{m}_s{s}.npz") as file:
            meta = json.loads(str(file["meta"]))
            state = file["state"]
        if (
            (meta["mass"], meta["slope"]) != (m, s)
            or state.shape != ref.shape
            or not np.isfinite(state).all()
        ):
            raise ValueError(f"Invalid reference: {m}, {s}")
        if (
            meta["forbidden"]
            or meta["height"] < 0.45
            or meta["error"] > 0.1
            or not np.allclose(state[:, 0], ref[:, 0])
        ):
            raise ValueError(f"Rejected reference: {m}, {s}")
        targets.append(state)
    return ref, np.stack(targets)


def link_frames(model, frames, device, torso_id):
    data = mj.MjData(model)
    x = np.empty((len(frames), model.nbody, 13), dtype=np.float32)
    for i, row in enumerate(frames):
        data.qpos[:] = row[1:40]
        data.qvel[:] = row[40:]
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        mj.mj_comVel(model, data)
        x[i, :, :3], x[i, :, 3:7], x[i, :, 7:] = data.xpos, data.xquat, data.cvel
    x = torch.as_tensor(x, device=device)
    return relative(x[..., :3], x[..., 3:7], x[..., 7:], torso_id)[:, 1:-1]


class GridEnv:
    def __init__(
        self,
        folder,
        cases,
        mode,
        size,
        device,
        nominal_reset=0.0,
        seed=0,
        dynamic=False,
        fixed_conditions=False,
        omit="none",
    ):
        self.nominal_reset = nominal_reset
        self.device, self.size = device, size
        nominal, targets = dataset(folder, cases, mode)
        assignment = torch.arange(size, device=device) % len(cases)
        self.params = torch.tensor(cases, device=device, dtype=torch.float32)[assignment]
        self.ids = assignment if mode == "distill" else torch.zeros_like(assignment)
        self.sim, self.gravity = simulation(self.params, device, dynamic)
        m = self.sim.mj_model
        self.onboard = Onboard(m, size, device, seed=seed)
        self.torso_id = m.body("torso_link").id

        def tensor(x):
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        self.nominal, self.goals = tensor(nominal), tensor(targets)
        self.links = torch.stack([link_frames(m, t, device, self.torso_id) for t in targets])
        self.offset = tensor(m.body("torso_link").pos).expand(size, 3)
        self.student = Student(self.offset, omit)
        self.up = tensor([0, 0, 1]).expand(size, 3)
        self.qi, self.vi = (torch.as_tensor(x, device=device) for x in (Q, V))
        self.low, self.high = tensor(m.jnt_range[m.actuator_trnid[:, 0]]).T
        self.kp, self.kd = tensor(m.actuator_gainprm[:, 0]), tensor(-m.actuator_biasprm[:, 2])
        self.ankles = torch.tensor([4, 5, 10, 11], device=device)
        self.k = torch.zeros_like(self.ids)
        self.prev = torch.zeros((size, 23), device=device)
        self.prev2 = torch.zeros_like(self.prev)
        self.d = self.sim.data
        self.dynamic = Refine(self, cases) if dynamic else None
        self.fixed_conditions = fixed_conditions
        if self.dynamic:
            self.dynamic.omit = omit
        self.reset(torch.ones_like(self.ids, dtype=torch.bool))

    def reset(self, mask):
        start = torch.randint(450, (self.size,), device=self.device)
        self.k = torch.where(mask, start, self.k)
        if self.dynamic:
            self.dynamic.reset(self, mask)
            if not self.fixed_conditions:
                self.ids = torch.where(self.k >= self.dynamic.event, self.dynamic.goal, self.ids)
            self.dynamic.apply(self)
        init = self.goals[self.ids, self.k]
        if self.nominal_reset:
            use_nominal = torch.rand((self.size, 1), device=self.device) < self.nominal_reset
            init = torch.where(use_nominal, self.nominal[self.k], init)
        q, v = init[:, 1:40].clone(), init[:, 40:].clone()
        q[:, :2] += torch.empty_like(q[:, :2]).uniform_(-0.003, 0.003)
        q[:, self.qi] += torch.empty_like(self.prev).uniform_(-0.012, 0.012)
        v[:, :6] += torch.empty_like(v[:, :6]).uniform_(-0.04, 0.04)
        mask = mask[:, None]
        self.d.qpos[:] = torch.where(mask, q, self.d.qpos[:])
        self.d.qvel[:] = torch.where(mask, v, self.d.qvel[:])
        self.d.qacc_warmstart[:] = torch.where(mask, 0.0, self.d.qacc_warmstart[:])
        self.d.ctrl[:] = torch.where(mask, self.nominal[self.k][:, 1 + self.qi], self.d.ctrl[:])
        self.sim.forward()
        if self.dynamic:
            self.dynamic.com = self.d.subtree_com[:, 1, :2].clone()
        self.reset_mask = mask
        packet = self.onboard.sample(
            self.d.sensordata[:, -SENSOR_DIM:], self.d.xpos[:], self.d.xquat[:], self.gravity, mask[:, 0]
        )
        self.student.update(packet, mask[:, 0])
        self.prev = torch.where(mask, 0.0, self.prev)
        self.prev2 = torch.where(mask, 0.0, self.prev2)

    def obs(self):
        # 纯读取，PPO 额外查询末帧价值不会推进视觉历史。
        nominal = self.nominal[self.k]
        actor = self.student.observe(self.prev, nominal, self.qi, self.vi)
        target = self.goals[self.ids, self.k, 1:]
        critic = torch.cat((actor, self.params * 0.1, target[:, :39], target[:, 39:] * 0.1), 1)
        return actor, critic

    def step(self, action):
        if self.dynamic:
            self.dynamic.before_step(self)
        self.k += 1
        ctrl = torch.clamp(self.nominal[self.k][:, self.qi + 1] + 0.25 * action, self.low, self.high)
        self.d.ctrl[:] = ctrl
        forbidden = torch.zeros_like(self.k, dtype=torch.bool)
        for _ in range(SUB):
            self.sim.step()
            forbidden |= (self.d.sensordata[:, 18:-SENSOR_DIM] > 0).any(1)
        self.sim.forward()
        value, fail = reward(self, action, ctrl, self.goals[self.ids, self.k], forbidden)
        if self.dynamic:
            value += self.dynamic.bonus(self)
        done = fail | (self.k == 450)
        self.prev2, self.prev = self.prev, action
        self.reset(done)
        return value, done, fail
