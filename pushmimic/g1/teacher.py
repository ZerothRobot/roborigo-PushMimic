# Copyright (c) 2026-2027 zh
"""内容：仅训练时在学生访问的状态上生成冻结教师动作监督。"""

import torch

from ..ppo import ActorCritic
from .dynamic import EXTRA, History
from .teacher_sensor import Estimator, Simulator


class Teacher:
    def __init__(self, checkpoint, env, seed):
        ck = torch.load(checkpoint, map_location=env.device, weights_only=True)
        extra = EXTRA if ck.get("dynamic") else 0
        self.history = History() if extra else None
        self.net = ActorCritic(142 + extra, 220 + extra, 23).to(env.device)
        self.net.load_state_dict(ck["policy"])
        self.net.eval().requires_grad_(False)
        self.sensor = Simulator(ck["profile"], env.device, seed + 123)
        self.estimator = Estimator(env.offset)
        self.indices = [env.torso_id, env.sim.mj_model.body("box").id]
        self.pelvis = env.sim.mj_model.body("pelvis").id

    @torch.no_grad()
    def initialize(self, student):
        for name, source in self.net.state_dict().items():
            dest = student.state_dict()[name]
            if name.endswith("0.weight"):
                dest.zero_()
                dest[:, :142] = source[:, :142]
                if name.startswith("critic"):
                    dest[:, -78:] = source[:, -78:]
            else:
                dest.copy_(source)

    @torch.no_grad()
    def label(self, env):
        d = env.d
        bodies = torch.cat((d.xpos[:, self.indices], d.xquat[:, self.indices]), -1)
        raw = torch.cat((d.sensordata[:, -52:-3], d.xquat[:, self.pelvis], bodies.flatten(1)), 1)
        packet = self.sensor.sample(raw, env.gravity, env.reset_mask)
        self.estimator.update(packet, env.reset_mask)
        obs = self.estimator.observe(env.prev, env.nominal[env.k], env.qi, env.vi)
        if self.history:
            obs = self.history.update(obs, env.reset_mask)
        return self.net.actor(obs)
