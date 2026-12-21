# Copyright (c) 2026-2027 zh
"""内容：G1 动态工况、双时间尺度测量历史与接触恢复奖励。"""

import torch

from .model import DT

EXTRA = 25


class History:
    def __init__(self, mode="dual"):
        self.motion_alpha, self.resistance_alpha = {
            "dual": (0.55, 0.05),
            "fast": (0.55, 0.55),
            "slow": (0.05, 0.05),
        }[mode]
        self.fast = self.slow = None

    def update(self, x, reset):
        motion = x[:, 46:55]
        resistance = torch.cat((x[:, 78:81], x[:, 84:87], x[:, 13:23] - x[:, 103:113]), 1)
        if self.fast is None:
            self.fast, self.slow = motion, resistance
        self.fast = torch.where(reset, motion, self.fast.lerp(motion, self.motion_alpha))
        self.slow = torch.where(reset, resistance, self.slow.lerp(resistance, self.resistance_alpha))
        return torch.cat((x, motion - self.fast, self.slow), 1)


def expand(policy):
    for name in ("actor.0.weight", "critic.0.weight"):
        w = policy[name]
        split = 142
        policy[name] = torch.cat((w[:, :split], w.new_zeros(len(w), EXTRA), w[:, split:]), 1)
    return policy


class Schedule:
    def __init__(self, e, cases):
        self.grid = e.params.new_tensor(cases)
        self.home = e.ids.clone()
        self.goal = self.home.clone()
        self.event = torch.full_like(e.k, 451)
        self.mu = e.params[:, 0].clone().fill_(0.5)
        self.pulse = torch.zeros_like(self.mu)
        self.crate = e.sim.mj_model.geom("crate").id
        self.history = History()
        self.fields = {}
        for key in (
            "body_mass",
            "body_inertia",
            "body_invweight0",
            "dof_invweight0",
            "body_subtreemass",
        ):
            field = getattr(e.sim.model, key)
            self.fields[key] = field[:, -6:] if key == "dof_invweight0" else field[:, -1]
        self.base = {k: v.clone() for k, v in self.fields.items()}
        self.world = e.sim.model.body_subtreemass[:, 0].clone()

    def reset(self, e, mask):
        r = torch.rand((6, e.size), device=e.device)
        extreme = r[0] < 0.28
        start = torch.where(extreme, (r[1] * 210).long(), e.k)
        e.k = torch.where(mask, start, e.k)
        e.ids = torch.where(mask, torch.where(extreme, 175, self.home), e.ids)
        target = torch.where(extreme, torch.where(r[2] < 0.5, 15, 160), (176 * r[2]).long())
        self.goal = torch.where(mask, target, self.goal)
        event = e.k + 10 + ((435 - e.k).clamp_min(0) * r[3]).long()
        self.event = torch.where(
            mask,
            torch.where(extreme, 225, torch.where(r[0] < 0.65, event, 451)),
            self.event,
        )
        self.mu = torch.where(mask, torch.where(extreme, 0.5, 0.32 + 0.36 * r[4]), self.mu)
        self.pulse = torch.where(mask, torch.where((~extreme) & (r[5] < 0.35), 100.0, 0.0), self.pulse)

    def apply(self, e):
        e.params = self.grid[e.ids]
        mass, slope = e.params.T
        original = self.grid[self.home, 0]
        ratio = mass / original
        for key, field in self.fields.items():
            factor = ratio.reciprocal() if "invweight" in key else ratio
            field.copy_(self.base[key] * factor.reshape(-1, *([1] * (field.ndim - 1))))
        e.sim.model.body_subtreemass[:, 0] = self.world + mass - original
        angle = torch.deg2rad(slope)
        e.gravity[:, 0] = -9.81 * angle.sin()
        e.gravity[:, 2] = -9.81 * angle.cos()
        e.sim.model.geom_friction[:, self.crate, 0] = torch.where(e.k >= self.event, self.mu, 0.5)

    def before_step(self, e):
        e.d.xfrc_applied[:, -1, 0] = torch.where(
            ((e.k - self.event).abs() <= 1) & (self.event < 450), self.pulse, 0.0
        )

    def bonus(self, e):
        feet = e.d.sensordata[:, 6:12].reshape(-1, 2, 3)
        com = e.d.subtree_com[:, 1]
        cp = com[:, :2] + (com[:, :2] - self.com) / DT * (com[:, 2:3].clamp_min(0.1) / 9.81).sqrt()
        dist = (feet[:, :, :2] - cp[:, None]).square().sum(2)
        support = (feet[:, :, 2] < 0.105).float()
        placement = (support * torch.exp(-dist / 0.04)).amax(1)
        both = (e.d.sensordata[:, 16:18] > 0).all(1)
        recovering = (e.k >= self.event) & (e.k < self.event + 50)
        e.d.xfrc_applied[:, -1, 0] = 0
        capture = 0.0 if getattr(self, "omit", "none") == "capture" else 0.5
        return DT * (capture * placement + (0.25 + recovering.float()) * both)
