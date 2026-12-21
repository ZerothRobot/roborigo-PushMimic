# Copyright (c) 2026-2027 zh
"""内容：分配固定与动态工况，约束末段位置和高摩擦下的箱体姿态。"""

import torch

from .dynamic import Schedule
from .model import DT


class Refine(Schedule):
    progress = 0.0
    omit = "none"

    def reset(self, e, mask):
        r, a, b, c, d, f = torch.rand((6, e.size), device=e.device)
        fixed = r < 0.45
        unload = (r >= 0.45) & (r < 0.65)
        friction = (r >= 0.65) & (r < 0.85)
        hard = unload | friction
        start = torch.where(hard, (a * 160).long(), e.k)
        start = torch.where(b < 0.25, 0, start)
        e.k = torch.where(mask, start, e.k)
        e.ids = torch.where(mask, torch.where(hard, 175, self.home), e.ids)
        target = torch.where(unload, torch.where(c < 0.5, 15, 160), (176 * c).long())
        self.goal = torch.where(mask, torch.where(friction, 175, target), self.goal)
        random_time = e.k + 10 + ((430 - e.k).clamp_min(0) * d).long()
        hard_time = torch.where(d < 0.5, 225, 165 + ((d - 0.5) * 240).long())
        event = torch.where(fixed, 451, torch.where(hard, hard_time, random_time))
        self.event = torch.where(mask, event, self.event)
        limit = 0.68 if self.omit == "curriculum" else 0.57 + 0.11 * min(self.progress * 3, 1.0)
        high = torch.where(f < 0.5, limit, limit - (f - 0.5) * 0.12)
        mu = torch.where(friction, high, torch.where(unload, 0.5, 0.32 + 0.36 * f))
        self.mu = torch.where(mask, mu, self.mu)
        self.pulse = torch.where(mask, torch.where((r >= 0.85) & (a < 0.35), 100.0, 0.0), self.pulse)

    def bonus(self, e):
        base = super().bonus(e)
        q = e.d.qpos[:]
        error = (q[:, 32:35] - e.nominal[e.k, 33:36]).square().sum(1)
        precision = torch.exp(-error / 0.06**2)
        high = (self.mu > 0.5) & (e.k > self.event)
        tilt = q[:, 36:38].square().sum(1)
        speed = e.d.qvel[:, 31] - e.nominal[e.k, 71]
        stable = torch.exp(-tilt / 0.003) * torch.exp(-speed.square() / 0.09)
        terminal = 0.0 if self.omit == "terminal" else 2.5
        stability = 0.0 if self.omit == "stability" else 1.5
        return base + DT * ((0.4 + terminal * (e.k > 375)) * precision + stability * high * stable)
