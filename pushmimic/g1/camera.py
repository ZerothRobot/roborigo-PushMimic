# Copyright (c) 2026-2027 zh
"""内容：用双目针孔相机仿真箱面标记角点及其可见性，仅输出像素和有效位。"""

import torch

from .tracking import inverse, rotate
from .vision import BASELINE, FOCAL, HEIGHT, MARKER, MOUNT, SIDE, WIDTH


class StereoCamera:
    def __init__(self, model, size, device, seed=0, noise=0.25, dropout=0.02, shared_noise=False):
        self.torso = model.body("torso_link").id
        self.box = model.body("box").id
        names = ("elbow_link", "wrist_roll_rubber_hand", "plate")
        self.arms = [model.body(f"{side}_{name}").id for side in ("left", "right") for name in names]
        self.noise, self.dropout = noise, dropout
        self.shared_noise = shared_noise
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.pending = torch.zeros(size, 2, 4, 2, device=device)
        self.visible = torch.zeros(size, dtype=torch.bool, device=device)
        signs = torch.tensor([[0, 1, 1], [0, -1, 1], [0, -1, -1], [0, 1, -1]], device=device)
        self.points = signs * (SIDE / 2) + torch.tensor(MARKER, device=device)
        self.eyes = torch.tensor(MOUNT, device=device) + torch.tensor(
            [[0, BASELINE / 2, 0], [0, -BASELINE / 2, 0]], device=device
        )

    def project(self, positions, quats):
        """将仿真几何投影到左右像面，在每一条角点视线上检查遮挡。"""
        origin = positions[:, self.torso, None]
        inv = inverse(quats[:, self.torso, None])
        corners = rotate(quats[:, self.box, None], self.points[None]) + positions[:, self.box, None]
        corners = rotate(inv, corners - origin)
        rays = corners[:, None] - self.eyes[None, :, None]
        depth = rays[..., 0].clamp_min(0.01)
        u = WIDTH / 2 - rays[..., 1] * FOCAL / depth
        v = HEIGHT / 2 - rays[..., 2] * FOCAL / depth
        front = torch.linalg.cross(corners[:, 0] - corners[:, 1], corners[:, 0] - corners[:, 3])
        facing = (front[:, None] * rays[:, :, 0]).sum(-1) > 0
        inside = (depth > 0.07) & (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)

        arm = rotate(inv, positions[:, self.arms] - origin)
        mid = (arm[:, [0, 1, 3, 4]] + arm[:, [1, 2, 4, 5]]) * 0.5
        obstacles = torch.cat((arm, mid), 1)[:, None, None] - self.eyes[None, :, None, None]
        direction = rays[..., None, :]
        t = (obstacles * direction).sum(-1) / direction.square().sum(-1).clamp_min(1e-6)
        distance = (obstacles - t[..., None] * direction).square().sum(-1)
        blocked = ((t > 0) & (t < 1) & (distance < 0.055**2)).any((1, 2, 3))
        visible = inside.all((1, 2)) & facing.all(1) & ~blocked
        pixels = torch.stack((u, v), -1)
        # 独立评估为所有工况复用同一测量噪声序列，训练时各环境独立。
        n = 1 if self.shared_noise else pixels.size(0)
        noise = torch.randn((n, 2, 4, 2), generator=self.rng, device=pixels.device)
        pixels = ((pixels + self.noise * noise) * 16).round() / 16
        keep = torch.rand((n,), generator=self.rng, device=pixels.device) >= self.dropout
        visible = visible & keep
        return torch.where(visible[:, None, None, None], pixels, 0.0), visible

    def capture(self, positions, quats, reset):
        # 输出上一帧结果，重置环境的历史帧一律丢弃。
        ready = self.visible & ~reset
        previous = torch.where(ready[:, None, None, None], self.pending, 0.0)
        self.pending, self.visible = self.project(positions, quats)
        return previous, ready
