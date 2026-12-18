# Copyright (c) 2026-2027 zh
"""内容：合成带时延的局部里程计、融合姿态、双目标记和箱面深度点。"""

import torch
from torch.nn.functional import normalize

from .camera import StereoCamera
from .student import Packet
from .tracking import inverse, multiply, rotate
from .vision import MOUNT


class Onboard:
    def __init__(self, model, size, device, seed=0, shared_noise=False):
        self.camera = StereoCamera(model, size, device, seed, shared_noise=shared_noise)
        self.pelvis = model.body("pelvis").id
        self.rng = torch.Generator(device=device).manual_seed(seed + 871)
        self.count = 1 if shared_noise else size
        self.drift = torch.zeros(size, 6, device=device)
        self.pending = None
        self.mount = torch.tensor(MOUNT, device=device)
        y, z = torch.meshgrid(torch.linspace(-0.33, 0.33, 4, device=device),
                              torch.linspace(-0.8, 0.15, 4, device=device), indexing="ij")
        self.rays = torch.stack((torch.ones_like(y), y, z), -1).reshape(1, 16, 3)

    def depth(self, positions, quats, noise):
        cam = self.camera
        origin = positions[:, cam.torso]
        inv = inverse(quats[:, cam.torso])
        center = rotate(inv, positions[:, cam.box] - origin) - self.mount
        orientation = multiply(inv, quats[:, cam.box])
        axis = torch.zeros_like(center)
        axis[:, 0] = 1
        normal = rotate(orientation, axis)
        distance = (normal * center).sum(1, True) - 0.45
        dot = (normal[:, None] * self.rays).sum(-1)
        depth = distance / dot.clamp_min(0.01)
        point = self.rays * depth[..., None]
        local = rotate(inverse(orientation[:, None]), point - center[:, None])
        good = (dot > 0.1) & (depth > 0.07) & (depth < 1.9)
        good &= (local[..., 1].abs() < 0.45) & (local[..., 2].abs() < 0.5)
        arm = rotate(inv[:, None], positions[:, cam.arms] - origin[:, None]) - self.mount
        t = (arm[:, None] * self.rays[:, :, None]).sum(-1) / self.rays.square().sum(-1, True)
        d2 = (arm[:, None] - t[..., None] * self.rays[:, :, None]).square().sum(-1)
        good &= ~((t > 0) & (t < depth[..., None]) & (d2 < 0.06**2)).any(-1)
        good &= noise[:, 16:] > -1.65
        result = self.mount + self.rays * (depth + noise[:, :16] * 0.0015)[..., None]
        return torch.where(good[..., None], result, 0.0)

    def sample(self, sensors, positions, quats, gravity, reset):
        noise = torch.randn((self.count, 96), device=sensors.device, generator=self.rng)
        nq, nv, ng, nd, walk, jitter, depth = noise.split((23, 23, 3, 3, 6, 6, 32), -1)
        q, v, gyro, _ = sensors.split((23, 23, 3, 3), -1)
        base = quats[:, self.pelvis]
        down = normalize(rotate(inverse(base), gravity / 9.81) + 0.005 * nd)
        self.drift = torch.where(reset[:, None], 0.0, self.drift + 0.00012 * walk)
        bias = self.drift + 0.001 * jitter
        position = positions[:, self.pelvis] + bias[:, :3]
        delta = normalize(torch.cat((torch.ones_like(position[:, :1]), 0.5 * bias[:, 3:]), 1))
        pose = torch.cat((position, multiply(delta, base)), 1)
        points = self.depth(positions, quats, depth)
        pixels, valid = self.camera.project(positions, quats)
        current = (pose, pixels, valid, points)
        # 启动前静止预采一帧，用于对齐异步观测。重置不得继承前一回合的数据。
        if self.pending is None:
            self.pending = current
        delivered = [torch.where(reset.view(-1, *([1] * (x.ndim-1))), x, last)
                     for x, last in zip(current, self.pending)]
        self.pending = current
        return Packet(q + 0.001*nq, v + 0.01*nv, gyro + 0.01*ng, down, *delivered)
