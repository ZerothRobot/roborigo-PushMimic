# Copyright (c) 2026-2027 zh
"""内容：由校正后的双目角点三角定位箱体，并融合编码器与骨盆 IMU。"""

import torch
from torch.nn.functional import normalize

WIDTH, HEIGHT, FOCAL = 640, 480, 210.0
BASELINE = 0.06
MOUNT = (0.09, 0.0, 0.30)
MARKER = (-0.45, 0.0, 0.33)
SIDE = 0.10
SENSOR_DIM = 52
ACTOR_DIM = 141
CRITIC_DIM = ACTOR_DIM + 78


def triangulate(pixels):
    """输入为批次 × 左右相机 × 四角 × 像素坐标，输出中心和箱体前、上轴。"""
    u, v = pixels.unbind(-1)
    disparity = u[:, 0] - u[:, 1]
    depth = FOCAL * BASELINE / disparity.clamp_min(1)
    left = (WIDTH / 2 - u.mean(1)) * depth / FOCAL
    up = (HEIGHT / 2 - v.mean(1)) * depth / FOCAL
    corners = torch.stack((depth + MOUNT[0], left + MOUNT[1], up + MOUNT[2]), -1)
    a, b, c, d = corners.unbind(1)
    y = ((a - b) + (d - c)) * 0.5
    z = ((a - d) + (b - c)) * 0.5
    x = normalize(torch.linalg.cross(y, z), dim=-1)
    z_axis = torch.linalg.cross(x, normalize(y, dim=-1))
    center = corners.mean(1) - MARKER[0] * x - MARKER[2] * z_axis
    pose = torch.cat((center, x, z_axis), -1)
    consistent = ((y.norm(dim=1) - SIDE).abs() < 0.03) & ((z.norm(dim=1) - SIDE).abs() < 0.03)
    valid = (disparity > 3).all(1) & consistent & (x.norm(dim=1) > 0.9) & pose.isfinite().all(1)
    return pose, valid


class Tracker:
    """50 Hz 更新一次。输入为已经完成传输的像素测量。"""

    def __init__(self, size, device):
        self.pose = torch.zeros(size, 9, device=device)
        self.rate = torch.zeros_like(self.pose)
        self.age = torch.full((size, 1), 6.0, device=device)
        self.fresh = torch.zeros(size, 1, dtype=torch.bool, device=device)

    def update(self, pixels, valid, reset):
        pose, geometric = triangulate(pixels)
        self.fresh = (valid & geometric)[:, None]
        age = torch.where(reset[:, None], 6.0, self.age)
        delta = (pose - self.pose) * (50 / (age + 1))
        rate = self.rate.lerp(delta.clamp(-5, 5), 0.25)
        self.rate = torch.where(age < 6, torch.where(self.fresh, rate, self.rate * 0.7), 0.0)
        self.age = torch.where(self.fresh, 0.0, (age + 1).clamp_max(6))
        self.pose = torch.where(self.fresh, pose, torch.where(self.age < 6, self.pose, 0.0))
        self.rate = torch.where(self.age < 6, self.rate, 0.0)

    def observe(self, sensors, previous, ref_q, ref_v):
        pos, vel, gyro, acc = sensors.split((23, 23, 3, 3), dim=-1)
        return torch.cat((
            pos, vel * 0.1, gyro * 0.25, (acc / 9.81).clamp(-4, 4), previous,
            ref_q, ref_v * 0.1, self.pose, self.rate * 0.2, self.fresh.float(), self.age / 6,
        ), -1)
