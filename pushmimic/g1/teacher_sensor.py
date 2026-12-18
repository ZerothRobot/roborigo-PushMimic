# Copyright (c) 2026-2027 zh
"""内容：模拟测量链路，按控制时钟估计双刚体速度并编码策略观测。"""

import math
from typing import NamedTuple

import torch
from torch.nn.functional import normalize

from .model import DT
from .tracking import inverse, multiply, rotate, rotvec, torso

SENSOR_DIM = 67
PROFILES = {
    "clean": (0.0, 0.0, 0, 0.0),
    "mild": (0.002, 0.2, 1, 0.01),
    "strong": (0.010, 1.0, 3, 0.05),
}


class Measurements(NamedTuple):
    joints: torch.Tensor
    rates: torch.Tensor
    gyro: torch.Tensor
    down: torch.Tensor
    poses: torch.Tensor
    valid: torch.Tensor


class Simulator:
    """仿真测量端，重力旋转只用于合成融合姿态传感器的竖直方向。"""

    def __init__(self, profile, device, seed):
        self.pos_sigma, angle, delay, self.loss = PROFILES[profile]
        self.angle_sigma = math.radians(angle)
        self.queue = [None] * delay
        self.rng = torch.Generator(device=device).manual_seed(seed)

    def sample(self, sensors, gravity, reset):
        q, dq, gyro, imu, bodies = sensors.split((23, 23, 3, 4, 14), -1)
        noise = torch.randn((len(q), 64), device=q.device, generator=self.rng)
        nq, ndq, ng, nu, np, nr = noise.split((23, 23, 3, 3, 6, 6), -1)
        joints = q + 0.001 * nq
        down = normalize(rotate(inverse(imu), gravity / 9.81) + math.radians(0.3) * nu)
        p, r = bodies.reshape(-1, 2, 7).split((3, 4), -1)
        delta = normalize(
            torch.cat((torch.ones_like(r[..., :1]), nr.reshape_as(p) * (self.angle_sigma / 2)), -1), dim=-1
        )
        poses = torch.cat((p + np.reshape_as(p) * self.pos_sigma, multiply(delta, r)), -1)
        # 腰关节与动捕按采样时间对齐，用于推算骨盆位置。
        sample = torch.cat((poses.flatten(1), joints[:, 12:13]), 1)
        if self.queue:
            self.queue = [sample if x is None else torch.where(reset, sample, x) for x in self.queue]
            self.queue.append(sample)
            sample = self.queue.pop(0)
        valid = torch.rand((len(q), 1), device=q.device, generator=self.rng) >= self.loss
        return Measurements(joints, dq + 0.01 * ndq, gyro + 0.01 * ng, down, sample, valid | reset)


class Estimator:
    """仅依赖时间对齐的测量和基础运动参考。重置时需要有效的初始动捕位姿。"""

    def __init__(self, offset):
        self.offset = offset
        self.last = None

    def update(self, packet, reset):
        current = packet.poses
        if self.last is None:
            self.last = current
            self.age = torch.zeros_like(current[:, :1])
            self.speed = torch.zeros_like(current[:, :9])
        poses = torch.where(packet.valid, current, self.last)
        p, r, box, quat, waist = poses.split((3, 4, 3, 4, 1), 1)
        half = -waist / 2
        zero = torch.zeros_like(half)
        base = multiply(r, torch.cat((half.cos(), zero, zero, half.sin()), 1))
        pelvis = p - rotate(base, self.offset)
        if not hasattr(self, "pelvis"):
            self.pelvis = pelvis
        elapsed = (self.age + 1) * DT
        angular = rotvec(multiply(quat, inverse(self.last[:, 10:14])))
        delta = torch.cat((pelvis - self.pelvis, box - self.last[:, 7:10], angular), 1)
        filtered = self.speed.lerp(delta / elapsed, 0.45)
        self.speed = torch.where(reset, 0.0, torch.where(packet.valid, filtered, self.speed))
        self.age = torch.where(packet.valid, 0.0, self.age + 1)
        self.last, self.pelvis = poses, pelvis
        self.base, self.p, self.r, self.box, self.quat = base, p, r, box, quat
        self.body = packet

    def observe(self, prev, nominal, qi, vi):
        rp, rr = torso(nominal[:, 1:40], self.offset)
        inv = inverse(self.r)
        linear, box_v, box_w = self.speed.chunk(3, 1)
        return torch.cat(
            (
                self.body.joints,
                self.body.rates * 0.1,
                rotate(inverse(self.base), linear),
                self.body.gyro * 0.25,
                self.body.down,
                prev,
                rotate(inv, self.box - self.p),
                rotvec(multiply(inv, self.quat)),
                rotate(inv, box_v),
                rotate(inv, box_w),
                nominal[:, 1 + qi],
                nominal[:, 40 + vi] * 0.1,
                rotate(inv, rp - self.p),
                rotvec(multiply(inv, rr)),
            ),
            1,
        )
