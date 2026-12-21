# Copyright (c) 2026-2027 zh
"""内容：从本地传感器包估计机器人和箱体状态，构造学生观测。"""

from typing import NamedTuple

import torch
from torch.nn.functional import normalize

from .depth import fit_plane
from .tracking import inverse, multiply, rotate, rotvec, torso
from .vision import MARKER, triangulate

ACTOR_DIM = 151
CRITIC_DIM = ACTOR_DIM + 78


class Packet(NamedTuple):
    joints: torch.Tensor
    rates: torch.Tensor
    gyro: torch.Tensor
    down: torch.Tensor
    base_pose: torch.Tensor
    pixels: torch.Tensor
    valid: torch.Tensor
    depth_points: torch.Tensor


def axes_quat(x, z):
    y = normalize(torch.linalg.cross(z, x))
    z = torch.linalg.cross(x, y)
    trace = 1 + x[:, 0] + y[:, 1] + z[:, 2]
    return normalize(torch.stack((trace, y[:, 2] - z[:, 1], z[:, 0] - x[:, 2], x[:, 1] - y[:, 0]), 1))


class Student:
    def __init__(self, offset, omit="none"):
        self.omit = omit
        self.offset = offset
        self.prior = offset.new_tensor([[0.88, 0.0, 0.0]]).expand_as(offset)
        self.age = torch.full_like(offset[:, :1], 10.0)
        self.velocity = torch.zeros_like(offset)
        self.box = torch.zeros_like(offset)
        self.quat = torch.zeros_like(offset[:, :1]).expand(-1, 4).clone()
        self.quat[:, 0] = 1
        self.rate = torch.zeros_like(offset).repeat(1, 2)
        self.history = torch.zeros_like(self.rate)
        self.last_base = None

    def update(self, packet, reset):
        self.packet = packet
        mask = reset[:, None]
        pelvis, base = packet.base_pose.split((3, 4), 1)
        waist = packet.joints[:, 12:13]
        if self.last_base is None:
            self.last_base, self.waist = pelvis, waist
        half = torch.where(mask, waist, self.waist) / 2
        zero = torch.zeros_like(half)
        self.r = multiply(base, torch.cat((half.cos(), zero, zero, half.sin()), 1))
        self.p = pelvis + rotate(base, self.offset)
        self.velocity = torch.where(mask, 0.0, self.velocity.lerp((pelvis - self.last_base) * 50, 0.45))
        self.base, self.last_base, self.waist = base, pelvis, waist

        pose, valid = triangulate(packet.pixels)
        center, front, up = pose.split(3, 1)
        if self.omit == "plane":
            normal = torch.zeros_like(front)
            dist = torch.zeros_like(self.age)
            plane = torch.zeros_like(self.age, dtype=torch.bool)
        else:
            normal, dist, plane = fit_plane(packet.depth_points)
        self.plane_valid = plane
        consistent = ((front * normal).sum(1, True) > 0.95) & (
            ((center * normal).sum(1, True) - dist - 0.45).abs() < 0.08
        )
        # 深度拟合提供法向，标记提供平面内的位置和转角。
        tag = center + MARKER[0] * front + MARKER[2] * up
        front = torch.where(plane, normal, front)
        orientation = axes_quat(front, up)
        aligned = normalize(up - (up * front).sum(1, True) * front)
        center = tag - MARKER[0] * front - MARKER[2] * aligned
        correction = (dist + 0.45 - (center * front).sum(1, True)) * front
        measured = self.p + rotate(self.r, center + torch.where(plane, correction, 0.0))
        quat = multiply(self.r, orientation)
        age = torch.where(mask, 10.0, self.age)
        tracked = age < 10
        elapsed = (age + 1) * 0.02
        self.fresh = (packet.valid & valid)[:, None]
        if self.omit != "gate":
            self.fresh &= ~plane | consistent
            self.fresh &= ~tracked | ((measured - self.box).norm(dim=1, keepdim=True) < 0.15 + elapsed)
        angular = rotvec(multiply(quat, inverse(self.quat)))
        delta = torch.cat((measured - self.box, angular), 1) / elapsed
        updated = self.rate.lerp(delta.clamp(-4.0, 4.0), 0.3)
        self.rate = torch.where(tracked, torch.where(self.fresh, updated, self.rate), 0.0)
        self.age = torch.where(self.fresh, 0.0, (age + 1).clamp_max(10))
        # 无标记起步时用几何先验，禁止读取箱体初始真值。
        prior = self.p + rotate(self.r, self.prior)
        self.box = torch.where(self.fresh, measured, torch.where(tracked, self.box, prior))
        self.quat = torch.where(self.fresh, quat, torch.where(tracked, self.quat, self.r))
        self.history = torch.where(mask, 0.0, self.history.lerp(self.rate, 0.1))

    def observe(self, previous, nominal, qi, vi):
        ref_p, ref_r = torso(nominal[:, 1:40], self.offset)
        inv = inverse(self.r)
        v, w = self.rate.chunk(2, 1)
        box = self.box + v * self.age * 0.02
        return torch.cat(
            (
                self.packet.joints,
                self.packet.rates * 0.1,
                rotate(inverse(self.base), self.velocity),
                self.packet.gyro * 0.25,
                self.packet.down,
                previous,
                rotate(inv, box - self.p),
                rotvec(multiply(inv, self.quat)),
                rotate(inv, v),
                rotate(inv, w),
                nominal[:, 1 + qi],
                nominal[:, 40 + vi] * 0.1,
                rotate(inv, ref_p - self.p),
                rotvec(multiply(inv, ref_r)),
                self.history * 0.2,
                self.plane_valid.float(),
                self.fresh.float(),
                self.age / 10,
            ),
            1,
        )
