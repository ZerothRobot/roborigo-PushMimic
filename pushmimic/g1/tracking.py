# Copyright (c) 2026-2027 zh
"""内容：G1 非对称观测和论文表 III 的跟踪与正则项。"""

import torch


def inverse(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def multiply(a, b):
    u, v = a[..., 1:], b[..., 1:]
    return torch.cat(
        (
            a[..., :1] * b[..., :1] - (u * v).sum(-1, True),
            a[..., :1] * v + b[..., :1] * u + torch.linalg.cross(u, v),
        ),
        -1,
    )


def rotate(q, x):
    u = q[..., 1:]
    return x + 2 * torch.linalg.cross(u, torch.linalg.cross(u, x) + q[..., :1] * x)


def error(a, b):
    return 2 * torch.acos((a * b).sum(-1).abs().clamp(max=1))


def rotvec(q):
    v = q[..., 1:] * torch.where(q[..., :1] < 0, -1.0, 1.0)
    norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return v * (2 * torch.atan2(norm, q[..., :1].abs()) / norm)


def torso(q, offset):
    half = q[:, 19:20] / 2
    zero = torch.zeros_like(half)
    yaw = torch.cat((half.cos(), zero, zero, half.sin()), 1)
    return q[:, :3] + rotate(q[:, 3:7], offset), multiply(q[:, 3:7], yaw)


def observe(q, v, prev, nominal, gravity, offset, qi, vi):
    p, r = torso(q, offset)
    rp, rr = torso(nominal[:, 1:40], offset)
    base, inv = inverse(q[:, 3:7]), inverse(r)
    return torch.cat(
        (
            q[:, qi],
            v[:, vi] * 0.1,
            rotate(base, v[:, :3]),
            v[:, 3:6] * 0.25,
            rotate(base, gravity / 9.81),
            prev,
            rotate(inv, q[:, 32:35] - p),
            rotvec(multiply(inv, q[:, 35:39])),
            rotate(inv, v[:, 31:34]),
            rotate(inv, rotate(q[:, 35:39], v[:, 34:37])),
            nominal[:, 1 + qi],
            nominal[:, 40 + vi] * 0.1,
            rotate(inv, rp - p),
            rotvec(multiply(inv, rr)),
        ),
        1,
    )


def relative(x, quat, vel, torso_id):
    pos = x[:, torso_id : torso_id + 1]
    inv = inverse(quat[:, torso_id : torso_id + 1])
    return torch.cat(
        (
            rotate(inv, x - pos),
            multiply(inv, quat),
            rotate(inv, vel[..., :3] - vel[:, torso_id : torso_id + 1, :3]),
            rotate(inv, vel[..., 3:] - vel[:, torso_id : torso_id + 1, 3:]),
        ),
        -1,
    )


def squared(x):
    return x.square().sum(-1)


def reward(env, action, ctrl, target, forbidden):
    d = env.sim.data
    q, v = d.qpos[:], d.qvel[:]
    p, r = torso(q, env.offset)
    rp, rr = torso(target[:, 1:40], env.offset)
    rel = relative(d.xpos[:], d.xquat[:], d.cvel[:], env.torso_id)[:, 1:-1]
    ref = env.links[env.ids, env.k]
    diff = rel - ref
    box_err = squared(q[:, 32:35] - target[:, 33:36])
    box_angle = error(q[:, 35:39], target[:, 36:40])
    tracking = (
        1.5 * (torch.exp(-squared(p - rp) / 0.2**2) + torch.exp(-((error(r, rr) / 0.22) ** 2)))
        + 2
        * (
            torch.exp(-squared(diff[..., :3]).mean(1) / 0.18**2)
            + torch.exp(-(error(rel[..., 3:7], ref[..., 3:7]) / 0.22).square().mean(1))
        )
        + torch.exp(-squared(diff[..., 7:10]).mean(1) / 1.8**2)
        + torch.exp(-squared(diff[..., 10:13]).mean(1) / 0.7**2)
        + 2 * torch.exp(-box_err / 0.12**2)
        + torch.exp(-((box_angle / 0.12) ** 2))
        + 0.5
        * (
            torch.exp(-squared(v[:, 31:34] - target[:, 71:74]) / 0.35**2)
            + torch.exp(-squared(v[:, 34:37] - target[:, 74:77]) / 0.9**2)
        )
    )
    joints = q[:, env.qi]
    violation = (joints - env.high).relu() + (env.low - joints).relu()
    torque = (ctrl - joints) * env.kp - v[:, env.vi] * env.kd
    excess = (torque[:, env.ankles].abs() - 50).relu() / env.kp[env.ankles]
    # 正则项使用弧度制关节残差，避免将无量纲网络输出直接作为角度。
    reg = (
        0.3 * squared((action - env.prev) * 0.25)
        + 0.1 * squared((action - 2 * env.prev + env.prev2) * 0.25)
        + 10 * violation.sum(1)
        + 10 * excess.sum(1)
        + 5 * squared(ctrl[:, [5, 11]])
        + 0.1 * forbidden.float()
    )
    tilt = rotate(multiply(inverse(rr), r), env.up)[:, 2]
    fail = (
        forbidden
        | ((p[:, 2] - rp[:, 2]).abs() > 0.22)
        | (tilt < 0.78)
        | (box_err > 0.35**2)
        | (box_angle > 0.55)
        | (q[:, 2] < 0.43)
    )
    return (tracking - reg) * 0.02, fail
