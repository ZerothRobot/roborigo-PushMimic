# Copyright (c) 2026-2027 zh
"""内容：由机载深度点拟合朝向箱内的法向与截距。"""

import torch
from torch.nn.functional import normalize


def fit_plane(points):
    """以 x = a y + b z + c 进行拟合，返回单位法向、法向距离和可用位。"""
    points = points.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    keep = ((points[..., 0] > 0.15) & (points[..., 0] < 2.0)).unsqueeze(-1)
    count = keep.sum(1).clamp_min(1)
    center = (points * keep).sum(1) / count
    delta = (points - center[:, None]) * keep
    x, y, z = delta.unbind(-1)
    yy, yz, zz = (y*y).sum(1), (y*z).sum(1), (z*z).sum(1)
    xy, xz = (x*y).sum(1), (x*z).sum(1)
    det = yy * zz - yz.square()
    normal = normalize(torch.stack((det, yz*xz - zz*xy, yz*xy - yy*xz), -1), dim=1)
    distance = (normal * center).sum(1, True)
    mse = (delta * normal[:, None]).sum(-1).square().sum(1, True) / count
    valid = (count >= 6) & (det[:, None] > 1e-5) & (mse < 0.005**2) & (normal[:, :1] > 0.35)
    return normal, distance, valid
