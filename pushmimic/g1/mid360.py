# Copyright (c) 2026-2027 zh
"""
内容：离线融合雷达扫描与运动学位姿，核对机载学生观测。
用法：python -m pushmimic.g1.mid360 input.npz output.npz
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def register(previous, current):
    if min(len(previous), len(current)) < 80:
        return None
    tree = cKDTree(previous)
    shift = np.zeros(3)
    for _ in range(6):
        distance, ids = tree.query(current + shift)
        keep = distance < 0.12
        if keep.mean() < 0.4 or keep.sum() < 80:
            return None
        matched = previous[ids[keep]]
        shift = np.median(matched - current[keep], axis=0)
    residual = np.linalg.norm(matched - current[keep] - shift, axis=1)
    if np.linalg.norm(shift) > 0.06 or np.median(residual) > 0.05:
        return None
    if np.linalg.eigvalsh(np.cov(matched.T))[0] < 0.01:
        return None
    return shift


def fuse(data):
    t, kin, idx, ext, scans = (data[key] for key in ("time", "kin", "index", "extrinsic", "scans"))
    n, m = len(t), len(idx)
    if n < 2 or t.shape != (n,) or not np.allclose(np.diff(t), 0.02, atol=0.002):
        raise ValueError("Expected synchronized 50 Hz control frames")
    if (
        not m
        or idx.dtype.kind not in "iu"
        or idx.shape != (m,)
        or idx[0] < 0
        or idx[-1] >= n
        or np.any(idx[1:] <= idx[:-1])
    ):
        raise ValueError("Invalid scan indices")
    if scans.ndim != 3 or scans.shape[0] != m or scans.shape[-1] != 3 or ext.shape != (m, 4, 4):
        raise ValueError("Invalid scan or extrinsic dimensions")
    r = ext[:, :3, :3]
    if (
        not np.allclose(r.transpose(0, 2, 1) @ r, np.eye(3), atol=1e-4)
        or not np.allclose(np.linalg.det(r), 1, atol=1e-4)
        or not np.isfinite(ext).all()
        or not np.allclose(ext[:, 3], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid lidar extrinsics")
    if (
        kin.shape != (n, 7)
        or not np.isfinite(kin).all()
        or not np.allclose(np.linalg.norm(kin[:, 3:], axis=1), 1, atol=1e-3)
    ):
        raise ValueError("Invalid kinematic pose")
    rot = Rotation.from_quat(kin[:, [4, 5, 6, 3]]).as_matrix()
    previous = None
    correction = np.zeros((n, 3))
    accepted = np.zeros(n, bool)
    for j, i in enumerate(idx):
        p = scans[j]
        p = p[np.isfinite(p).all(1) & (np.linalg.norm(p, axis=1) > 0.6)]
        p = p @ r[j].T + ext[j, :3, 3]
        # 排除近身回波及推箱方向的动态物体。
        p = p[(np.linalg.norm(p, axis=1) > 0.8) & ~((p[:, 0] > 0) & (p[:, 0] < 2.2) & (abs(p[:, 1]) < 0.9))]
        cloud = p[:: max(1, len(p) // 5000)] @ rot[i].T + kin[i, :3]
        if previous is not None and i - idx[j - 1] <= 10:
            shift = register(previous, cloud)
            if shift is not None:
                correction[i] = 0.5 * shift
                accepted[i] = True
        previous = cloud
    pose = kin.astype(float)
    pose[:, :3] += correction.cumsum(0)
    return {"base_pose": pose[np.maximum(np.arange(n) - 1, 0)], "accepted": accepted}


def compare(data, pose):
    import torch

    from .model import Q, V, build
    from .student import Packet, Student

    student = Student(torch.tensor(build().body("torso_link").pos, dtype=torch.float32)[None])
    fields = {
        key: torch.as_tensor(
            pose if key == "base_pose" else data[key], dtype=torch.bool if key == "valid" else torch.float32
        )
        for key in Packet._fields
    }
    prev, ref = (torch.tensor(data[k], dtype=torch.float32) for k in ("previous", "reference"))
    rows = []
    for i in range(len(pose)):
        student.update(Packet(*(x[i : i + 1] for x in fields.values())), torch.tensor([i == 0]))
        rows.append(student.observe(prev[i : i + 1], ref[i : i + 1], torch.tensor(Q), torch.tensor(V)))
    obs = torch.cat(rows).numpy()
    actual = data["recorded"]
    if obs.shape != actual.shape or not np.isfinite(obs).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid observations")
    return {"reconstructed": obs, "max_abs": np.abs(obs - actual).max(0)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        result = fuse(data)
        if "recorded" in data:
            result.update(compare(data, result["base_pose"]))
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **result)
        print(f"Accepted scans: {result['accepted'].sum()}/{len(data['index'])}")
