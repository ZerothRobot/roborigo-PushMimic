# Copyright (c) 2026-2027 zh
"""
内容：生成基础参考，按工况并行优化并记录独立的可行性指标。
用法：python -m pushmimic.generate runs/grid
"""

import argparse
import json
import tomllib
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from .gait import nominal_motion
from .motion import Motion, restore
from .sbto import cost
from .scene import Physics, scene


def solve(job):
    folder, mass, slope, cfg, seed = job
    nominal = Motion.load(folder / "nominal.npz")
    ref = nominal.state
    m = scene(mass, slope)
    d = mj.MjData(m)
    engine = Physics(m, threads=2)
    rng = np.random.default_rng(seed)
    features = []
    for frame in ref:
        restore(m, d, frame)
        features.append(d.sensordata.copy())
    features = np.stack(features)
    n, stride = cfg["samples"], cfg["knot_stride"]
    pitch = np.deg2rad(slope) * (1 + 0.1 * (mass - nominal.mass))
    path, controls, contacts = [ref[:1]], [], []
    bias = np.zeros(21)
    for k in range(0, len(ref) - 1, stride):
        end = min(k + stride * 3, len(ref) - 1)
        target = ref[k + 1 : end + 1]
        h = len(target)
        mean = np.tile(bias, (3, 1))
        sigma = np.full_like(mean, cfg["sigma"])
        t = np.arange(h) / stride
        j = t.astype(int)
        f = (t - j)[None, :, None]
        for _ in range(cfg["iterations"]):
            noise = rng.normal(mean, sigma, (n, 3, 21))
            noise[0] = mean
            noise[1] = 0
            delta = (1 - f) * noise[:, j] + f * noise[:, np.minimum(j + 1, 2)]
            ctrl = np.clip(target[None, :, 8:29] + delta, *m.jnt_range[1:22].T)
            states, sensors = engine.run(m, path[-1][-1:], ctrl)
            scores = cost(states, sensors, target, features[k + 1 : end + 1], ctrl, pitch)
            # 前瞻终点抑制基座漂移及失稳，避免只优化首段的短期接触。
            scores += 180 * np.sum((states[:, -1, 1:4] - target[-1, 1:4]) ** 2, axis=1)
            scores += 20 * np.sum(states[:, -1, 5:8] ** 2, axis=1)
            scores += 0.7 * np.sum((states[:, -1, 36:39] - target[-1, 36:39]) ** 2, axis=1)
            elite = np.argsort(scores)[: cfg["elite"]]
            mean = noise[elite].mean(0)
            sigma = np.maximum(noise[elite].std(0), 0.008)
        best = elite[0]
        path.append(states[best, :stride].copy())
        contacts.append(sensors[best, :stride, 16:].copy())
        controls.append(ctrl[best, :stride].copy())
        bias = mean[1] * 0.7
    states = np.concatenate(path)
    contacts = np.concatenate(contacts)
    result = Motion(states, mass, slope)
    name = f"m{mass:g}_s{slope:g}"
    result.save(folder / f"{name}.npz")
    np.save(folder / f"{name}_ctrl.npy", np.concatenate(controls))
    metrics = dict(
        mass=mass,
        slope=slope,
        distance=states[-1, 29] - states[0, 29],
        error=np.linalg.norm(states[-1, 29:32] - ref[-1, 29:32]),
        height=states[:, 3].min(),
        contact=float((contacts[:, :2] > 0).all(1).mean()),
        forbidden=bool(contacts[:, 2:].any()),
    )
    print(name, json.dumps(metrics), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/roborigo.toml"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    cfg = tomllib.loads(args.config.read_text())
    args.folder.mkdir(parents=True, exist_ok=False)
    nominal = Motion.load(args.input) if args.input else nominal_motion(args.steps)
    nominal.save(args.folder / "nominal.npz")
    (args.folder / "config.toml").write_text(args.config.read_text())
    grid = product(cfg["grid"]["masses"], cfg["grid"]["slopes"])
    jobs = [(args.folder, m, s, cfg["sbto"], i) for i, (m, s) in enumerate(grid)]
    with ProcessPoolExecutor(args.workers) as pool:
        metrics = list(pool.map(solve, jobs))
    (args.folder / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
