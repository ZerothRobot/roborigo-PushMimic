# Copyright (c) 2026-2027 zh
"""内容：论文第 II 节的采样轨迹优化组件，按控制节点扩展时域。"""
import mujoco as mj
import numpy as np
from scipy.interpolate import interp1d

from .motion import Motion, restore
from .scene import Physics


def cost(states, sensors, ref, features, control, pitch):
    # 在坡面系中比较两侧末端、落脚点、躯干前倾和箱体轨迹。
    box = states[..., 29:32]
    hands = sensors[..., :6].reshape(*box.shape[:2], 2, 3) - box[..., None, :]
    desired = features[:, :6].reshape(-1, 2, 3) - ref[:, None, 29:32]
    feet = np.abs(sensors[..., 6:12]-features[:, 6:12])
    excess = np.maximum(feet-np.tile([.04, .015, .01], 2), 0)
    w, x, y, z = sensors[..., 12:16].transpose(2, 0, 1)
    lean = np.arcsin(np.clip(2*(w*y-z*x), -1, 1))
    loss = (400*np.sum((box-ref[:, 29:32])**2, axis=-1)
            + 120*np.mean((hands-desired)**2, axis=(-1, -2))
            + 200*np.sum(excess**2, axis=-1)
            + 3*(lean-pitch)**2
            + 100*(states[..., 3]-ref[:, 3])**2
            + np.mean((states[..., 8:29]-ref[:, 8:29])**2, axis=-1)
            + 10*sensors[..., 18:].any(axis=-1)
            + .1*(sensors[..., 16:18] == 0).sum(axis=-1))
    smooth = np.diff(control, axis=1, prepend=control[:, :1])
    return loss.mean(axis=1) + np.mean(smooth**2, axis=(1, 2))


def optimize(model, nominal, mass, slope, cfg, seed=0):
    """返回候选物理轨迹，使用前还需独立检查任务完成情况。"""
    n, elite = cfg["samples"], cfg["elite"]
    if not 1 < elite < n or cfg["iterations"] < 1 or cfg["knot_stride"] < 1:
        raise ValueError("Invalid CEM configuration")
    rng = np.random.default_rng(seed)
    physics = Physics(model)
    ref = nominal.state
    data = mj.MjData(model)
    features = []
    for frame in ref[1:]:
        restore(model, data, frame)
        features.append(data.sensordata.copy())
    features = np.asarray(features)
    knots = np.unique(np.r_[np.arange(0, len(ref)-1, cfg["knot_stride"]), len(ref)-1])
    mean = ref[knots, 8:29].copy()
    limits = model.jnt_range[1:22]
    pitch = np.deg2rad(slope)*(1+.1*(mass-nominal.mass))
    for i, end in enumerate(knots[1:], 2):
        sigma = np.full_like(mean[:i], cfg["sigma"])
        for _ in range(cfg["iterations"]):
            samples = rng.normal(mean[:i], sigma, (n, i, 21))
            samples[0] = mean[:i]
            samples[:, 0] = mean[0]
            samples = np.clip(samples, *limits.T)
            ctrl = interp1d(knots[:i], samples, axis=1)(np.arange(1, end+1))
            states, sensors = physics.run(model, ref[:1], ctrl)
            scores = cost(states, sensors, ref[1:end+1], features[:end], ctrl, pitch)
            if np.isfinite(scores).sum() < elite:
                raise RuntimeError("Insufficient valid rollouts")
            ids = np.argsort(scores)[:elite]
            mean[:i] = samples[ids].mean(axis=0)
            sigma = np.maximum(samples[ids].std(axis=0), .002)
        mean[:i] = samples[ids[0]]
    return Motion(np.vstack((ref[0], states[ids[0]])), mass, slope)
