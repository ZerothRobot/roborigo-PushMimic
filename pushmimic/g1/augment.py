# Copyright (c) 2026-2027 zh
"""
内容：为 G1 推箱网格生成物理仿真轨迹和控制序列。
用法：python -m pushmimic.g1.augment runs/g1 --workers 12
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np

from .model import Q, build
from .reference import features, nominal
from ..scene import Physics


def score(s, f, ref, desired, pitch, ctrl):
    box = s[..., 33:36]
    hand = f[..., :6].reshape(*box.shape[:2], 2, 3)-box[..., None, :]
    target = desired[:, :6].reshape(-1, 2, 3)-ref[:, None, 33:36]
    foot = np.maximum(abs(f[..., 6:12]-desired[:, 6:12])-np.tile([.04,.025,.008], 2), 0)
    w,x,y,z = f[..., 12:16].transpose(2, 0, 1)
    lean = np.arcsin(np.clip(2*(w*y-x*z), -1, 1))
    roll = np.arctan2(2*(w*x+y*z), 1-2*(x*x+y*y))
    loss = (15*np.sum((hand-target)**2, axis=(2,3)) + 240*np.sum(foot**2, axis=2)
            + 40*np.sum((box-ref[:, 33:36])**2, axis=2) + 80*np.sum(s[..., 37:40]**2, axis=2)
            + 5*np.sum((s[..., 1:4]-ref[:, 1:4])**2, axis=2) + .02*(1-(s[..., 4:8]*ref[:, 4:8]).sum(2)**2)
            + 20*(lean-pitch)**2 + 5*roll**2 + 10*f[..., 18:].any(2)
            + .08*((s[..., Q+1]-ref[:, Q+1])**2).sum(2)
            + .1*(f[..., 16:18] == 0).sum(2) + (box[..., 2]>.51))
    # 有限前瞻的末端速度代价抑制下一段跨步时的失稳。
    return (loss.mean(1) + 120*np.sum(foot[:, -1]**2,1)  + 60*np.sum((s[:, -1, 1:4]-ref[-1, 1:4])**2, 1)
            + 80*np.sum((box[:, -1]-ref[-1, 33:36])**2, 1)
            + .7*np.sum((s[:, -1, 40:43]-ref[-1, 40:43])**2, 1)
            + .05*np.sum(s[:, -1, 43:46]**2, 1) + .1*np.mean(np.diff(ctrl, axis=1)**2, (1,2)))


def solve(job):
    args, mass, slope = job
    ref = np.load(args.folder/"nominal.npy")
    model = build(mass, slope)
    prior = nominal(mass=mass, slope=slope)
    prior[:, 1] += ref[0,33]-prior[0,33]
    prior[:, 33:40] = ref[:, 33:40]
    feat = features(model, prior)
    physics = Physics(model, threads=1)
    rng = np.random.default_rng(100*mass+slope)
    n, stride = args.samples, 5
    bounds = model.jnt_range[model.actuator_trnid[:,0]]
    pitch = .32 + np.deg2rad(slope)*(1+.1*(mass-10))
    path, controls, contacts = [prior[:1]], [], []
    offset = np.zeros((3, 23))
    for k in range(0, len(ref)-1, stride):
        stop = min(len(ref), k+1+3*stride)
        goal = prior[k+1:stop]
        t = np.arange(len(goal))/stride
        j = t.astype(int)
        f = (t-j)[None, :, None]
        mean = offset.copy()
        sigma = np.full_like(mean, args.sigma)
        best = np.inf
        for _ in range(args.iterations):
            draws = rng.normal(mean, sigma, (n, 3, 23))
            draws[0] = mean
            draws[1] = 0
            delta = (1-f)*draws[:, j] + f*draws[:, np.minimum(j+1, 2)]
            ctrl = np.clip(goal[None, :, Q+1]+delta, *bounds.T)
            states, sensors = physics.run(model, path[-1][-1:], ctrl)
            costs = score(states, sensors, goal, feat[k+1:stop], pitch, ctrl)
            ids = np.argsort(costs)[:max(2, n//8)]
            mean = draws[ids].mean(0)
            sigma = np.maximum(draws[ids].std(0), .01)
            i = ids[0]
            if costs[i]<best:
                best = costs[i]
                segment = states[i,:stride].copy(), ctrl[i,:stride].copy(), sensors[i,:stride,16:].copy()
                offset = draws[i,[1,2,2]]*.65
        path.append(segment[0])
        controls.append(segment[1])
        contacts.append(segment[2])
        if path[-1][-1,3] < .45:
            break
    s, c = np.concatenate(path), np.concatenate(contacts)
    result = dict(mass=mass, slope=slope, frames=len(s), distance=s[-1,33]-ref[0,33],
                  error=np.linalg.norm(s[-1,33:36]-ref[-1,33:36]), height=s[:,3].min(),
                  contact=float((c[:,:2]>0).all(1).mean()), forbidden=bool(c[:,2:].any()))
    name = args.folder/f"m{mass}_s{slope}.npz"
    np.savez_compressed(name, state=s, ctrl=np.concatenate(controls), contacts=c, meta=json.dumps(result))
    print(json.dumps(result), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--sigma", type=float, default=.075)
    p.add_argument("--masses", type=int, nargs="+", default=list(range(5,16)))
    p.add_argument("--slopes", type=int, nargs="+", default=list(range(16)))
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if not (args.folder/"nominal.npy").exists():
        np.save(args.folder/"nominal.npy", nominal())
    jobs = [(args,m,s) for s,m in product(args.slopes, args.masses)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(solve, jobs))


if __name__ == "__main__":
    main()
