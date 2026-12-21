# Copyright (c) 2026-2027 zh
"""
内容：从零相位在原生 MuJoCo 中评估固定策略及两种工况切换。
用法：python -m pushmimic.g1.evaluate runs/g1grid runs/base0/latest.pt
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from mujoco.rollout import Rollout

from ..ppo import ActorCritic
from .dynamic import EXTRA, History
from .mocap import PROFILES, SENSOR_DIM, Estimator, Simulator
from .model import DT, SUB, Q, V, build
from .ramp import calibrate, quaternion, transform, vector


def pitch(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.arcsin(np.clip(2 * (w * y - x * z), -1.0, 1.0))


def force(mass, slope):
    angle = np.deg2rad(slope)
    return mass * 9.81 * (np.sin(angle) + 0.5 * np.cos(angle))


@torch.inference_mode()
def evaluate(
    folder,
    checkpoint,
    cases,
    output,
    threads=6,
    switches=False,
    save_states=False,
    augmented_start=False,
    profile="mild",
    sensor_seed=0,
    ramp=False,
    friction=False,
    event_frame=225,
):
    if not 1 <= event_frame < 450:
        raise ValueError("Invalid switch time")
    torch.set_num_threads(1)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    policy = ck.get("policy", ck)
    extra = policy["actor.0.weight"].shape[1] - 142
    if extra not in (0, EXTRA):
        raise ValueError("Unexpected actor width")
    net = ActorCritic(142 + extra, 220 + extra, 23)
    net.load_state_dict(ck.get("policy", ck))
    net.eval()
    nominal = torch.tensor(np.load(folder / "nominal.npy"), dtype=torch.float32)
    rows, frames, angles = [], [], []
    # 分批加载网格，限制原生模型占用的内存。
    for offset in range(0, len(cases), 16):
        stats, state, pitch_log = rollout(
            net,
            nominal,
            cases[offset : offset + 16],
            threads,
            switches,
            folder if augmented_start else None,
            profile,
            sensor_seed + offset,
            ramp,
            friction,
            event_frame,
            ck.get("history", "dual"),
        )
        rows.extend(stats)
        if save_states:
            frames.append(state)
            angles.append(pitch_log)
    if save_states:
        np.savez_compressed(
            output.with_suffix(".npz"),
            state=np.concatenate(frames, 1),
            cases=cases,
            pitch=np.concatenate(angles, 1),
        )
    with output.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    update = f", iteration={ck['iteration']}" if "iteration" in ck else ""
    print(f"Evaluation: {sum(r['success'] for r in rows)}/{len(cases)}{update}, path={output}")
    return rows


def rollout(
    net,
    nominal,
    cases,
    threads,
    switches,
    start_folder=None,
    profile="mild",
    sensor_seed=0,
    ramp=False,
    friction=False,
    event_frame=225,
    history_mode="dual",
):
    n = len(cases)
    # 在全物理状态中保留自由箱体和被动铰链；两种策略从相同基础帧开始。
    initial = nominal[0].double().numpy()
    states = np.tile(initial, (n, 1))
    if start_folder is not None:
        for i, (mass, slope) in enumerate(cases):
            with np.load(start_folder / f"m{mass}_s{slope}.npz") as file:
                states[i] = file["state"][0]
    previous = torch.zeros(n, 23)
    if switches or friction:
        assert cases == [(15, 15), (15, 15)]
    models = [build(m, s, mocap=True, ramp=ramp) for m, s in cases]
    history = History(history_mode) if net.actor[0].in_features > 142 else None
    angle = np.deg2rad([s for _, s in cases])
    if ramp:
        states = transform(states, -angle)
    model = models[0]
    lo, hi = model.jnt_range[model.actuator_trnid[:, 0]].T
    offset = torch.tensor(model.body("torso_link").pos, dtype=torch.float32).expand(n, 3)
    qi, vi = torch.tensor(Q), torch.tensor(V)
    pool = Rollout(nthread=threads)
    data = [mj.MjData(model) for _ in range(threads)]
    gravity = torch.tensor(np.stack([m.opt.gravity for m in models]), dtype=torch.float32)
    if ramp:
        vector(gravity.numpy(), angle)
    simulator = Simulator(profile, "cpu", sensor_seed)
    estimator = Estimator(offset)
    readings = np.empty((n, SENSOR_DIM), dtype=np.float32)
    alive = np.ones(n, bool)
    forbidden = np.zeros(n, bool)
    contacts = np.zeros(n)
    energy = np.zeros((n, 23))
    pitches, frames = [], [states.copy()]
    kp = model.actuator_gainprm[:, 0]
    kd = -model.actuator_biasprm[:, 2]
    fmin, fmax = model.actuator_forcerange.T
    if ramp:
        frames[0] = transform(states, angle)
    for k in range(450):
        if friction and k == event_frame:
            for m, mu in zip(models, (0.32, 0.68)):
                m.geom("crate").friction[0] = mu
        if switches and k == event_frame:
            models = [build(5, 15, mocap=True), build(15, 0, mocap=True)]
            gravity = torch.tensor(np.stack([m.opt.gravity for m in models]), dtype=torch.float32)
        for i, m in enumerate(models):
            d = data[0]
            mj.mj_setState(m, d, states[i], mj.mjtState.mjSTATE_FULLPHYSICS)
            mj.mj_fwdPosition(m, d)
            mj.mj_sensorPos(m, d)
            mj.mj_fwdVelocity(m, d)
            mj.mj_sensorVel(m, d)
            readings[i] = d.sensordata[-SENSOR_DIM:]
        if ramp:
            calibrate(readings, angle)
        reset = torch.full((n, 1), k == 0)
        estimator.update(simulator.sample(torch.from_numpy(readings), gravity, reset), reset)
        obs = estimator.observe(previous, nominal[k].expand(n, -1), qi, vi)
        if history:
            obs = history.update(obs, reset)
        previous = net.actor(obs)
        ctrl = np.clip(nominal[k + 1, qi + 1].numpy() + 0.25 * previous.numpy(), lo, hi)
        trajectory, sensors = pool.rollout(models, data, states, np.repeat(ctrl[:, None], SUB, 1))
        before = np.concatenate([states[:, None], trajectory[:, :-1]], 1)
        tau = np.clip(
            (ctrl[:, None] - before[:, :, 1 + Q]) * kp - before[:, :, 40 + V] * kd,
            fmin,
            fmax,
        )
        energy += (tau**2).sum(1) * DT / SUB
        states = trajectory[:, -1].copy()
        if ramp:
            quaternion(sensors[:, -1, 12:16], angle)
        pitches.append(pitch(sensors[:, -1, 12:16]))
        contacts += (sensors[:, :, 16:18] > 0).any(1).all(1)
        forbidden |= (sensors[:, :, 18:-SENSOR_DIM] > 0).any((1, 2))
        local = transform(states, angle) if ramp else states
        alive &= local[:, 3] > 0.43
        frames.append(local)
    states = frames[-1]
    frames = np.stack(frames)
    pitches = np.stack(pitches)
    rows = []
    for i, (mass, slope) in enumerate(cases):
        dist = states[i, 33] - frames[0, i, 33]
        err = np.linalg.norm(states[i, 33:36] - nominal[-1, 33:36].numpy())
        f = force(mass, slope)
        work = f * dist
        if switches:
            work = f * (frames[event_frame, i, 33] - frames[0, i, 33]) + force(*[(5, 15), (15, 0)][i]) * (
                states[i, 33] - frames[event_frame, i, 33]
            )
        if friction:
            mu = (0.32, 0.68)[i]
            new_force = f + mass * 9.81 * (mu - 0.5) * np.cos(angle[i])
            work = f * dist + (new_force - f) * (states[i, 33] - frames[event_frame, i, 33])
        rows.append(
            {
                "profile": profile,
                "sensor_seed": sensor_seed,
                "mass": mass,
                "slope": slope,
                "force": f,
                "distance": dist,
                "error": err,
                "success": int(err <= 0.1),
                "valid_success": int(err <= 0.1 and alive[i] and not forbidden[i]),
                "fallen": int(not alive[i]),
                "forbidden": int(forbidden[i]),
                "bimanual": contacts[i] / 450,
                "pitch": pitches[:, i].mean(),
                "first_pitch": pitches[:event_frame, i].mean(),
                "last_pitch": pitches[event_frame:, i].mean(),
                "arm_cost": energy[i, 13:].sum() / work if work > 0 else np.nan,
                "cost": energy[i].sum() / work if work > 0 else np.nan,
                "start": "nominal" if start_folder is None else "augmented",
                "event_frame": event_frame if switches or friction else 0,
                "switch": ["mass", "slope"][i]
                if switches
                else (["mu0.32", "mu0.68"][i] if friction else "none"),
                "ramp": int(ramp),
            }
        )
    return rows, frames, pitches


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--switches", action="store_true")
    selection.add_argument("--ramp", action="store_true")
    selection.add_argument("--friction", action="store_true")
    selection.add_argument("--case", type=int, nargs=2, metavar=("KG", "DEG"))
    p.add_argument("--require-success", action="store_true")
    p.add_argument("--augmented-start", action="store_true")
    p.add_argument("--save-states", action="store_true")
    p.add_argument("--threads", default=6, type=int)
    p.add_argument("--profile", choices=PROFILES, default="mild")
    p.add_argument("--sensor-seed", type=int, default=0)
    args = p.parse_args()
    grid = [(15, 15)] * 2 if args.switches or args.friction else list(product(range(5, 16), range(16)))
    if args.case:
        if tuple(args.case) not in grid:
            p.error("Expected a box mass of 5-15 kg and slope of 0-15 degrees.")
        grid = [tuple(args.case)]
    path = args.output or args.checkpoint.parent / ("switch.csv" if args.switches else "grid.csv")
    if args.output is None and (args.ramp or args.friction):
        path = path.with_name("ramp.csv" if args.ramp else "friction.csv")
    if args.case and args.output is None:
        path = path.with_name(f"m{args.case[0]}_s{args.case[1]}.csv")
    if args.augmented_start and args.output is None:
        path = path.with_name("augmented_" + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = evaluate(
        args.folder,
        args.checkpoint,
        grid,
        path,
        args.threads,
        args.switches,
        args.save_states,
        args.augmented_start,
        args.profile,
        args.sensor_seed,
        args.ramp,
        args.friction,
    )
    if args.require_success and not all(row["valid_success"] for row in rows):
        raise SystemExit("Evaluation failed: endpoint, fall or contact check.")
