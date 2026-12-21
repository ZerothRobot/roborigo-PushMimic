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
from .model import DT, SUB, Q, V, build
from .onboard import Onboard
from .student import ACTOR_DIM, CRITIC_DIM, Student
from .vision import SENSOR_DIM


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
    friction=False,
    event_frame=225,
):
    if not 1 <= event_frame < 450:
        raise ValueError("Invalid switch time")
    torch.set_num_threads(1)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = ActorCritic(ACTOR_DIM, CRITIC_DIM, 23)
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
            friction,
            event_frame,
            ck.get("omit", "none"),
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
    net, nominal, cases, threads, switches, start_folder=None, friction=False, event_frame=225, omit="none"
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
    models = [build(m, s, onboard=True) for m, s in cases]
    model = models[0]
    lo, hi = model.jnt_range[model.actuator_trnid[:, 0]].T
    ctrl = np.tile(nominal[0, 1 + Q].numpy(), (n, 1))
    qi, vi = torch.tensor(Q), torch.tensor(V)
    pool = Rollout(nthread=threads)
    data = [mj.MjData(model) for _ in range(threads)]
    sensor = Onboard(model, n, "cpu", shared_noise=True)
    student = Student(torch.tensor(model.body("torso_link").pos, dtype=torch.float32).expand(n, 3), omit)
    gravity = torch.tensor(np.stack([m.opt.gravity for m in models]), dtype=torch.float32)
    planes = np.zeros(n)
    reset = torch.ones(n, dtype=torch.bool)
    readings = np.empty((n, SENSOR_DIM), dtype=np.float32)
    pos = np.empty((n, model.nbody, 3), dtype=np.float32)
    quat = np.empty((n, model.nbody, 4), dtype=np.float32)
    detected = np.zeros(n)
    alive = np.ones(n, bool)
    forbidden = np.zeros(n, bool)
    contacts = np.zeros(n)
    energy = np.zeros((n, 23))
    pitches, frames = [], [states.copy()]
    kp = model.actuator_gainprm[:, 0]
    kd = -model.actuator_biasprm[:, 2]
    fmin, fmax = model.actuator_forcerange.T
    for k in range(450):
        if friction and k == event_frame:
            for model_i, mu in zip(models, (0.32, 0.68)):
                model_i.geom("crate").friction[0] = mu
        if switches and k == event_frame:
            models = [build(5, 15, onboard=True), build(15, 0, onboard=True)]
            gravity = torch.tensor(np.stack([m.opt.gravity for m in models]), dtype=torch.float32)
        for i, m in enumerate(models):
            d = data[0]
            mj.mj_setState(m, d, states[i], mj.mjtState.mjSTATE_FULLPHYSICS)
            d.ctrl[:] = ctrl[i]
            d.qacc_warmstart[:] = 0
            mj.mj_forward(m, d)
            readings[i], pos[i], quat[i] = d.sensordata[-SENSOR_DIM:], d.xpos, d.xquat
        packet = sensor.sample(
            torch.from_numpy(readings), torch.from_numpy(pos), torch.from_numpy(quat), gravity, reset
        )
        student.update(packet, reset)
        reset.zero_()
        detected += student.fresh[:, 0].numpy()
        planes += student.plane_valid[:, 0].numpy()
        obs = student.observe(previous, nominal[k].expand(n, -1), qi, vi)
        previous = net.actor(obs)
        ctrl = np.clip(nominal[k + 1, qi + 1].numpy() + 0.25 * previous.numpy(), lo, hi)
        trajectory, sensors = pool.rollout(models, data, states, np.repeat(ctrl[:, None], SUB, 1))
        before = np.concatenate([states[:, None], trajectory[:, :-1]], 1)
        tau = np.clip((ctrl[:, None] - before[:, :, 1 + Q]) * kp - before[:, :, 40 + V] * kd, fmin, fmax)
        energy += (tau**2).sum(1) * DT / SUB
        states = trajectory[:, -1].copy()
        pitches.append(pitch(sensors[:, -1, 12:16]))
        contacts += (sensors[:, :, 16:18] > 0).any(1).all(1)
        forbidden |= (sensors[:, :, 18:-SENSOR_DIM] > 0).any((1, 2))
        alive &= states[:, 3] > 0.43
        frames.append(states)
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
            delta = ((0.32, 0.68)[i] - 0.5) * mass * 9.81 * np.cos(np.deg2rad(slope))
            work += delta * (states[i, 33] - frames[event_frame, i, 33])
        rows.append(
            {
                "vision_valid": detected[i] / 450,
                "plane_valid": planes[i] / 450,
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
            }
        )
    return rows, frames, pitches


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--friction", action="store_true")
    selection.add_argument("--switches", action="store_true")
    selection.add_argument("--case", type=int, nargs=2, metavar=("KG", "DEG"))
    p.add_argument("--require-success", action="store_true")
    p.add_argument("--augmented-start", action="store_true")
    p.add_argument("--save-states", action="store_true")
    p.add_argument("--threads", default=6, type=int)
    args = p.parse_args()
    grid = [(15, 15)] * 2 if args.switches or args.friction else list(product(range(5, 16), range(16)))
    if args.case:
        if tuple(args.case) not in grid:
            p.error("Expected a box mass of 5-15 kg and slope of 0-15 degrees.")
        grid = [tuple(args.case)]
    path = args.output or args.checkpoint.parent / ("switch.csv" if args.switches else "grid.csv")
    if args.friction and args.output is None:
        path = path.with_name("friction.csv")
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
        args.friction,
    )
    if args.require_success and not all(row["valid_success"] for row in rows):
        raise SystemExit("Evaluation failed: endpoint, fall or contact check.")
