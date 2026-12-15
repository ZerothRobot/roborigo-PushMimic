# Copyright (c) 2026-2027 zh
"""
内容：
    在 mjlab 并行环境中检查双臂接触与一个控制周期的积分。
用法：
    python -m pushmimic.sim --device cuda:0 --num-envs 2
"""
import argparse

import torch
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from .motion import contact_fixture
from .scene import DT, NQ, SUB, scene


def make_simulation(mass, slope, device, num_envs):
    if num_envs < 1:
        raise ValueError("Expected at least one environment")
    model = scene(mass, slope)
    cfg = SimulationCfg(
        nconmax=128,
        njmax=512,
        mujoco=MujocoCfg(timestep=DT / SUB, gravity=tuple(model.opt.gravity)),
    )
    return Simulation(num_envs=num_envs, cfg=cfg, model=model, device=device)


def check(sim):
    sim.reset()
    frame = contact_fixture(sim.mj_model).state[0]
    q = torch.as_tensor(frame[1:NQ+1], device=sim.device, dtype=torch.float32)
    sim.data.qpos[:] = q
    sim.data.qvel[:] = 0.
    sim.data.ctrl[:] = q[7:28]
    sim.forward()
    contacts = sim.data.sensordata[:, 16:]
    if not (contacts[:, :2] > 0).all() or contacts[:, 2:].any():
        raise RuntimeError(f"Unexpected initial box contacts: {contacts}")
    for _ in range(SUB):
        sim.step()
    if not torch.isfinite(sim.data.qpos[:]).all() or not torch.isfinite(sim.data.qvel[:]).all():
        raise RuntimeError("Non-finite state")
    torch.testing.assert_close(sim.data.time[:], torch.full_like(sim.data.time[:], DT))
    print(f"Simulation OK: device={sim.device}, worlds={sim.num_envs}, dt={DT}s, initial_contacts=both")


def main():
    parser = argparse.ArgumentParser(description="Check the PushMimic scene with mjlab")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=2)
    parser.add_argument("--mass", type=float, default=.5)
    parser.add_argument("--slope", type=float, default=0.)
    args = parser.parse_args()
    check(make_simulation(args.mass, args.slope, args.device, args.num_envs))


if __name__ == "__main__":
    main()
