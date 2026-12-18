# Copyright (c) 2026-2027 zh
"""内容：为独立浮动箱体分配逐环境惯性和重力，并重建 CUDA 图。"""

import torch
import warp as wp
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg

from .model import DT, SUB, build


def simulation(params, device, dynamic=False):
    torch.cuda.set_device(device)
    wp.init()
    wp.set_device(device)
    torch.cuda.synchronize()
    torch.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
    cfg = SimulationCfg(
        nconmax=96,
        njmax=384,
        mujoco=MujocoCfg(timestep=DT / SUB, iterations=12, ls_iterations=24),
    )
    sim = Simulation(num_envs=len(params), cfg=cfg, model=build(mocap=True), device=device)
    ratio = params[:, 0] / 10.0
    theta = torch.deg2rad(params[:, 1])
    gravity = -9.81 * torch.stack([theta.sin(), torch.zeros_like(theta), theta.cos()], dim=1)
    sim.wp_model.opt.gravity = wp.from_torch(gravity, dtype=wp.vec3)
    fields = (
        "body_mass",
        "body_inertia",
        "body_invweight0",
        "dof_invweight0",
        "body_subtreemass",
    )
    sim.expand_model_fields(fields + (("geom_friction",) if dynamic else ()))
    # 自由箱体与机器人运动树相互独立。几何固定时，惯量与质量成正比。
    sim.model.body_mass[:, -1] *= ratio
    sim.model.body_inertia[:, -1] *= ratio[:, None]
    sim.model.body_invweight0[:, -1] /= ratio[:, None]
    sim.model.dof_invweight0[:, -6:] /= ratio[:, None]
    sim.model.body_subtreemass[:, -1] *= ratio
    sim.model.body_subtreemass[:, 0] += params[:, 0] - 10.0
    sim.reset()
    return sim, gravity
