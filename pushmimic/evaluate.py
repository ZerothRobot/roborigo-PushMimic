# Copyright (c) 2026-2027 zh
"""内容：使用统一的基础箱体终点对比基线和蒸馏策略。"""
import numpy as np


def evaluate(env, policy):
    obs, _ = env.reset()
    start = env.data.qpos[28:31].copy()
    goal = env.nominal.state[-1, 29:32]
    tolerance = env.cfg["success_m"]
    if goal[0]-start[0] <= tolerance:
        raise ValueError("Target distance must exceed tolerance")
    contacts = []
    while not env.done:
        (obs, _), _, _, info = env.step(policy(obs))
        contacts.append(info["hands"].all())
    final = env.data.qpos[28:31]
    error = np.linalg.norm(final-goal)
    return dict(distance_m=float(final[0]-start[0]), error_m=float(error),
                bimanual_ratio=float(np.mean(contacts)), failed=info["failed"],
                success=bool(not info["failed"] and error <= tolerance and any(contacts)))
