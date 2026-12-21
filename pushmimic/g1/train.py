# Copyright (c) 2026-2027 zh
"""
内容：按推箱工况训练 G1 非对称 PPO，保存本地策略和优化器。
用法：python -m pushmimic.g1.train runs/g1grid runs/base --mode baseline --device cuda:1
"""

import argparse
import hashlib
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from ..ppo import ActorCritic, gae, losses
from .env import GridEnv
from .student import ACTOR_DIM, CRITIC_DIM
from .teacher import Teacher


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    cases = list(product(range(5, 16), range(16)))
    if args.cases:
        cases = [tuple(pair) for pair in json.loads(args.cases.read_text())]
    if not cases or len(cases) > args.worlds:
        raise ValueError("At least one world per condition is required")
    if args.dynamic and (args.mode != "distill" or args.cases or not args.teacher):
        raise ValueError("Dynamic student requires full grid and teacher")
    if args.conditions and (not args.dynamic or not args.initial):
        raise ValueError("Paired experiments require dynamic schedule and initial student")
    env = GridEnv(
        args.data,
        cases,
        args.mode,
        args.worlds,
        args.device,
        args.nominal_reset,
        args.seed,
        args.dynamic,
        args.conditions == "fixed",
        args.omit,
    )
    net = ActorCritic(ACTOR_DIM, CRITIC_DIM, 23).to(args.device)
    torch.nn.init.orthogonal_(net.actor[-1].weight, 0.01)
    torch.nn.init.zeros_(net.actor[-1].bias)
    # 教师网络宽度不同，隔离其构造对学生动作采样随机数的影响。
    if args.conditions:
        with torch.random.fork_rng(devices=[]):
            teacher = Teacher(args.teacher, env, args.seed)
    else:
        teacher = Teacher(args.teacher, env, args.seed) if args.teacher else None
    if args.dynamic and not args.conditions and teacher.history is None:
        raise ValueError("Dynamic teacher required")
    teacher_hash = hashlib.sha256(args.teacher.read_bytes()).hexdigest() if teacher else None
    if teacher and not args.initial and not args.resume:
        teacher.initialize(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0003, eps=1e-5, fused=True)
    start = 0
    if args.initial and not args.resume:
        source = torch.load(args.initial, map_location=args.device, weights_only=True)
        if source["cases"] != cases or source["mode"] != args.mode:
            raise ValueError("Source policy and experiment do not match")
        net.load_state_dict(source["policy"])
        if not args.dynamic:
            with torch.no_grad():
                net.log_std.fill_(float(np.log(0.12)))
    if args.resume:
        ck = torch.load(args.output / "latest.pt", map_location=args.device, weights_only=True)
        if (
            ck.get("teacher_hash") != teacher_hash
            or ck.get("conditions") != args.conditions
            or ck.get("omit", "none") != args.omit
            or ck.get("dynamic", False) != args.dynamic
            or ck["mode"] != args.mode
            or ck["cases"] != cases
            or ck["seed"] != args.seed
            or ck.get("nominal_reset", 0.0) != args.nominal_reset
        ):
            raise ValueError("Checkpoint mismatch")
        net.load_state_dict(ck["policy"])
        optimizer.load_state_dict(ck["optimizer"])
        start = ck["iteration"]
    args.output.mkdir(parents=True, exist_ok=args.resume)
    (args.output / "args.json").write_text(json.dumps(vars(args), default=str, indent=2))
    clock = time.monotonic()
    print(f"Start: {args.mode}, {len(cases)} conditions, {args.worlds} worlds", flush=True)
    for it in range(start + 1, args.iterations + 1):
        if args.dynamic:
            env.dynamic.progress = it / args.iterations
        rows = []
        with torch.no_grad():
            for _ in range(args.horizon):
                actor, critic = env.obs()
                dist, val = net(actor, critic)
                label = teacher.label(env) if teacher else dist.mean
                action = dist.sample()
                rew, done, fail = env.step(action)
                rows.append((actor, critic, action, dist.log_prob(action), val, rew, done, fail, label))
            a, c, u, logp, v, r, done, fail, labels = [torch.stack(col) for col in zip(*rows)]
            last = net.critic(env.obs()[1]).squeeze(-1)
            adv, ret = gae(r, torch.cat((v, last[None])), done)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            batch = [x.flatten(0, 1) for x in (a, c, u, logp, adv, ret, labels)]
        lr = (0.00005 if teacher else 0.0003) * max(0.1, 1 - it / args.iterations)
        optimizer.param_groups[0]["lr"] = lr
        for _ in range(4):
            for ids in torch.randperm(batch[0].shape[0], device=args.device).chunk(4):
                obs, priv, actions, old, advantage, returns, targets = [x[ids] for x in batch]
                dist, value = net(obs, priv)
                pi, vf, entropy = losses(dist, value, actions, old, advantage, returns)
                imitation = (dist.mean - targets).square().mean()
                weight = args.teacher_weight * max(0.2, 1 - it / args.iterations) if teacher else 0.0
                loss = pi + vf - 0.001 * entropy + weight * imitation
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                with torch.no_grad():
                    net.log_std.clamp_(-3.8, -0.7)
        if it == 1 or it % 10 == 0 or it == args.iterations:
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite PPO loss")
            stats = {
                "teacher_mse": imitation.item() if teacher else None,
                "plane_valid": a[:, :, -3].mean().item(),
                "vision_valid": a[:, :, -2].mean().item(),
                "iteration": it,
                "omit": args.omit,
                "samples": it * args.worlds * args.horizon,
                "dynamic": args.dynamic,
                "conditions": args.conditions,
                "reward": r.mean().item(),
                "failure_rate": fail.float().mean().item(),
                "resets": done.sum().item(),
                "critic_loss": vf.item(),
                "std": net.log_std.exp().mean().item(),
                "seconds": time.monotonic() - clock,
            }
            with (args.output / "train.jsonl").open("a") as log:
                print(json.dumps(stats), file=log)
            print(json.dumps(stats), flush=True)
        if it == 1 or it % 100 == 0 or it == args.iterations:
            ck = {
                "iteration": it,
                "omit": args.omit,
                "samples": it * args.worlds * args.horizon,
                "dynamic": args.dynamic,
                "conditions": args.conditions,
                "policy": net.state_dict(),
                "teacher_hash": teacher_hash,
                "optimizer": optimizer.state_dict(),
                "cases": cases,
                "mode": args.mode,
                "seed": args.seed,
                "nominal_reset": args.nominal_reset,
            }
            tmp = args.output / "saving.pt"
            torch.save(ck, tmp)
            tmp.replace(args.output / "latest.pt")
            if it % (400 if args.dynamic else 1000) == 0 or it == args.iterations:
                torch.save(ck if args.omit != "none" else net.state_dict(), args.output / f"policy_{it}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=["baseline", "distill"], required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--horizon", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--nominal-reset", type=float, default=0.0)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--teacher-weight", type=float, default=80.0)
    parser.add_argument("--conditions", choices=["fixed", "dynamic"])
    parser.add_argument(
        "--omit",
        choices=["none", "capture", "stability", "terminal", "curriculum", "gate", "plane"],
        default="none",
    )
    options = parser.parse_args()
    if not 0 <= options.nominal_reset <= 1:
        parser.error("Reset probability outside [0,1]")
    train(options)
