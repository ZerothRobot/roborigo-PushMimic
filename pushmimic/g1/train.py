# Copyright (c) 2026-2027 zh
"""
内容：按推箱工况训练 G1 非对称 PPO，保存本地策略和优化器。
用法：python -m pushmimic.g1.train runs/g1grid runs/base --mode baseline --device cuda:1
"""

import argparse
import json
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch

from ..ppo import ActorCritic, gae, losses
from .dynamic import EXTRA, expand
from .env import GridEnv
from .mocap import PROFILES


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_float32_matmul_precision("high")
    cases = list(product(range(5, 16), range(16)))
    if args.cases:
        cases = [tuple(pair) for pair in json.loads(args.cases.read_text())]
    if not cases or len(cases) > args.worlds:
        raise ValueError("At least one world per condition is required")
    if args.dynamic and (args.mode != "distill" or args.cases):
        raise ValueError("Dynamic training requires the full distill grid")
    if args.anchor and not args.dynamic:
        raise ValueError("Anchor requires dynamic training")
    if (args.history != "dual" and not args.dynamic) or (args.anchor_weight != 40 and not args.anchor):
        raise ValueError("Invalid ablation configuration")
    anchor = None
    if args.anchor:
        ref = torch.load(args.anchor, map_location=args.device, weights_only=True)
        if ref["cases"] != cases or ref["profile"] != args.profile:
            raise ValueError("Anchor mismatch")
        anchor = ActorCritic().to(args.device).eval().requires_grad_(False)
        anchor.load_state_dict(ref["policy"])
    env = GridEnv(
        args.data,
        cases,
        args.mode,
        args.worlds,
        args.device,
        args.nominal_reset,
        args.profile,
        args.seed,
        args.dynamic,
        args.anchor is not None,
        args.history,
        args.omit,
    )
    extra = EXTRA if args.dynamic else 0
    net = ActorCritic(142 + extra, 220 + extra, 23).to(args.device)
    torch.nn.init.orthogonal_(net.actor[-1].weight, 0.01)
    torch.nn.init.zeros_(net.actor[-1].bias)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.0003, eps=1e-5, fused=True)
    start = 0
    if args.initial and not args.resume:
        source = torch.load(args.initial, map_location=args.device, weights_only=True)
        if source["cases"] != cases or source["mode"] != args.mode:
            raise ValueError("Source policy and experiment do not match")
        net.load_state_dict(
            expand(source["policy"]) if args.dynamic and not source.get("dynamic") else source["policy"]
        )
        if not args.dynamic:
            with torch.no_grad():
                net.log_std.fill_(float(np.log(0.12)))
    if args.resume:
        ck = torch.load(args.output / "latest.pt", map_location=args.device, weights_only=True)
        if (
            ck["mode"] != args.mode
            or ck.get("history", "dual") != args.history
            or ck.get("anchor_weight", 40) != args.anchor_weight
            or ck.get("refine", False) != bool(anchor)
            or ck.get("omit", "none") != args.omit
            or ck.get("dynamic", False) != args.dynamic
            or ck["cases"] != cases
            or ck["seed"] != args.seed
            or ck.get("profile") != args.profile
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
        rows = []
        fixed = []
        if anchor:
            env.dynamic.progress = it / args.iterations
        with torch.no_grad():
            for _ in range(args.horizon):
                if anchor:
                    fixed.append(env.dynamic.event == 451)
                actor, critic = env.obs()
                dist, val = net(actor, critic)
                action = dist.sample()
                rew, done, fail = env.step(action)
                rows.append((actor, critic, action, dist.log_prob(action), val, rew, done, fail))
            a, c, u, logp, v, r, done, fail = [torch.stack(col) for col in zip(*rows)]
            last = net.critic(env.obs()[1]).squeeze(-1)
            adv, ret = gae(r, torch.cat((v, last[None])), done)
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
            batch = [x.flatten(0, 1) for x in (a, c, u, logp, adv, ret)]
            if anchor:
                mask = torch.stack(fixed).flatten()
                labels = anchor.actor(batch[0][:, :142])
        lr = (0.000035 if anchor else 0.00006 if args.dynamic else 0.0003) * max(
            0.1, 1 - it / args.iterations
        )
        optimizer.param_groups[0]["lr"] = lr
        for _ in range(4):
            for ids in torch.randperm(batch[0].shape[0], device=args.device).chunk(4):
                obs, priv, actions, old, advantage, returns = [x[ids] for x in batch]
                dist, value = net(obs, priv)
                pi, vf, entropy = losses(dist, value, actions, old, advantage, returns)
                loss = pi + vf - 0.001 * entropy
                if anchor:
                    imitation = (dist.mean - labels[ids]).square().mean(1)
                    loss += args.anchor_weight * (imitation * mask[ids]).mean()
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
                "iteration": it,
                "omit": args.omit,
                "samples": it * args.worlds * args.horizon,
                "dynamic": args.dynamic,
                "refine": bool(anchor),
                "history": args.history,
                "anchor_weight": args.anchor_weight,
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
                "refine": bool(anchor),
                "history": args.history,
                "anchor_weight": args.anchor_weight,
                "policy": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "cases": cases,
                "mode": args.mode,
                "seed": args.seed,
                "profile": args.profile,
                "nominal_reset": args.nominal_reset,
            }
            tmp = args.output / "saving.pt"
            torch.save(ck, tmp)
            tmp.replace(args.output / "latest.pt")
            if it % (400 if anchor else 1000) == 0 or it == args.iterations:
                torch.save(
                    ck if args.history != "dual" else net.state_dict(), args.output / f"policy_{it}.pt"
                )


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
    parser.add_argument("--profile", choices=PROFILES, default="mild")
    parser.add_argument("--anchor", type=Path)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--history", choices=["dual", "fast", "slow"], default="dual")
    parser.add_argument("--anchor-weight", type=float, choices=[0, 40], default=40)
    parser.add_argument(
        "--omit", choices=["none", "capture", "stability", "terminal", "curriculum"], default="none"
    )
    options = parser.parse_args()
    if not 0 <= options.nominal_reset <= 1:
        parser.error("Reset probability outside [0,1]")
    train(options)
