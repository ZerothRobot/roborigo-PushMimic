# Copyright (c) 2026-2027 zh
"""内容：非对称策略网络、广义优势估计与 PPO 损失，不包含参数更新。"""
import torch
from torch import nn
from torch.distributions import Independent, Normal


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, outputs))


class ActorCritic(nn.Module):
    def __init__(self, actor_dim=142, critic_dim=220, action_dim=23):
        super().__init__()
        self.actor = mlp(actor_dim, action_dim)
        self.critic = mlp(critic_dim, 1)
        self.log_std = nn.Parameter(torch.full((action_dim,), -1.5))

    def forward(self, actor_obs, critic_obs):
        dist = Independent(Normal(self.actor(actor_obs), self.log_std.exp()), 1)
        return dist, self.critic(critic_obs).squeeze(-1)


@torch.no_grad()
def gae(rewards, values, done, gamma=.99, lam=.95):
    """按时间倒序递推，values 比 rewards 多一帧。"""
    adv = torch.zeros_like(rewards)
    tail = 0.
    for t in reversed(range(len(rewards))):
        discount = gamma*(~done[t]).float()
        delta = rewards[t] + discount*values[t+1] - values[t]
        tail = delta + discount*lam*tail
        adv[t] = tail
    return adv, adv + values[:-1]


def losses(dist, value, action, old_logp, advantages, returns, clip=.2):
    ratio = (dist.log_prob(action)-old_logp.detach()).exp()
    policy = -torch.minimum(ratio*advantages, ratio.clamp(1-clip, 1+clip)*advantages).mean()
    return policy, (value-returns).square().mean(), dist.entropy().mean()
