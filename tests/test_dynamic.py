# Copyright (c) 2026-2027 zh
"""内容：检查动态策略迁移、历史隔离及坡面坐标。"""

import unittest

import numpy as np
import torch

from pushmimic.g1.dynamic import EXTRA, History, expand
from pushmimic.g1.model import build
from pushmimic.g1.ramp import transform
from pushmimic.ppo import ActorCritic


class Dynamic(unittest.TestCase):
    def test_transfer(self):
        base = ActorCritic()
        extended = ActorCritic(142 + EXTRA, 220 + EXTRA)
        extended.load_state_dict(expand(base.state_dict()))
        x = torch.randn(8, 220)
        y = torch.cat((x[:, :142], torch.randn(8, EXTRA), x[:, 142:]), 1)
        torch.testing.assert_close(base.actor(x[:, :142]), extended.actor(y[:, : 142 + EXTRA]))
        torch.testing.assert_close(base.critic(x), extended.critic(y))

    def test_reset(self):
        h = History()
        h.update(torch.zeros(2, 142), torch.ones(2, 1, dtype=torch.bool))
        out = h.update(torch.ones(2, 142), torch.tensor([[True], [False]]))
        self.assertEqual(out[0, 142].item(), 0)
        self.assertAlmostEqual(out[1, 142].item(), 0.45)
        self.assertAlmostEqual(out[1, 151].item(), 0.05)

    def test_geometry(self):
        model = build(15, 15, ramp=True)
        np.testing.assert_allclose(model.opt.gravity, [0, 0, -9.81])
        self.assertLess(model.geom("floor").quat[2], 0)
        x = np.random.default_rng(1).normal(size=(2, 77))
        angle = np.deg2rad([5, 15])
        np.testing.assert_allclose(transform(transform(x, angle), -angle), x, atol=1e-12)
