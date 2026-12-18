# Copyright (c) 2026-2027 zh
"""内容：检查工况分配、摩擦课程及部分重置。"""
import unittest
from types import SimpleNamespace

import torch

from pushmimic.g1.refine import Refine


class RefineTests(unittest.TestCase):
    def test_schedule(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(13)
            n = 4096
            ids = torch.arange(n) % 176
            env = SimpleNamespace(size=n, device="cpu", ids=ids.clone(), k=torch.zeros_like(ids))
            s = Refine.__new__(Refine)
            s.home, s.goal, s.event = ids, ids.clone(), torch.full_like(ids, 451)
            s.mu, s.pulse = torch.zeros(n), torch.zeros(n)
            s.progress = 1.0
            s.reset(env, torch.ones(n, dtype=torch.bool))
            high = (s.mu == 0.68) & (s.event < 450)
            self.assertGreater(high.sum().item(), 250)
            self.assertTrue((env.ids[high] == 175).all())
            self.assertTrue((s.goal[high] == 175).all())
            self.assertTrue((s.event[high] > env.k[high]).all())
            keep = torch.arange(n) % 2 == 0
            before = [x[keep].clone() for x in (env.ids, env.k, s.goal, s.event, s.mu)]
            s.reset(env, ~keep)
            for x, y in zip(before, (env.ids, env.k, s.goal, s.event, s.mu)):
                torch.testing.assert_close(x, y[keep])
