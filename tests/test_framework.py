# Copyright (c) 2026-2027 zh
"""内容：用两帧固定姿态验证接口与物理接触，不进行训练。"""
import tomllib
import unittest
from pathlib import Path

import numpy as np
import torch

from pushmimic.env import PushEnv
from pushmimic.evaluate import evaluate
from pushmimic.motion import Motion, contact_fixture, reference
from pushmimic.ppo import ActorCritic, gae, losses
from pushmimic.sbto import cost
from pushmimic.scene import Physics, scene

CFG = tomllib.loads((Path(__file__).parents[1]/"configs/roborigo.toml").read_text())


class Framework(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = scene()
        cls.nominal = contact_fixture(cls.model)

    def env(self):
        return PushEnv(self.nominal, None, .5, 0., "baseline", CFG["tracking"])

    def test_grid(self):
        for mass in CFG["grid"]["masses"]:
            for slope in CFG["grid"]["slopes"]:
                model = scene(mass, slope)
                self.assertAlmostEqual(model.body("box").mass[0], mass)
                self.assertAlmostEqual(model.opt.gravity[0], -9.81*np.sin(np.deg2rad(slope)))
                self.assertEqual(model.nu, 21)

    def test_contacts(self):
        env = self.env()
        env.reset()
        self.assertTrue((env.data.sensordata[16:18] > 0).all())
        _, reward, done, info = env.step(np.zeros(21))
        self.assertTrue(done and np.isfinite(reward) and info["hands"].all())
        self.assertFalse(info["failed"])
        with self.assertRaises(RuntimeError):
            env.step(np.zeros(21))

    def test_reference_isolation(self):
        aug = Motion(self.nominal.state.copy(), 1., 3.)
        aug.state[:, 8] -= .05
        env = PushEnv(self.nominal, aug, 1., 3., "distill", CFG["tracking"])
        actor, critic = env.reset()
        np.testing.assert_allclose(env.data.qpos, aug.state[0, 1:36])
        np.testing.assert_allclose(env.ref.qpos, self.nominal.state[0, 1:36])
        env.target.qpos[7] += .03
        env.condition = (2., 6.)
        other_actor, other_critic = env.observations()
        np.testing.assert_array_equal(actor, other_actor)
        self.assertFalse(np.array_equal(critic, other_critic))
        self.assertIs(reference(self.nominal, aug, 1., 3., "baseline"), self.nominal)
        with self.assertRaises(ValueError):
            reference(self.nominal, aug, 2., 3., "distill")

    def test_cost_shape(self):
        ref = self.nominal.state
        control = np.tile(ref[0, 8:29], (2, 1, 1))
        states, sensors = Physics(self.model, 2).run(self.model, ref[:1], control)
        features = sensors[0].copy()
        sensors[1, 0, 18] = 1
        scores = cost(states, sensors, ref[1:], features, control, 0.)
        self.assertEqual(scores.shape, (2,))
        self.assertGreater(scores[1], scores[0])

    @torch.no_grad()
    def test_policy(self):
        actor, critic = self.env().reset()
        net = ActorCritic().eval()
        dist, value = net(torch.tensor(actor[None]), torch.tensor(critic[None]))
        self.assertEqual(tuple(dist.mean.shape), (1, 21))
        adv, ret = gae(torch.ones(1), torch.tensor([0., 99.]), torch.tensor([True]))
        self.assertEqual(adv.item(), 1.)
        values = losses(dist, value, dist.mean, dist.log_prob(dist.mean), adv, ret)
        self.assertTrue(all(torch.isfinite(x) for x in values))

    def test_static_is_not_success(self):
        with self.assertRaises(ValueError):
            evaluate(self.env(), lambda obs: np.zeros(21))
