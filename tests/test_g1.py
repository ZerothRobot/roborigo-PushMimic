# Copyright (c) 2026-2027 zh
"""内容：核对 G1 关节映射、工况、动作参考和评估指标。"""

import unittest

import mujoco as mj
import numpy as np
import torch

from pushmimic.g1.evaluate import force
from pushmimic.g1.metrics import threshold
from pushmimic.g1.mocap import SENSOR_DIM, Estimator, Simulator
from pushmimic.g1.model import Q, V, build
from pushmimic.g1.reference import features, nominal
from pushmimic.g1.tracking import rotate, torso
from pushmimic.ppo import ActorCritic


class G1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = nominal()
        cls.model = build()

    def test_layout(self):
        m = self.model
        self.assertEqual((m.nu, m.nq, m.nv), (23, 39, 37))
        self.assertEqual(np.sum(m.jnt_type == mj.mjtJoint.mjJNT_FREE), 2)
        np.testing.assert_array_equal(m.jnt_dofadr[m.actuator_trnid[:, 0]], V)
        self.assertNotIn(25, Q)
        self.assertNotIn(31, Q)
        self.assertEqual(np.sum(m.actuator_trnid[:, 0] >= m.njnt - 1), 0)
        np.testing.assert_allclose(m.geom("crate").size * 2, [0.9, 0.9, 1.0])

    def test_reference(self):
        self.assertEqual(self.ref.shape, (451, 77))
        self.assertAlmostEqual(self.ref[-1, 0], 9.0)
        self.assertAlmostEqual(self.ref[-1, 33] - self.ref[0, 33], 3.0)
        self.assertTrue(np.all(np.diff(self.ref[:, 33]) >= 0))
        f = features(self.model, self.ref[:1])
        self.assertTrue((f[0, 16:18] > 0).all())
        self.assertFalse(f[0, 18:].any())

    def test_slope(self):
        model = build(15, 15)
        self.assertAlmostEqual(model.body("box").mass[0], 15)
        self.assertAlmostEqual(force(15, 15), -15 * (model.opt.gravity[0] + 0.5 * model.opt.gravity[2]))
        self.assertAlmostEqual(model.geom("crate").friction[0], 0.5)

    def test_torso(self):
        d = mj.MjData(self.model)
        d.qpos[:] = self.ref[0, 1:40]
        d.qpos[19] = 0.2
        mj.mj_forward(self.model, d)
        q = torch.tensor(d.qpos[None])
        p, quat = torso(q, torch.tensor(self.model.body("torso_link").pos[None]))
        np.testing.assert_allclose(p[0], d.body("torso_link").xpos, atol=1e-7)
        np.testing.assert_allclose(quat[0], d.body("torso_link").xquat, atol=1e-7)
        np.testing.assert_allclose(
            rotate(quat, torch.tensor([[1.0, 0.0, 0.0]], dtype=q.dtype))[0],
            d.body("torso_link").xmat.reshape(3, 3)[:, 0],
            atol=1e-7,
        )

    def readings(self):
        model = build(mocap=True)
        d = mj.MjData(model)
        d.qpos[:] = self.ref[0, 1:40]
        d.qvel[:] = self.ref[0, 40:]
        mj.mj_forward(model, d)
        data = d.sensordata[-SENSOR_DIM:]
        np.testing.assert_allclose(data[:23], d.qpos[Q])
        np.testing.assert_allclose(data[23:46], d.qvel[V])
        np.testing.assert_allclose(data[53:56], d.body("torso_link").xpos)
        np.testing.assert_allclose(data[60:63], d.body("box").xpos)
        return torch.tensor(data, dtype=torch.float32).repeat(2, 1)

    def test_delay_and_reset(self):
        sim = Simulator("mild", "cpu", 7)
        sim.loss = 0
        data = self.readings()
        g = torch.tensor([[0.0, 0.0, -9.81]]).expand(2, 3)
        reset = torch.ones(2, 1, dtype=torch.bool)
        first = sim.sample(data, g, reset)
        data[:, 60] += 1
        reset[0] = False
        second = sim.sample(data, g, reset)
        torch.testing.assert_close(first.poses[0], second.poses[0])
        self.assertGreater((second.poses - first.poses)[1, 7].item(), 0.95)

    def test_dropout_and_velocity(self):
        data = self.readings()
        sim = Simulator("clean", "cpu", 3)
        estimator = Estimator(torch.zeros(2, 3))
        reset = torch.ones(2, 1, dtype=torch.bool)
        g = torch.tensor([[0.0, 0.0, -9.81]]).expand(2, 3)
        estimator.update(sim.sample(data, g, reset), reset)
        reset.fill_(False)
        sim.loss = 1
        data[:, 60] += 0.04
        estimator.update(sim.sample(data, g, reset), reset)
        self.assertEqual(estimator.speed.abs().max().item(), 0)
        sim.loss = 0
        reset[1] = True
        data[:, 63:67] *= -1
        estimator.update(sim.sample(data, g, reset), reset)
        self.assertAlmostEqual(estimator.speed[0, 3].item(), 0.45, places=5)
        self.assertEqual(estimator.speed[1].abs().max().item(), 0)
        self.assertLess(estimator.speed[:, 6:].abs().max().item(), 1e-5)

    def test_asymmetry(self):
        ref = torch.tensor(self.ref[:2], dtype=torch.float32)
        reset = torch.ones(2, 1, dtype=torch.bool)
        sim = Simulator("strong", "cpu", 4)
        estimator = Estimator(torch.zeros(2, 3))
        estimator.update(
            sim.sample(self.readings(), torch.tensor([[0.0, 0.0, -9.81]]).expand(2, 3), reset), reset
        )
        args = torch.zeros(2, 23), ref, torch.tensor(Q), torch.tensor(V)
        obs = estimator.observe(*args)
        ref[:, 33:40] = ref[:, 71:] = float("nan")
        torch.testing.assert_close(obs, estimator.observe(*args))
        self.assertEqual(obs.shape, (2, 142))
        net = ActorCritic(142, 220, 23)
        first, _ = net(obs, torch.randn(2, 220))
        other, _ = net(obs, torch.randn(2, 220))
        torch.testing.assert_close(first.mean, other.mean)
        self.assertEqual(tuple(first.mean.shape), (2, 23))

    def test_regression(self):
        self.assertIsNone(threshold(np.arange(5), np.zeros(5)))
        self.assertAlmostEqual(threshold(np.arange(6), np.array([1, 1, 0, 1, 0, 0])), 2.5, places=4)
