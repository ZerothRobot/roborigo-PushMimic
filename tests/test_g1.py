# Copyright (c) 2026-2027 zh
"""内容：核对 G1 关节映射、工况、动作参考和评估指标。"""

import unittest

import mujoco as mj
import numpy as np
import torch

from pushmimic.g1.evaluate import force
from pushmimic.g1.metrics import threshold
from pushmimic.g1.model import Q, V, build
from pushmimic.g1.reference import features, nominal
from pushmimic.g1.tracking import observe, rotate, torso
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

    def test_asymmetry(self):
        ref = torch.tensor(self.ref[:2], dtype=torch.float32)
        obs = observe(
            ref[:, 1:40],
            ref[:, 40:],
            torch.zeros(2, 23),
            ref,
            torch.zeros(2, 3),
            torch.zeros(2, 3),
            torch.tensor(Q),
            torch.tensor(V),
        )
        net = ActorCritic(142, 220, 23)
        first, _ = net(obs, torch.randn(2, 220))
        other, _ = net(obs, torch.randn(2, 220))
        torch.testing.assert_close(first.mean, other.mean)
        self.assertEqual(tuple(first.mean.shape), (2, 23))

    def test_regression(self):
        self.assertIsNone(threshold(np.arange(5), np.zeros(5)))
        self.assertAlmostEqual(threshold(np.arange(6), np.array([1, 1, 0, 1, 0, 0])), 2.5, places=4)
