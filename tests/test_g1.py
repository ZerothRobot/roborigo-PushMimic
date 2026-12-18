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
from pushmimic.g1.tracking import rotate, torso
from pushmimic.g1.camera import StereoCamera
from pushmimic.g1.vision import ACTOR_DIM, CRITIC_DIM, SENSOR_DIM, Tracker, triangulate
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

    def geometry(self):
        d = mj.MjData(self.model)
        d.qpos[:] = self.ref[0, 1:40]
        mj.mj_forward(self.model, d)
        p = torch.tensor(d.xpos, dtype=torch.float32).repeat(2, 1, 1)
        q = torch.tensor(d.xquat, dtype=torch.float32).repeat(2, 1, 1)
        return p, q

    def test_triangulation(self):
        camera = StereoCamera(self.model, 2, "cpu", noise=0, dropout=0)
        p, q = self.geometry()
        p[1, camera.box, 1] += 0.04
        pixels, visible = camera.project(p, q)
        pose, valid = triangulate(pixels)
        self.assertTrue((visible & valid).all())
        inv = q[:, camera.torso].clone()
        inv[:, 1:] *= -1
        expected = rotate(inv, p[:, camera.box] - p[:, camera.torso])
        torch.testing.assert_close(pose[:, :3], expected, atol=0.005, rtol=0)

    def test_visibility(self):
        camera = StereoCamera(self.model, 2, "cpu", noise=0, dropout=0)
        p, q = self.geometry()
        p[0, camera.box, 1] += 2
        ray = p[1, camera.box] + torch.tensor([-0.45, 0.05, 0.38])
        eye = p[1, camera.torso] + rotate(q[1, camera.torso], camera.eyes[0])
        p[1, camera.arms[0]] = (eye + ray) / 2
        pixels, visible = camera.project(p, q)
        self.assertFalse(visible.any())
        self.assertFalse(pixels.any())

    def test_delay_dropout_reset(self):
        p, q = self.geometry()
        camera = StereoCamera(self.model, 2, "cpu", noise=0, dropout=0)
        tracker = Tracker(2, "cpu")
        reset = torch.ones(2, dtype=torch.bool)
        tracker.update(*camera.capture(p, q, reset), reset)
        self.assertFalse(tracker.fresh.any())
        reset.zero_()
        tracker.update(*camera.capture(p, q, reset), reset)
        self.assertTrue(tracker.fresh.all())
        reset[1] = True
        camera.dropout = 1
        tracker.update(*camera.capture(p, q, reset), reset)
        self.assertTrue(tracker.fresh[0])
        self.assertFalse(tracker.pose[1].any())
        self.assertFalse(tracker.rate[1].any())
        for _ in range(6):
            tracker.update(*camera.capture(p, q, reset), reset)
        self.assertFalse(tracker.fresh.any())
        self.assertFalse(tracker.pose.any())

    def test_asymmetry(self):
        ref = torch.tensor(self.ref[:2], dtype=torch.float32)
        tracker = Tracker(2, "cpu")
        obs = tracker.observe(torch.zeros(2, SENSOR_DIM), torch.zeros(2, 23), ref[:, 1 + Q], ref[:, 40 + V])
        net = ActorCritic(ACTOR_DIM, CRITIC_DIM, 23)
        first, _ = net(obs, torch.randn(2, CRITIC_DIM))
        other, _ = net(obs, torch.randn(2, CRITIC_DIM))
        torch.testing.assert_close(first.mean, other.mean)
        self.assertEqual(tuple(first.mean.shape), (2, 23))

    def test_regression(self):
        self.assertIsNone(threshold(np.arange(5), np.zeros(5)))
        self.assertAlmostEqual(threshold(np.arange(6), np.array([1, 1, 0, 1, 0, 0])), 2.5, places=4)
