# Copyright (c) 2026-2027 zh
"""内容：验证局部里程计、平面门控、估计历史与教师隔离。"""

import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from pushmimic.g1.depth import fit_plane
from pushmimic.g1.model import Q, V, build
from pushmimic.g1.onboard import Onboard
from pushmimic.g1.student import ACTOR_DIM, CRITIC_DIM, Student
from pushmimic.g1.teacher import Teacher
from pushmimic.ppo import ActorCritic


class StudentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = build(onboard=True)
        d = mj.MjData(cls.m)
        cls.ref = torch.Tensor(np.load("examples/g1/nominal.npy")[:1]).repeat(2, 1)
        d.qpos[:] = cls.ref[0, 1:40]
        mj.mj_forward(cls.m, d)
        cls.args = (torch.Tensor(d.sensordata[-52:]).repeat(2, 1),
                    torch.Tensor(d.xpos).repeat(2, 1, 1),
                    torch.Tensor(d.xquat).repeat(2, 1, 1),
                    torch.Tensor(cls.m.opt.gravity).repeat(2, 1))

    def setUp(self):
        self.sensor = Onboard(self.m, 2, "cpu")
        self.sensor.camera.dropout = 0
        self.student = Student(torch.Tensor(self.m.body("torso_link").pos).repeat(2, 1))
        self.reset = torch.ones(2, dtype=torch.bool)
        self.first = self.sensor.sample(*self.args, self.reset)
        self.student.update(self.first, self.reset)

    def test_plane(self):
        points = self.first.depth_points
        normal, _, valid = fit_plane(points)
        self.assertTrue(valid.all())
        self.assertTrue((normal[:, 0] > 0.8).all())
        self.assertFalse(fit_plane(points * 0)[2].any())
        self.assertFalse(fit_plane(points * float("nan"))[2].any())

    def test_delay_drift_reset(self):
        sensor, pos, quat, gravity = self.args
        reset = torch.tensor([False, True])
        second = self.sensor.sample(sensor, pos + 0.2, quat, gravity, reset)
        torch.testing.assert_close(self.first.base_pose[0], second.base_pose[0])
        self.assertTrue((second.base_pose[1, :3] - self.first.base_pose[1, :3] > 0.18).all())
        self.assertTrue(self.sensor.drift[0].any())
        self.assertFalse(self.sensor.drift[1].any())
        self.student.update(second, reset)
        self.assertFalse(self.student.velocity[1].any())

    def test_wrong_plane_rejected(self):
        self.assertTrue(self.student.fresh.all())
        packet = self.first._replace(depth_points=self.first.depth_points * 2)
        self.student.update(packet, ~self.reset)
        self.assertFalse(self.student.fresh.any())
        self.assertTrue((self.student.age == 1).all())

    def test_actor_isolation(self):
        from pushmimic.g1.env import GridEnv

        env = SimpleNamespace(student=self.student, prev=torch.zeros(2, 23), k=torch.zeros(2, dtype=torch.long),
                              qi=torch.tensor(Q), vi=torch.tensor(V), nominal=self.ref,
                              goals=self.ref.clone()[None], ids=torch.zeros(2, dtype=torch.long),
                              params=torch.zeros(2, 2))
        actor, critic = GridEnv.obs(env)
        self.assertEqual(actor.shape, (2, ACTOR_DIM))
        self.assertEqual(critic.shape, (2, CRITIC_DIM))
        env.params.fill_(123)
        env.goals.fill_(999)
        other, extra = GridEnv.obs(env)
        torch.testing.assert_close(actor, other)
        self.assertFalse(torch.equal(critic, extra))

    def test_teacher_transfer(self):
        teacher = SimpleNamespace(net=ActorCritic(142, 220, 23))
        student = ActorCritic(ACTOR_DIM, CRITIC_DIM, 23)
        Teacher.initialize(teacher, student)
        obs = torch.randn(2, ACTOR_DIM)
        torch.testing.assert_close(student.actor(obs), teacher.net.actor(obs[:, :142]))
