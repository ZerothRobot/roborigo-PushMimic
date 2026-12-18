# Copyright (c) 2026-2027 zh
"""内容：验证雷达标定、延迟、配准退化处理和观测重建。"""

import unittest

import numpy as np

from pushmimic.g1.mid360 import compare, fuse


class Replay(unittest.TestCase):
    def setUp(self):
        p = np.random.default_rng(7).uniform(-5, 5, (800, 3))
        pose = np.tile([0.0, 0.0, 0.7, 1.0, 0.0, 0.0, 0.0], (7, 1))
        pose[5:, 0] = 0.02
        self.log = {
            "time": np.arange(7) * 0.02,
            "kin": pose,
            "index": np.array([0, 5]),
            "scans": np.stack([p, p]),
            "extrinsic": np.tile(np.diag([1, -1, -1, 1]), (2, 1, 1)),
        }

    def test_translation(self):
        out = fuse(self.log)
        self.assertTrue(out["accepted"][5])
        np.testing.assert_allclose(out["base_pose"][[5, 6], 0], [0, 0.01], atol=1e-6)

    def test_degenerate(self):
        self.log["scans"][:, :, 2] = 0
        self.assertFalse(fuse(self.log)["accepted"].any())
        self.log["extrinsic"][0, 0, 0] = -1
        with self.assertRaises(ValueError):
            fuse(self.log)

    def test_observation(self):
        for k, shape in {
            "joints": (23,),
            "rates": (23,),
            "gyro": (3,),
            "pixels": (2, 4, 2),
            "valid": (),
            "depth_points": (16, 3),
            "previous": (23,),
            "reference": (77,),
            "recorded": (151,),
        }.items():
            self.log[k] = np.zeros((7, *shape))
        self.log["reference"][:, 4] = 1
        self.log["down"] = np.tile([0, 0, -1], (7, 1))
        pose = fuse(self.log)["base_pose"]
        self.log["recorded"] = compare(self.log, pose)["reconstructed"]
        self.log["recorded"][3, 1] += 0.15
        self.assertAlmostEqual(compare(self.log, pose)["max_abs"][1], 0.15)
