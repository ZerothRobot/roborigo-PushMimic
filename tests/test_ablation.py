# Copyright (c) 2026-2027 zh
"""内容：核对配对差、交互项与消融配置。"""

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from pushmimic.g1.ablation import LEVELS, report, save
from pushmimic.g1.dynamic import History


class AblationTests(unittest.TestCase):
    def test_paired_effects(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for i, a in enumerate(LEVELS[0][:2]):
                for j, b in enumerate(LEVELS[1]):
                    p = root / f"{a}-{b}" / "0"
                    p.mkdir(parents=True)
                    row = {
                        "test": "grid",
                        "n": 176,
                        "valid_pct": 80 - 5 * i - 2 * j + 3 * i * j,
                        "fall_pct": 0,
                        "error_cm": 1,
                    }
                    save(p / "metrics.csv", [row], tuple(row))
            report(root)
            with (root / "effects.csv").open() as stream:
                interaction = [
                    r
                    for r in csv.DictReader(stream)
                    if r["contrast"].startswith("interaction") and r["metric"] == "valid_pct"
                ]
            self.assertEqual(len(interaction), 1)
            self.assertEqual(float(interaction[0]["mean_delta"]), 3)

    def test_filter(self):
        reset = torch.tensor([[True]])
        for mode, fast, slow in (("dual", 0.55, 0.05), ("fast", 0.55, 0.55), ("slow", 0.05, 0.05)):
            h = History(mode)
            h.update(torch.zeros(1, 142), reset)
            out = h.update(torch.ones(1, 142), ~reset)
            self.assertEqual(out.shape, (1, 167))
            self.assertAlmostEqual(out[0, 142].item(), 1 - fast)
            self.assertAlmostEqual(out[0, 151].item(), slow)
