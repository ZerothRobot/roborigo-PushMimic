# Copyright (c) 2026-2027 zh
"""内容：验证全部实验预算、分组配对与中期及最终汇总。"""

import tempfile
import unittest
from pathlib import Path

from pushmimic.g1.ablation import GROUPS, save
from pushmimic.g1.study import SEEDS, experiment, summarize


class StudyTests(unittest.TestCase):
    def test_budget(self):
        configs = [experiment(g, s) for g in GROUPS for s in SEEDS]
        self.assertEqual(len(configs), 30)
        self.assertEqual(len(set(GROUPS)), 10)
        for cfg in configs:
            self.assertEqual((cfg["iterations"], cfg["worlds"], cfg["horizon"]), (4800, 4096, 24))
        for pair in GROUPS:
            if pair[0] == "no":
                self.assertEqual(experiment(pair, 0), dict(experiment(GROUPS[0], 0), omit=pair[1]))

    def test_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for dest in (root, root / "midpoint"):
                for pair in GROUPS:
                    for seed in SEEDS:
                        path = dest / "-".join(pair) / str(seed)
                        path.mkdir(parents=True)
                        rows = [
                            {
                                "test": t,
                                "n": 1,
                                "valid_pct": 100,
                                "fall_pct": 0,
                                "error_cm": 1 if dest == root else 2,
                            }
                            for t in ("mass", "slope", "recovery", "grid", "high", "low")
                        ]
                        save(path / "metrics.csv", rows, tuple(rows[0]))
            self.assertEqual(summarize(root), 30)
            content = (root / "report.md").read_text()
            self.assertIn("full-minus-terminal", content)
            self.assertIn("-1.00", content)
