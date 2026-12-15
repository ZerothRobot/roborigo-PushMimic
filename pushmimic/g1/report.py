# Copyright (c) 2026-2027 zh
"""
内容：汇总六次训练的完整回放，输出表 I 指标与分工况成功次数。
用法：python -m pushmimic.g1.report runs/accepted runs
"""

import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from .metrics import summarize


def aggregate(values):
    if any(v is None for v in values):
        return "未确认"
    return f"{np.mean(values):.3f} ± {np.std(values):.3f}"


def report(folder, root):
    keys = ("success_rate", "f50", "k_alpha", "km", "arm_cost", "error")
    table = [
        "# G1 推箱仿真对照结果",
        "",
        "每种方法训练三个种子。每个种子独立回放 176 个工况。各列给出三个种子的均值与总体标准差。成功率以终点误差不超过 0.10 m 计算。",
        "",
        "| 方法 | 成功率 | F50（N） | 坡度适应系数 | 质量适应系数 | 手臂代价（N·m·s） | 终点误差（m） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    details = [
        "",
        "## 各种子回放",
        "",
        "| 方法 | 种子 | 成功 | 额外检查通过 | 跌倒 | 质量切换成功 | 坡度切换成功 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    counts = {pair: [0, 0] for pair in product(range(5, 16), range(16))}
    records = {}
    for i, (mode, label) in enumerate([("base", "基础参考"), ("distill", "增强参考蒸馏")]):
        group = []
        for seed in range(3):
            path = root / f"{mode}{seed}"
            config = json.loads((path / "args.json").read_text())
            if config["seed"] != seed or config["iterations"] != 10000 or not (path / "policy_10000.pt").exists():
                raise ValueError(f"Incomplete run: {path}")
            with (path / "grid.csv").open() as fp:
                rows = list(csv.DictReader(fp))
            if len(rows) != 176 or {(int(r["mass"]), int(r["slope"])) for r in rows} != set(counts):
                raise ValueError(f"Incomplete evaluation: {path}")
            for r in rows:
                counts[int(r["mass"]), int(r["slope"])][i] += int(r["success"])
            with (path / "switch.csv").open() as fp:
                switch = {r["switch"]: int(r["success"]) for r in csv.DictReader(fp)}
            metrics = summarize(folder, path / "grid.csv")
            records[path.name] = dict(metrics, switch=switch)
            group.append(metrics)
            details.append(
                f"| {label} | {seed} | {metrics['successes']} | {metrics['valid_successes']} | {metrics['falls']} | {switch['mass']} | {switch['slope']} |"
            )
        table.append("| " + label + " | " + " | ".join(aggregate([r[k] for r in group]) for k in keys) + " |")
    with (root / "counts.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["mass", "slope", "baseline", "distill"])
        for pair, values in counts.items():
            writer.writerow([*pair, *values])
    (root / "summary.json").write_text(json.dumps(records, indent=2, allow_nan=False))
    notes = [
        "",
        "额外检查要求全过程基座高度超过 0.43 m 且无非法部位推箱。切换试验在 4.5 秒时从 15 kg、15° 切换为 5 kg、15° 或 15 kg、0°。1 表示达到终点标准。",
        "",
        "推力回归中点超出观测范围时标为未确认。适应系数、代价和误差仅使用成功工况。基础动作与被动平板手为本地重建，使用 mjlab 训练和 MuJoCo 回放。结果仅适用于此仿真配置。",
    ]
    (root / "result.md").write_text("\n".join(table + details + notes) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report(args.folder, args.root)
