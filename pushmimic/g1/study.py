# Copyright (c) 2026-2027 zh
"""
内容：执行等样本量消融实验，校验每次训练并生成分阶段报告。
用法：bash train-ablation.sh runs/ablation4800
"""

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

import torch

from .ablation import GROUPS, benchmark, report

WORLDS, STEPS, ROUNDS = 4096, 24, 4800
SEEDS = (0, 1, 2)
INITIAL = "runs/vision-b0/student/latest.pt"
DEVICE = "cuda:1"


def experiment(pair, seed):
    x, y = pair
    omit = y if x == "no" else "none"
    if x == "no":
        x, y = GROUPS[0]
    config = {
        "mode": "distill",
        "dynamic": True,
        "initial": INITIAL,
        "omit": omit,
        "device": DEVICE,
        "seed": seed,
        "nominal_reset": 0.5,
        "iterations": ROUNDS,
        "worlds": WORLDS,
        "horizon": STEPS,
    }
    config.update(
        teacher="runs/refine/teacher.pt" if x == "dynamic" else "runs/mocap0-mixed.pt",
        conditions=y,
        teacher_weight=80,
    )
    return config


def validate(folder, config):
    args = json.loads((folder / "args.json").read_text())
    if any(args[key] != value for key, value in config.items()):
        raise ValueError("Configuration mismatch")
    log = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    if [r["iteration"] for r in log] != [1, *range(10, ROUNDS + 1, 10)] or any(
        r["samples"] != r["iteration"] * WORLDS * STEPS for r in log
    ):
        raise ValueError("Incomplete training history")
    ck = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
    if (
        ck["iteration"] != ROUNDS
        or ck["samples"] != ROUNDS * WORLDS * STEPS
        or ck["seed"] != config["seed"]
        or ck["omit"] != config["omit"]
    ):
        raise ValueError("Checkpoint mismatch")
    if not all(torch.isfinite(v).all() for v in ck["policy"].values()):
        raise ValueError("Invalid trained parameters")


def run(root, pair, seed):
    name = "-".join(pair)
    job = root / name / str(seed)
    job.mkdir(parents=True, exist_ok=True)
    folder = job / "train"
    config = experiment(pair, seed)
    if not (folder / "policy_4800.pt").exists():
        if folder.exists():
            folder.rename(job / f"partial-{time.time_ns()}")
        cmd = [sys.executable, "-u", "-m", "pushmimic.g1.train", "runs/accepted", str(folder)]
        for key, value in config.items():
            cmd.append("--" + key.replace("_", "-"))
            if value is not True:
                cmd.append(str(value))
        print(f"Training {name} seed={seed}", flush=True)
        with (job / "train.log").open("a") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    validate(folder, config)
    for dest, model in (
        (root / "midpoint" / name / str(seed), folder / "policy_2400.pt"),
        (job, folder / "latest.pt"),
    ):
        if not (dest / "metrics.csv").exists():
            print(f"Evaluating {dest}", flush=True)
            benchmark(dest, model)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(root):
    report(root / "midpoint")
    report(root)
    rows = read(root / "summary.csv")
    progress = len({(r["group"], r["seed"]) for r in rows})
    lines = [
        "# G1 消融实验进度",
        f"已核验 {progress} / {len(GROUPS) * len(SEEDS)} 次训练，每次 {WORLDS * ROUNDS * STEPS} 个环境步。",
        "下表使用最终检查点，成功率单位为 %，误差单位为厘米。",
        "",
        "| 组别 | 种子数 | 固定成功率 | 动态恢复成功率 | 动态平均误差 | 高摩擦成功率 | 高摩擦误差 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        values = [
            mean(float(r[key]) for r in subset if r["test"] == test)
            for test, key in (
                ("grid", "valid_pct"),
                ("recovery", "valid_pct"),
                ("recovery", "error_cm"),
                ("high", "valid_pct"),
                ("high", "error_cm"),
            )
        ]
        lines.append(
            f"| {group} | {len({r['seed'] for r in subset})} | "
            + " | ".join(f"{v:.2f}" for v in values)
            + " |"
        )
    lines += [
        "",
        "## 配对效应",
        "仅列配齐三个种子的对照。正值表示成功率提升，误差为负表示改善。均值 ± 样本标准差。",
        "",
        "| 对照 | 固定成功率变化（百分点） | 恢复成功率变化（百分点） | 恢复误差变化（厘米） | 高摩擦误差变化（厘米） |",
        "|---|---:|---:|---:|---:|",
    ]
    effects = {
        (r["contrast"], r["test"], r["metric"]): r for r in read(root / "effects.csv") if int(r["pairs"]) == 3
    }
    for label in sorted({k[0] for k in effects}):
        fields = [
            effects[label, test, key]
            for test, key in (
                ("grid", "valid_pct"),
                ("recovery", "valid_pct"),
                ("recovery", "error_cm"),
                ("high", "error_cm"),
            )
        ]
        lines.append(
            f"| {label} | "
            + " | ".join(f"{float(r['mean_delta']):+.2f} ± {float(r['sd']):.2f}" for r in fields)
            + " |"
        )
    lines += [
        "",
        "full-minus 表示完整组减去对应移除组。交互项为两种条件下的简单效应之差。单项结论仅适用于本训练配置与仿真测试。",
    ]
    mid = {(r["group"], r["seed"], r["test"]): r for r in read(root / "midpoint" / "summary.csv")}
    lines += [
        "",
        "## 训练时长的影响",
        "同一训练轨迹中第 4800 轮减去第 2400 轮。仅统计完成全部种子的组。",
        "",
        "| 组别 | 固定误差变化（厘米） | 恢复成功率变化（百分点） | 恢复误差变化（厘米） | 高摩擦误差变化（厘米） |",
        "|---|---:|---:|---:|---:|",
    ]
    for group in sorted({r["group"] for r in rows}):
        subset = [r for r in rows if r["group"] == group]
        if len(subset) != 6 * len(SEEDS):
            continue
        deltas = [
            mean(float(r[key]) - float(mid[group, r["seed"], test][key]) for r in subset if r["test"] == test)
            for test, key in (
                ("grid", "error_cm"),
                ("recovery", "valid_pct"),
                ("recovery", "error_cm"),
                ("high", "error_cm"),
            )
        ]
        lines.append(f"| {group} | " + " | ".join(f"{d:+.2f}" for d in deltas) + " |")
    tmp = root / "report.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(root / "report.md")
    return progress


def main(root):
    (root / "midpoint").mkdir(parents=True, exist_ok=True)
    files = {
        Path(config[key])
        for pair in GROUPS
        for config in [experiment(pair, 0)]
        for key in ("initial", "teacher", "anchor")
        if key in config
    }
    manifest = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "groups": {"-".join(pair): [experiment(pair, s) for s in SEEDS] for pair in GROUPS},
    }
    path = root / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Study changed, use a separate output directory")
    path.write_text(json.dumps(manifest, indent=2))
    summarize(root)
    for seed in SEEDS:
        for pair in GROUPS:
            run(root, pair, seed)
            summarize(root)
    if summarize(root) != len(GROUPS) * len(SEEDS):
        raise ValueError("Missing results")
    (root / "COMPLETE").write_text("Verified\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
