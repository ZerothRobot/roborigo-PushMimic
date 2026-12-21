# Copyright (c) 2026-2027 zh
"""
内容：按切换时刻独立评估消融组，汇总配对差与交互效应。
用法：python -m pushmimic.g1.ablation runs/ablation --job dynamic-dynamic/0
"""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from .evaluate import evaluate

LEVELS = ("dynamic", "static"), ("dynamic", "fixed")
TIMES = (225, 150, 185, 265, 300)
REMOVALS = ("curriculum", "capture", "stability", "terminal", "gate", "plane")
GROUPS = list(product(*LEVELS)) + [("no", key) for key in REMOVALS]
METRICS = ("valid_pct", "fall_pct", "error_cm")


def save(path, rows, fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def benchmark(job, checkpoint):
    folder = Path("runs/accepted")
    job.mkdir(parents=True, exist_ok=True)
    rows = []
    for frame in TIMES:
        for kind in ("switches", "friction"):
            rows.extend(
                evaluate(
                    folder,
                    checkpoint,
                    [(15, 15)] * 2,
                    job / f"{kind}-{frame}.csv",
                    event_frame=frame,
                    **{kind: True},
                )
            )
    rows.extend(evaluate(folder, checkpoint, list(product(range(5, 16), range(16))), job / "grid.csv"))
    if len(rows) != 196:
        raise ValueError("Incomplete evaluation")
    summary = []
    for name, kinds in {
        "grid": {"none"},
        "recovery": {"mass", "slope"},
        "mass": {"mass"},
        "slope": {"slope"},
        "low": {"mu0.32"},
        "high": {"mu0.68"},
    }.items():
        group = [r for r in rows if r["switch"] in kinds]
        summary.append(
            {
                "test": name,
                "n": len(group),
                "valid_pct": 100 * mean(r["valid_success"] for r in group),
                "fall_pct": 100 * mean(r["fallen"] for r in group),
                "error_cm": 100 * mean(r["error"] for r in group),
            }
        )
    save(job / "metrics.csv", summary, tuple(summary[0]))


def contrasts():
    a, b = LEVELS
    for key in REMOVALS:
        yield f"full-minus-{key}", [(a[0], b[0], 1), ("no", key, -1)]
    for alt in a[1:]:
        for y in b:
            yield f"{a[0]}-{alt}@{y}", [(a[0], y, 1), (alt, y, -1)]
        yield (
            f"interaction-{a[0]}-{alt}",
            [(a[0], b[0], 1), (alt, b[0], -1), (a[0], b[1], -1), (alt, b[1], 1)],
        )
    for x in a:
        yield f"{b[0]}-{b[1]}@{x}", [(x, b[0], 1), (x, b[1], -1)]


def report(root):
    data = {}
    rows = []
    for x, y in GROUPS:
        for f in sorted((root / f"{x}-{y}").glob("*/metrics.csv")):
            seed = int(f.parent.name)
            with f.open() as stream:
                for row in csv.DictReader(stream):
                    data[x, y, seed, row["test"]] = row
                    rows.append({"group": f"{x}-{y}", "seed": seed, **row})
    save(root / "summary.csv", rows, ("group", "seed", "test", "n", *METRICS))
    effects = []
    for label, terms in contrasts():
        for test in sorted({key[3] for key in data}):
            seeds = sorted(
                s for s in {key[2] for key in data} if all((x, y, s, test) in data for x, y, _ in terms)
            )
            if not seeds:
                continue
            for metric in METRICS:
                diffs = [
                    sum(sign * float(data[x, y, s, test][metric]) for x, y, sign in terms) for s in seeds
                ]
                effects.append(
                    {
                        "contrast": label,
                        "test": test,
                        "metric": metric,
                        "pairs": len(seeds),
                        "mean_delta": mean(diffs),
                        "sd": stdev(diffs) if len(diffs) > 1 else "",
                        "paired": str(dict(zip(seeds, diffs))),
                    }
                )
    save(root / "effects.csv", effects, ("contrast", "test", "metric", "pairs", "mean_delta", "sd", "paired"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--job", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.job:
        job = args.root / args.job
        benchmark(job, args.checkpoint or job / "train/latest.pt")
    report(args.root)
