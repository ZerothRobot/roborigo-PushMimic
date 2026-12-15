# Copyright (c) 2026-2027 zh
"""
内容：汇总论文表 I 指标和独立回放的额外接触检查。
用法：python -m pushmimic.g1.metrics runs/g1grid runs/base0/grid.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def threshold(force, success):
    if np.unique(success).size != 2:
        return None
    x = (force - force.mean()) / force.std()

    def likelihood(coef):
        z = coef[0] + coef[1] * x
        return (np.logaddexp(0.0, z) - success * z).sum()

    result = minimize(likelihood, [0.0, -1.0], method="BFGS")
    a, b = result.x
    if b >= 0 or not (expit(a + b * x.min()) >= 0.5 >= expit(a + b * x.max())):
        return None
    return float(force.mean() - force.std() * a / b)


def reference_pitch(path):
    if not path.is_file():
        return np.nan
    with np.load(path) as file:
        q = file["state"][:, 4:8]
        if len(q) != 451:
            return np.nan
    # 腰部偏航会改变躯干的局部横轴。
    with np.load(path) as file:
        half = file["state"][:, 20] / 2
    w, x, y, z = q.T
    a, b = np.cos(half), np.sin(half)
    return np.arcsin(
        np.clip(2 * ((w * a - z * b) * (y * a - x * b) - (x * a + y * b) * (z * a + w * b)), -1, 1)
    ).mean()


def summarize(folder, path):
    with path.open() as fp:
        rows = list(csv.DictReader(fp))
    pairs = [(int(r["mass"]), int(r["slope"])) for r in rows]
    if len(set(pairs)) != len(rows):
        raise ValueError("Duplicate conditions")

    def column(key):
        return np.array([float(r[key]) for r in rows])

    ok = column("success").astype(bool)
    ref = np.array([reference_pitch(folder / f"m{m}_s{s}.npz") for m, s in pairs])
    keep = ok & np.isfinite(ref)
    km = ka = None
    design = np.column_stack([np.ones(len(rows)), pairs])[keep]
    if len(design) > 3 and np.linalg.matrix_rank(design) == 3:
        slopes = np.linalg.lstsq(design, np.c_[column("pitch")[keep], ref[keep]], rcond=None)[0][1:]
        km, ka = [float(a / b) if abs(b) > 1e-7 else None for a, b in slopes]
    return dict(
        conditions=len(rows),
        successes=int(ok.sum()),
        success_rate=float(ok.mean()),
        valid_successes=int(column("valid_success").sum()),
        falls=int(column("fallen").sum()),
        f50=threshold(column("force"), ok),
        km=km,
        k_alpha=ka,
        regression_count=int(keep.sum()),
        arm_cost=float(column("arm_cost")[ok].mean()) if ok.any() else None,
        error=float(column("error")[ok].mean()) if ok.any() else None,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    stats = {str(p): summarize(args.folder, p) for p in args.files}
    print(json.dumps(stats, indent=2, allow_nan=False))
