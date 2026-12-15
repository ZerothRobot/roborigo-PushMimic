# Copyright (c) 2026-2027 zh
"""
内容：逐工况检查参考，保留原始候选，按终点误差汇总合格轨迹。
用法：python -m pushmimic.g1.grid runs/accepted runs/g1grid runs/retry1
"""

import argparse
import csv
import json
import shutil
from itertools import product
from pathlib import Path

import numpy as np


def inspect(path, nominal):
    with np.load(path) as archive:
        state, ctrl, contacts = (archive[name] for name in ("state", "ctrl", "contacts"))
        meta = json.loads(str(archive["meta"]))
    mass, slope = meta["mass"], meta["slope"]
    valid = (
        path.name == f"m{mass}_s{slope}.npz"
        and state.shape == nominal.shape
        and ctrl.shape == (450, 23)
        and contacts.shape[0] == 450
        and np.isfinite(state).all()
        and np.isfinite(ctrl).all()
        and np.allclose(state[:, 0], nominal[:, 0])
        and not contacts[:, 2:].any()
        and (contacts[:, :2] > 0).all(1).any()
        and state[:, 3].min() > 0.45
        and np.linalg.norm(state[-1, 33:36] - nominal[-1, 33:36]) <= 0.1
    )
    return meta, bool(valid)


def collect(dest, sources):
    dest.mkdir(parents=True, exist_ok=True)
    ref = np.load(sources[0] / "nominal.npy")
    if (dest / "index.csv").exists():
        raise FileExistsError(f"Choose a new output directory: {dest}")
    for folder in sources:
        if not np.array_equal(ref, np.load(folder / "nominal.npy")):
            raise ValueError(f"Different reference in {folder}")
    if any(dest.glob("*.npz")):
        raise FileExistsError(f"Existing trajectories: {dest}")
    np.save(dest / "nominal.npy", ref)
    entries, missing = [], []
    for mass, slope in product(range(5, 16), range(16)):
        name = f"m{mass}_s{slope}.npz"
        available = []
        for folder in sources:
            path = folder / name
            if path.exists():
                meta, passed = inspect(path, ref)
                if passed:
                    available.append((meta["error"], path, meta))
        if not available:
            missing.append((mass, slope))
            continue
        _, src, meta = min(available)
        shutil.copyfile(src, dest / name)
        entries.append(
            dict(
                mass=mass,
                slope=slope,
                source=str(src),
                error=meta["error"],
                contact=meta["contact"],
                min_height=meta["height"],
            )
        )
    with (dest / "index.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["mass", "slope", "source", "error", "contact", "min_height"])
        writer.writeheader()
        writer.writerows(entries)
    (dest / "missing.json").write_text(json.dumps(missing))
    print(f"Passed: {len(entries)}/176, missing: {len(missing)}")
    return missing


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    args = parser.parse_args()
    if collect(args.dest, args.sources):
        raise SystemExit(1)
