# Copyright (c) 2026-2027 zh
"""
内容：每张显卡串行执行指定实验，保存完整工况与切换工况评估结果。
用法：python -m pushmimic.g1.series runs/accepted runs --device cuda:1 --jobs base0 distill0 base2
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch


def execute(module, *args, log):
    command = [sys.executable, "-u", "-m", f"pushmimic.g1.{module}", *map(str, args)]
    print("Running", *command, flush=True)
    with log.open("a") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def run(args):
    if args.wait_pid:
        process = Path(f"/proc/{args.wait_pid}")
        while process.exists() and process.joinpath("stat").read_text().split()[2] != "Z":
            time.sleep(30)
    for job in args.jobs:
        output = args.root / job
        checkpoint = output / "latest.pt"
        mode = "baseline" if job.startswith("base") else "distill"
        seed = int(job[-1])
        iteration = 0
        if checkpoint.is_file():
            ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if ck["seed"] != seed or ck["mode"] != mode:
                raise ValueError(f"Invalid checkpoint at {checkpoint}")
            iteration = ck["iteration"]
        if iteration < 10000:
            options = ["--resume"] if iteration else []
            execute(
                "train",
                args.data,
                output,
                "--mode",
                mode,
                "--seed",
                seed,
                "--device",
                args.device,
                *options,
                log=args.root / f"{job}.log",
            )
        for suffix in ("grid", "switch"):
            options = ["--switches"] if suffix == "switch" else []
            execute("evaluate", args.data, checkpoint, "--save-states", *options, log=output / "evaluate.log")
        execute("metrics", args.data, output / "grid.csv", log=output / "metrics.log")
        print("Completed", job, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--device", required=True)
    p.add_argument("--wait-pid", type=int)
    p.add_argument(
        "--jobs",
        nargs="+",
        required=True,
        choices=[f"{mode}{i}" for mode in ("base", "distill") for i in range(3)],
    )
    run(p.parse_args())
