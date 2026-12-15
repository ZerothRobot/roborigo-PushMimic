# Copyright (c) 2026-2027 zh
"""
内容：由记录的物理状态渲染 G1 参考轨迹或独立策略回放，视角沿坡面移动。
用法：MUJOCO_GL=egl python -m pushmimic.g1.render runs/accepted/m10_s0.npz runs/example.mp4
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .model import build


def render(args):
    with np.load(args.input) as file:
        if "cases" in file:
            mask = np.all(file["cases"] == [args.mass, args.slope], axis=1)
            if mask.sum() != 1:
                raise ValueError("Expected one matching condition")
            frames = file["state"][:, mask][:, 0]
            label = args.label or "策略回放"
        else:
            frames = file["state"]
            meta = json.loads(str(file["meta"]))
            args.mass, args.slope = meta["mass"], meta["slope"]
            label = "优化参考轨迹"
    m = build(args.mass, args.slope)
    d = mj.MjData(m)
    m.vis.global_.offwidth, m.vis.global_.offheight = 960, 540
    m.vis.quality.offsamples = 2
    m.vis.headlight.ambient[:] = 0.48
    m.vis.headlight.diffuse[:] = 0.7
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 78, -13, 3.2
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 21)
    cmd = [
        os.getenv("FFMPEG", "ffmpeg"),
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x540",
        "-r",
        "25",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "18",
        "-movflags",
        "+faststart",
        str(args.output),
    ]
    with mj.Renderer(m, height=540, width=960) as viewer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for k in range(0, len(frames) - 1, 2):
            d.qpos[:] = frames[k, 1:40]
            mj.mj_forward(m, d)
            cam.lookat[:] = [0.5 * (d.qpos[0] + d.qpos[32]), 0, 0.69]
            cam.distance = max(3.2, 1.05 * np.linalg.norm(d.qpos[:2] - d.qpos[32:34]) + 1.4)
            viewer.update_scene(d, camera=cam)
            for index in range(-2, 12):
                sc = viewer.scene
                color = [0.14, 0.83, 0.66, 1] if index == 6 else [0.65, 0.68, 0.7, 1]
                mj.mjv_initGeom(
                    sc.geoms[sc.ngeom],
                    mj.mjtGeom.mjGEOM_BOX,
                    [0.008, 1.1, 0.001],
                    np.array([frames[0, 33] + index * 0.5, 0, 0.001]),
                    np.eye(3).flatten(),
                    np.array(color, dtype=np.float32),
                )
                sc.ngeom += 1
            image = Image.fromarray(viewer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 960, 47), fill="#142233")
            draw.text((24, 6), f"G1   /   {label}     {args.mass} kg    {args.slope}°     坡面坐标系", font=font)
            draw.text((660, 6), f"{k / 50:.2f} s      推进 {d.qpos[32] - frames[0, 33]:.2f} m", font=font)
            draw.rectangle((0, 535, 960 * (k + 2) / 450, 540), fill="#3ce1bd")
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--label")
    p.add_argument("--mass", type=int, default=10)
    p.add_argument("--slope", type=int, default=0)
    render(p.parse_args())
