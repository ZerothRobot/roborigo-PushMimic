# Copyright (c) 2026-2027 zh
"""
内容：用 G1 仿真记录制作横屏短片、预览和封面。
用法：MUJOCO_GL=egl python -m media.film
"""

import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pushmimic.g1.model import build

out = Path("runs/film")
mint, white, orange, navy = "#61f6cf", "#f4f7ff", "#ffac69", "#091522"
W, H = 1920, 1080


@lru_cache(None)
def font(size, bold):
    style = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{style}.ttc", size, index=2)


def txt(draw, x, y, text, size, color=white, bold=True, anchor="lm"):
    draw.text((x, y), text, font=font(size, bold), fill=color, anchor=anchor)


def ease(x):
    v = np.clip(x, 0, 1)
    return v * v * (3 - 2 * v)


def record(name):
    with np.load(f"runs/{name}.npz") as f:
        i = np.flatnonzero((f["cases"] == [15, 15]).all(axis=1)).item()
        return f["state"][:, i]


# ---------- 物理回放 ----------
base, aug, mix = map(record, ["distill0/grid", "distill0/augmented_grid", "mixed/grid"])
m = build(15, 15)
d = mj.MjData(m)
m.vis.global_.offwidth, m.vis.global_.offheight = W, H
m.vis.quality.offsamples = 2
m.vis.headlight.ambient[:] = 0.54
m.vis.headlight.diffuse[:] = 0.75
m.geom("floor").rgba[:] = [0.14, 0.205, 0.27, 1]
m.geom(m.ngeom - 1).rgba[:] = [0.95, 0.38, 0.105, 1]
cam = mj.MjvCamera()
viewer = mj.Renderer(m, height=H, width=W)


def shot(track, sec, angle=80, dist=3.45, shift=0):
    frame = track[min(450, round(50 * sec))]
    d.qpos[:] = frame[1:40]
    mj.mj_forward(m, d)
    cam.azimuth, cam.elevation = angle, -12
    cam.distance = max(dist, 1.38 * np.linalg.norm(d.qpos[:2] - d.qpos[32:34]) + 1.62)
    cam.lookat[:] = [0.5 * (d.qpos[0] + d.qpos[32]) - shift, 0, 0.68]
    viewer.update_scene(d, camera=cam)
    sc = viewer.scene
    for camera in sc.camera:
        r = np.deg2rad(15)
        camera.up[:] = camera.up * np.cos(r) + np.cross(camera.forward, camera.up) * np.sin(r)
    for i in range(-14, 16):
        for x, y, l, w in [(track[0, 33] + i * 0.5, 0, 0.003, 10), (0, i * 0.5, 10, 0.003)]:
            target = i == 6 and l < 1
            mj.mjv_initGeom(
                sc.geoms[sc.ngeom],
                mj.mjtGeom.mjGEOM_BOX,
                [0.016 if target else l, w, 0.001],
                np.array([x, y, 0.001]),
                np.eye(3).flatten(),
                np.array([0.18, 0.98, 0.76, 1] if target else [0.27, 0.37, 0.44, 1], dtype=np.float32),
            )
            sc.ngeom += 1
    return Image.fromarray(viewer.render())


# ---------- 字幕与图形 ----------
def shade():
    y, x = np.ogrid[:H, :W]
    a = np.maximum(np.clip((210 - y) / 230, 0, 1), np.clip((y - 740) / 300, 0, 1))
    a = np.maximum(a, 0.9 * np.clip(1 - x / 1080, 0, 1))
    return Image.fromarray((a * 240).astype("uint8"))


mask = shade()
dark = Image.new("RGB", (W, H), navy)


def frame(t):
    if t < 4:
        im = shot(mix, 1 + t, 59 + 6 * t, 3.6 - 0.1 * t, 0.98)
    elif t < 10:
        im = shot(aug, t - 3, 112 - 5 * (t - 4), 3.9, 1.05)
    elif t < 18:
        im = dark.copy()
        for j, track in enumerate([base, aug]):
            clip = shot(track, (t - 10) * 1.125, 85, 3.25)
            im.paste(clip.resize((952, 536)), (968 * j, 240))
    elif t < 24:
        im = dark.copy()
    elif t < 34:
        u = t - 24
        im = shot(mix, min(9, u), 67 + u * 3, 4.08 + 0.2 * np.cos(u * 0.7))
    else:
        im = shot(mix, 4 + (t - 34) * 0.8, 106 - 3 * (t - 34), 4, 1.1)
    if t < 10 or t >= 34:
        im = Image.composite(dark, im, mask)
    dr = ImageDraw.Draw(im)
    dr.rectangle((85, 60, 98, 94), fill=mint)
    txt(dr, 119, 74, "PUSHMIMIC    /    G1     +     MUJOCO", 26)
    txt(dr, 1832, 74, "独立复现     /     仿真实验", 27, white, False, "rm")
    if t < 4:
        y = 380 + int(55 * (1 - ease(t / 0.6)))
        txt(dr, 84, y - 103, "15 kg    ×    15°", 46, mint)
        txt(dr, 78, y + 29, "PushMimic", 121)
        txt(dr, 83, y + 165, "G1 能把箱子推上坡吗？", 56)
    elif t < 10:
        txt(dr, 84, 287, "01    /    任务", 35, mint)
        txt(dr, 80, 408, "9 秒，推进 3 米", 76)
        txt(dr, 84, 524, "推箱时，策略无法直接读取", 42)
        txt(dr, 84, 586, "箱子的质量和坡度。", 42)
        for i in range(11):
            for j in range(16):
                x, y = 90 + 27 * j, 697 + 19 * i
                dr.rectangle((x, y, x + 18, y + 11), fill=mint if i * 16 + j < 100 * (t - 4) else "#455463")
        txt(dr, 84, 959, "5–15 kg    /    0–15°    /    176 种组合", 30)
    elif t < 18:
        txt(dr, 960, 164, "同一个策略，换个起姿会怎样？", 55, white, True, "mm")
        for j, (name, c) in enumerate([("统一起姿", orange), ("按质量和坡度选择起姿", mint)]):
            x = 476 + 968 * j
            txt(dr, x, 837, name, 42, c, True, "mm")
            if t >= 12:
                txt(dr, x, 939, ["291 / 528 次成功", "528 / 528 次成功"][j], 48, white, True, "mm")
        txt(
            dr,
            960,
            1023,
            "画面为 15 kg、15° 的一次回放（1.125 倍速）    /    统计覆盖全部工况与三个种子",
            26,
            white,
            False,
            "mm",
        )
    elif t < 24:
        txt(dr, 85, 222, "02    /    补充实验", 34, mint)
        txt(dr, 80, 352, "训练时，随机切换两种起姿", 76)
        p = ease((t - 18) / 1.45)
        dr.rectangle((90, 503, 1830, 573), fill="#324356")
        dr.rectangle((90, 503, 90 + 870 * p, 573), fill=orange)
        dr.rectangle((1830 - 870 * p, 503, 1830, 573), fill=mint)
        txt(dr, 90, 653, f"基础参考    {50 * p:.0f}%", 49, orange)
        txt(dr, 1830, 653, f"增强参考    {50 * p:.0f}%", 49, mint, True, "rm")
        if t >= 20:
            txt(dr, 90, 848, "保持奖励不变，再训练 2,400 次。", 50)
            txt(dr, 90, 944, "评测时，所有工况都从同一个姿态开始。", 39, white, False)
    elif t < 34:
        u = min(9, t - 24)
        dr.rectangle((72, 144, 536, 292), fill=navy)
        txt(dr, 96, 184, "混合重置    /    统一起姿", 32, mint)
        txt(dr, 96, 249, "15 kg     ·     15°     ·     原速", 32)
        dr.rectangle((72, 879, 1848, 1019), fill=navy)
        txt(dr, 106, 929, f"{u:.2f} s     /     9.00 s", 36)
        delta = mix[round(50 * u), 33] - mix[0, 33]
        txt(dr, 1814, 929, f"已推进  {delta:.2f} m      /      目标  3.00 m", 36, mint, True, "rm")
        dr.rectangle((106, 982, 1814, 991), fill="#39485a")
        dr.rectangle((106, 982, 106 + 1708 * np.clip(delta / 3, 0, 1), 991), fill=mint)
    else:
        txt(dr, 84, 251, "03    /    混合重置实验结果", 34, mint)
        txt(dr, 80, 383, "528 / 528", 109)
        txt(dr, 84, 514, "固定工况全部成功", 54)
        txt(dr, 84, 632, "但在推到一半时改变质量或坡度，", 37)
        txt(dr, 84, 703, "6 次测试只成功了 2 次。", 42, orange)
        txt(dr, 84, 907, "本地基线成功 525 / 528 次", 35)
        txt(dr, 84, 968, "未复现原论文报告的成功率增幅", 35)
    if t >= 39.5:
        im = Image.blend(im, dark, float(ease((t - 39.5) / 0.5)))
    return im


# ---------- 编码 ----------
try:
    if "--preview" in sys.argv:
        sheet = Image.new("RGB", (1280, 1080))
        for i, t in enumerate([1, 7, 14, 22, 30, 37]):
            pic = frame(t)
            sheet.paste(pic.resize((640, 360)), (640 * (i % 2), 360 * (i // 2)))
        sheet.save(out / "preview.jpg", quality=93)
    else:
        frame(2).save(out / "cover.jpg", quality=96)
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
            "1920x1080",
            "-r",
            "25",
            "-i",
            "-",
            "-i",
            str(out / "Slope.wav"),
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-threads",
            "6",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-movflags",
            "+faststart",
            str(out / "PushMimic.mp4"),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for k in range(1000):
                proc.stdin.write(frame(k / 25).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")
finally:
    viewer.close()
