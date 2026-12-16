# Copyright (c) 2026-2027 zh
"""
内容：用 G1 仿真记录制作横屏短片、预览和封面。
用法：MUJOCO_GL=egl python -m media.film
"""

import argparse
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont
from pushmimic.g1.model import build

parser = argparse.ArgumentParser()
parser.add_argument("--lang", choices=("zh", "en"), default="zh")
parser.add_argument("--preview", action="store_true")
args = parser.parse_args()
english = args.lang == "en"
suffix = "-en" if english else ""
out = Path("runs/film")
white = "#ffffff"
W, H = 1920, 1080


@lru_cache(None)
def font(size, bold):
    style = "Bold" if bold else "Regular"
    if english:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/liberation/LiberationSans-{style}.ttf", size)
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
# ---------- 相机和接触阴影 ----------
m.geom("floor").rgba[3] = 0
m.geom(m.ngeom - 1).rgba[:] = [0.06, 0.49, 0.9, 1]
m.vis.headlight.ambient[:] = 0.65
m.vis.headlight.diffuse[:] = 0.62
blue, ink, gray = "#0878d8", "#19191c", "#68686d"
with np.load("runs/mixed/grid.npz") as records:
    tracks = records["state"]
    cases = records["cases"]
cam = mj.MjvCamera()
viewer = mj.Renderer(m, height=H, width=W)
small = mj.Renderer(m, height=270, width=480)


@lru_cache(None)
def shadow(width, height, slope):
    y, x = np.ogrid[-1 : 1 : complex(height), -1 : 1 : complex(width)]
    return Image.fromarray((255 - 106 * np.exp(-5 * (x * x + y * y))).astype("uint8")).rotate(
        slope, expand=True, fillcolor=255
    )


def shot(track, sec, angle=84, dist=4.1, slope=15, tiny=False):
    view = small if tiny else viewer
    w, h = (480, 270) if tiny else (W, H)
    d.qpos[:] = track[min(450, round(50 * sec)), 1:40]
    mj.mj_forward(m, d)
    cam.azimuth, cam.elevation = angle, -10
    cam.distance = max(dist, 1.35 * np.linalg.norm(d.qpos[:2] - d.qpos[32:34]) + 1.6)
    cam.lookat[:] = [(d.qpos[0] + d.qpos[32]) * 0.5, 0, 0.69]
    view.update_scene(d, camera=cam)
    for camera in view.scene.camera:
        r = np.deg2rad(slope)
        camera.up[:] = camera.up * np.cos(r) + np.cross(camera.forward, camera.up) * np.sin(r)
    camera = mj.mjv_averageCamera(*view.scene.camera)
    up, fwd = camera.up, camera.forward
    right = np.cross(fwd, up)
    screen = Image.new("L", (w, h), 255)
    for x, y, size in [(d.qpos[32], d.qpos[33], 1.6), (d.qpos[0], d.qpos[1], 1.15)]:
        v = np.array([x, y, 0]) - camera.pos
        scale = h / (2 * np.tan(np.deg2rad(m.vis.global_.fovy / 2)) * np.dot(v, fwd))
        cx, cy = w / 2 + np.dot(v, right) * scale, h / 2 - np.dot(v, up) * scale
        blur = shadow(round(scale * size / 6) * 6, round(scale * 0.40 / 4) * 4, slope)
        layer = Image.new("L", (w, h), 255)
        layer.paste(blur, (round(cx - blur.width / 2), round(cy - blur.height / 2)))
        screen = ImageChops.darker(screen, layer)
    obj = Image.fromarray(view.render())
    alpha = obj.convert("L").point([0] + [255] * 255)
    return Image.composite(obj, screen.convert("RGB"), alpha)


# ---------- 分镜与动效 ----------
def center(im, s, y, size, color=ink, x=960, progress=1):
    if progress <= 0:
        return
    k = ease(progress)
    rgb = tuple(round(255 + (int(color[i : i + 2], 16) - 255) * k) for i in (1, 3, 5))
    txt(ImageDraw.Draw(im), x, y + round(35 * (1 - k)), s, size, rgb, True, "mm")


def caption(zh, en):
    return en if english else zh


def frame(t):
    im = Image.new("RGB", (W, H), "white")
    if t < 4:
        im = shot(mix, t + 1, 48 + 39 * ease(t / 3.7), 4.5 + 0.45 * ease(t / 2))
        center(im, "PushMimic", 103, 118, progress=t * 3)
        center(
            im,
            caption("15 kg 的箱子，15° 的坡。", "Can G1 push 15 kg up a 15° ramp?"),
            951,
            60,
            blue,
            progress=(t - 0.54) * 3,
        )
        if english:
            center(im, "Unitree G1   ·   MuJoCo simulation", 1030, 34, gray, progress=(t - 0.7) * 3)
    elif t < 10:
        u = t - 4
        for j in range(3):
            for i in range(4):
                index = (0, 3, 7, 10)[i] * 16 + j * 7 + (j == 2)
                q = ease((u - 0.075 * (j * 4 + i)) / 0.5)
                if q == 0:
                    continue
                clip = shot(tracks[:, index], u + 0.3, 84, 3.45, int(cases[index, 1]), True)
                tw, th = round(454 * q), round(256 * q)
                if th > 0:
                    im.paste(clip.resize((tw, th)), (240 + 480 * i - tw // 2, 285 + 246 * j - th // 2))
        center(im, caption("换个重量，再换个坡度。", "One policy. 11 box weights. 16 slopes."), 85, 76)
        center(
            im,
            f"{round(176 * ease((u - 0.6) / 1.5))} " + caption("种组合", "combinations"),
            986,
            74,
            blue,
            progress=(u - 0.6) * 3,
        )
        if english:
            center(im, "5–15 kg    ·    0–15°", 1050, 34, gray, progress=(u - 1) * 3)
    elif t < 18:
        u = t - 10
        center(
            im,
            caption("同一个策略，两种起姿。", "Same policy. Different starting poses."),
            126,
            88,
            progress=u * 3,
        )
        for i, track in enumerate((base, aug)):
            x = 480 + 960 * i
            im.paste(shot(track, u * 1.125, 88, 3.3).resize((960, 540)), (960 * i, 238))
            center(
                im,
                [caption("统一起姿", "One fixed pose"), caption("按工况起姿", "Pose matched to mass and slope")][
                    i
                ],
                818,
                49,
                gray,
                x,
            )
            center(im, ["291 / 528", "528 / 528"][i], 931, 86, [ink, blue][i], x, (u - 1.3 - 0.3 * i) * 2)
        center(
            im,
            caption(
                "仿真成功次数    ·    176 种组合 × 3 个随机种子",
                "Successful pushes in simulation   ·   176 conditions × 3 seeds",
            ),
            1032,
            35 if english else 27,
            gray,
        )
    elif t < 24:
        u = t - 18
        center(im, caption("训练时，两种起姿各占一半。", "What if we train with both?"), 135, 80, progress=u * 2)
        for i, track in enumerate((base, aug)):
            x = 480 + 960 * i
            im.paste(shot(track, 0, 80 + u * 2, 3.6).resize((960, 540)), (960 * i, 223))
            p = ease((u - 0.4) / 1.5)
            center(
                im,
                [caption("基础参考", "Standard starting pose"), caption("增强参考", "Pose matched to mass and slope")][i],
                792,
                43,
                gray,
                x,
            )
            center(im, f"{round(100 - 50 * p) if i else round(50 * p)}%", 901, 92, [ink, blue][i], x)
        dr = ImageDraw.Draw(im)
        dr.rounded_rectangle((190, 1000, 1730, 1021), 10, fill=blue)
        if p > 0:
            dr.rounded_rectangle((190, 1000, 190 + 770 * p, 1021), 10, fill=ink)
    elif t < 34:
        u = min(9, t - 24)
        im = shot(mix, u, 70 + 22 * ease(u / 8), 5.2)
        center(im, caption("统一起姿，推上 15° 斜坡。", "Same fixed start. Now watch G1 push."), 106, 76)
        delta = mix[round(50 * u), 33] - mix[0, 33]
        center(im, f"{delta:.2f} m", 910, 94, blue)
        center(
            im,
            caption(
                f"G1 仿真    ·    15 kg    ·    原速 {u:.2f} s",
                f"MuJoCo   ·   15 kg   ·   15°   ·   Real time   ·   {u:.2f} s",
            ),
            1020,
            32,
            gray,
        )
    else:
        u = t - 34
        if u < (4 if english else 4.5):
            center(im, caption("混合重置训练后的 G1", "After mixed-reset training"), 118, 61, progress=u * 3)
            center(im, "528 / 528", 363, 200, blue, progress=(u - 0.2) * 2)
            center(im, caption("固定工况推箱成功次数", "successful pushes under fixed conditions"), 559, 52, gray)
            center(
                im,
                caption("推到一半改变箱重或坡度", "When mass or slope changed mid-push"),
                759,
                47,
                ink,
                progress=(u - 1) * 2,
            )
            center(im, caption("2 / 6 次成功", "2 of 6 pushes succeeded"), 881, 74, blue, progress=(u - 1.3) * 2)
        else:
            center(im, "PushMimic", 491, 135, progress=(u - (4 if english else 4.5)) * 4)
            center(
                im,
                caption("Unitree G1    /    MuJoCo", "github.com/Lain-Ego0/PushMimic"),
                654,
                45,
                gray,
                progress=(u - (4.1 if english else 4.6)) * 4,
            )
            if english:
                center(im, "Independent reproduction   ·   Code and pretrained weights", 349, 40, blue, progress=(u - 4) * 4)
    return im


# ---------- 编码 ----------
try:
    if args.preview:
        sheet = Image.new("RGB", (1280, 1080))
        for i, t in enumerate([2, 7, 14, 22, 30, 37]):
            pic = frame(t)
            sheet.paste(pic.resize((640, 360)), (640 * (i % 2), 360 * (i // 2)))
        sheet.save(out / f"preview{suffix}.jpg", quality=93)
    else:
        frame(2).save(out / f"cover{suffix}.jpg", quality=96)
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
            str(out / f"PushMimic{suffix}.mp4"),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for k in range(1000):
                proc.stdin.write(frame(k / 25).tobytes())
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Encoding failed")
finally:
    small.close()
    viewer.close()
