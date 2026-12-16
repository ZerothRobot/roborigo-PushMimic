# Copyright (c) 2026-2027 zh
"""
内容：合成四十秒的立体声电子配乐，节拍与推箱剪辑对齐。
用法：python media/score.py
"""

from pathlib import Path

import numpy as np
from scipy.io.wavfile import write
from scipy.signal import butter, sosfilt

out = Path("runs/film")
out.mkdir(exist_ok=True, parents=True)
rate = 48000
mix = np.zeros((rate * 40, 2))
rng = np.random.default_rng(12)
pi = np.pi
s = np.sin


def add(start, wave, pan=0.5):
    offset = int(start * rate)
    view = mix[offset : offset + len(wave)]
    view += wave[: len(view), None] * np.sqrt([1 - pan, pan])


def time(n):
    return np.arange(int(n * rate)) / rate


def tone(start, key, duration, amp, pan, mode):
    t = time(duration)
    w = 2 * pi * 440 * 2 ** ((key - 69) / 12) * t
    if mode == "pad":
        wave = (s(w) + s(w * 1.003) + 0.24 * s(2 * w)) * np.minimum(t * 4, 1) * np.exp(-0.7 * t)
    elif mode == "bass":
        wave = (s(w) + 0.32 * s(2 * w) + 0.11 * s(3 * w)) * np.exp(-3 * t)
    else:
        wave = s(w + 1.4 * s(2 * w) * np.exp(-18 * t)) * np.exp(-6 * t)
    wave *= amp * np.clip(np.minimum(t * 150, (duration - t) * 15), 0, 1)
    add(start, wave, pan)
    if mode == "bell":
        add(start + 0.375, wave * 0.31, 1 - pan)
        add(start + 0.75, wave * 0.13, pan)


# ---------- 和声与节奏 ----------
for bar in range(20):
    root, chord = [(38, [53, 57, 60, 64]), (34, [53, 57, 62, 65]), (41, [53, 57, 60, 67]), (36, [52, 55, 62, 67])][
        bar % 4
    ]
    if bar == 19:
        root, chord = 38, [53, 57, 62, 64]
    a = bar * 2
    for i, key in enumerate(chord):
        tone(a, key, 2.8, 0.058, [0.15, 0.7, 0.32, 0.85][i], "pad")
    for j in [0, 3, 6] if 5 <= bar < 9 else [0, 1, 3, 4, 6, 7]:
        tone(
            a + j / 4,
            chord[[1, 3, 2, 0, 2, 1, 3, 2][j]] + 12,
            1.2,
            0.14 if j % 2 == 0 else 0.093,
            0.27 + 0.46 * (j % 2),
            "bell",
        )
    for j in [0] if bar in (8, 11, 19) else [0, 0.75, 1, 1.625]:
        tone(a + j, root + (12 if j == 1.625 else 0), 0.36, 0.34, 0.5, "bass")
    for b in range(4):
        if bar in (8, 11, 19) and b > 0:
            continue
        t = time(0.42)
        if b % 2 == 0 or 12 <= bar < 17:
            add(a + b / 2, 0.76 * s(2 * pi * (51 * t + 2.4 * (1 - np.exp(-44 * t)))) * np.exp(-11 * t))
        if b % 2:
            n = rng.normal(size=len(t))
            add(a + b / 2, (0.17 * np.diff(n, prepend=0) + 0.22 * s(2 * pi * 182 * t)) * np.exp(-24 * t))
        t = time(0.096)
        add(
            a + b / 2 + 0.25,
            0.073 * np.diff(rng.normal(size=len(t)), prepend=0) * np.exp(-52 * t),
            0.28 + 0.44 * (b % 2),
        )

# ---------- 转场与母带 ----------
for cut in (4, 10, 18, 24, 34):
    t = time(1.5)
    noise = sosfilt(butter(2, [1200, 6200], fs=rate, btype="bandpass", output="sos"), rng.normal(size=len(t)))
    add(cut - 1, 0.24 * noise * np.where(t < 1, t**3, np.exp(-9 * (t - 1))), 0.6)
mix = np.tanh(mix * 1.45)
mix[-rate:] *= np.linspace(1, 0, rate)[:, None]
write(out / "Slope.wav", rate, (mix / np.abs(mix).max() * 22000).astype(np.int16))
