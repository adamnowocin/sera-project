import subprocess
import sys

import numpy as np
from scipy.signal import butter, sosfilt

SR = 48000
DUR = 25.0
VOICE, OUT = sys.argv[1:3]
rng = np.random.default_rng(3)
mix = np.zeros((int(SR * DUR), 2))


def add(sig, at, gain=1.0, pan=0.0):
    i = int(at * SR)
    sig = sig[: len(mix) - i]
    mix[i : i + len(sig), 0] += sig * gain * np.sqrt((1 - pan) / 2)
    mix[i : i + len(sig), 1] += sig * gain * np.sqrt((1 + pan) / 2)


def tone(d):
    return np.arange(int(SR * d)) / SR


def band(sig, lo, hi):
    return sosfilt(butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), sig)


def bell(f, d, decay):
    t = tone(d)
    return sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * decay * (1 + 0.5 * i)) for i, (r, a) in enumerate([(1, 1), (2.76, 0.5), (5.4, 0.28), (8.9, 0.12)]))


def swell(t, a, b, c, d):
    return np.interp(t, [a, b, c, d], [0, 1, 1, 0])


t = tone(DUR)
add(band(rng.normal(size=len(t)), 90, 420), 0, 0.022)
hum = sum(np.sin(2 * np.pi * f * t + 1.5 * np.sin(2 * np.pi * r * t)) for f, r in [(392, 0.31), (587.3, 0.23), (880, 0.41)])
add(hum * swell(t, 0, 0.8, 3.95, 4.02) * (1 + 0.8 * np.clip((t - 2.6) / 1.4, 0, 1) * np.sin(2 * np.pi * 17 * t)), 0, 0.022, -0.2)
for at in [2.95, 3.2, 3.42, 3.6, 3.72, 3.82, 3.9]:
    add(band(rng.normal(size=2400), 2500, 9000) * np.exp(-tone(0.05) * 90), at, 0.35, -0.2)
crack = rng.normal(size=SR // 2) * np.exp(-tone(0.5) * 16)
add(band(crack, 900, 11000), 4.0, 0.75, -0.2)
for _ in range(26):
    add(bell(rng.uniform(2200, 6200), 0.7, rng.uniform(9, 18)), 4.0 + rng.uniform(0, 0.12), 0.03, rng.uniform(-0.5, 0.2))
for _ in range(46):
    add(bell(rng.uniform(2600, 7400), 0.4, rng.uniform(16, 32)), 4.5 + rng.gamma(2, 0.16), rng.uniform(0.012, 0.04), rng.uniform(-0.6, 0.2))
for a, b in [(5.86, 6.42), (6.5, 6.86), (6.94, 7.4), (7.72, 8.2)]:  # WORDS in act.js
    d = tone(b - a)
    add(band(rng.normal(size=len(d)), 1800, 6500) * (0.25 + 0.75 * np.abs(np.cos(d * 27)) ** 1.5) * np.minimum(1, np.minimum(d, b - a - d) * 60), a, 0.085, 0.05)
    add(band(rng.normal(size=1900), 300, 1600) * np.exp(-tone(1900 / SR) * 130), a, 0.12, 0.05)
for at, g in [(4.02, 0.05), (16.3, 0.025), (18.95, 0.022)]:
    d = tone(0.45)
    add(band(rng.normal(size=len(d)), 350, 2200) * np.sin(np.pi * d / 0.45) ** 2, at, g, 0.35)
for i in range(34):
    add(bell(rng.uniform(2400, 5200), 0.5, rng.uniform(10, 20)), 0.05 + 1.5 * rng.uniform(0, 1) ** 1.3, rng.uniform(0.005, 0.014), rng.uniform(-0.6, 0.1))
boom = tone(1.1)
add(np.sin(2 * np.pi * (46 * boom + 26 * (1 - np.exp(-boom * 9)) / 9)) * np.exp(-boom * 5), 4.0, 0.3, -0.1)
rush = tone(1.5)
add(band(rng.normal(size=len(rush)), 700, 5200) * np.interp(rush, [0, 1.25, 1.5], [0, 1, 0]) ** 2, 16.6, 0.075, -0.25)
for i in range(60):
    add(bell(rng.uniform(1900, 6000), 0.6, rng.uniform(9, 18)), 16.7 + 2.6 * rng.uniform(0, 1), rng.uniform(0.004, 0.013), rng.uniform(-0.6, 0.3))
chime = tone(3.2)
add(sum(np.sin(2 * np.pi * f * chime) * np.exp(-chime * 1.6) for f in [1046.5, 1568, 2093]), 18.95, 0.03, -0.2)
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", VOICE, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"], capture_output=True, check=True).stdout
voice = np.frombuffer(raw, np.float32).astype(float)
voice *= 0.09 / np.sqrt(np.mean(voice[np.abs(voice) > 0.01] ** 2))
add(voice, 9.1, 1.35, 0.35)
for i, f in enumerate([523.25, 659.26, 783.99, 987.77, 1174.7, 1568]):
    add(bell(f, 3.5, 1.5), 16.65 + i * 0.13, 0.055, -0.3 + i * 0.08)
pad = sum(np.sin(2 * np.pi * f * t + 0.8 * np.sin(2 * np.pi * 0.2 * t + f)) for f in [261.63, 392, 493.88, 587.33])
add(pad * swell(t, 16.5, 19.2, 23.4, 24.9), 0, 0.03)
add(band(rng.normal(size=len(t)), 1500, 6000) * swell(t, 17, 18.3, 19.5, 22), 0, 0.012, -0.2)
wet = np.zeros_like(mix)
for ms, g in [(37, 0.16), (61, 0.13), (97, 0.1), (149, 0.07), (211, 0.05)]:
    n = int(SR * ms / 1000)
    wet[n:] += mix[:-n, ::-1] * g
mix = np.tanh(mix + wet)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-", "-af", "loudnorm=I=-18:TP=-2:LRA=11,aresample=48000", OUT], input=mix.astype(np.float32).tobytes(), check=True)
