"""How close the drawn head is to the reference drawings. Usage: node ../poses.cjs DIR && python3 compare.py DIR"""
import pathlib
import sys

import cv2
import numpy as np

DIR = pathlib.Path(__file__).resolve().parents[3] / "assets/characters/sera_head_keys"
COLLAR = {"turn": 800, "turn_up": 790, "down": 1130, "half_down": 900}
PAPER = np.float32([218, 229, 233])


def ink(im):
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    return (cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((13, 13))) - g > 26) & (g < 75)


def body(im):
    return np.abs(cv2.GaussianBlur(im, (0, 0), 2).astype(np.float32) - PAPER).max(2) > 28


out = pathlib.Path(sys.argv[1])
rows = []
for name, end in COLLAR.items():
    ref = cv2.resize(cv2.imread(str(DIR / f"{name}.jpg")), (1800, 1800), interpolation=cv2.INTER_AREA)
    im = cv2.imread(str(out / f"{name}.png"))
    far = cv2.distanceTransform((~ink(ref)).astype(np.uint8), cv2.DIST_L2, 5)[:end][ink(im)[:end]] / 2
    a, b = body(ref)[:end], body(im)[:end]
    print(f"{name:10s} lines: median {np.median(far):.1f} px, within 3 px {np.mean(far < 3):.0%} | silhouette overlap {(a & b).sum() / (a | b).sum():.3f}")
    rows.append(np.vstack([cv2.resize(v[30:1430, 120:1330], (605, 700), interpolation=cv2.INTER_AREA) for v in (ref, im)]))
cv2.imwrite(str(out / "compare.jpg"), np.hstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
