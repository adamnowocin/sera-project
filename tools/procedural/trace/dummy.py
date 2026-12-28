"""Blurred layout for a new head pose: a rough 3D head at exact angles on the torso drawn by the code.

An image editor keeps the pose of any sharp picture it gets, so the pose goes in as this blurred layout (image 1) and the character as the sharp bust (image 2).
Usage: node ../poses.cjs DIR torso && python3 dummy.py DIR/torso.png OUT.png YAW PITCH [DX DY]   (the card is yaw 28, pitch 4; + turns away, + bows)"""
import sys

import cv2
import numpy as np

SKIN, HAIR, WHITE, IRIS, LASH, LIP = [np.array(c, float) for c in ((201, 224, 252), (84, 66, 59), (250, 250, 250), (170, 125, 95), (30, 22, 28), (110, 120, 190))]
PIVOT = np.array([0, -190.0, -55.0])
CARD = (28, 4)
NECK_X, NECK_Y = 262, 235
N, SIZE = 512, 900


def basis(yaw, pitch):
    y, p = np.radians(yaw), np.radians(pitch)
    f, s, u = np.array([-np.sin(y), 0, np.cos(y)]), np.array([np.cos(y), 0, np.sin(y)]), np.array([0, 1.0, 0])
    return np.array([s, u * np.cos(p) + f * np.sin(p), f * np.cos(p) - u * np.sin(p)])


def ellipsoid(p, c, r):
    c, r = np.array(c, float), np.array(r, float)
    q = (p - c) / r
    k = np.linalg.norm(q, axis=-1)
    return k * (k - 1) / (np.linalg.norm(q / r, axis=-1) + 1e-9)


def cone(p, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    h = np.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - h[..., None] * (b - a), axis=-1) - (ra + (rb - ra) * h)


def blend(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def render(yaw, pitch, dx=0, dy=0):
    B = basis(yaw, pitch)
    w = basis(*CARD).T @ PIVOT
    org = np.array([NECK_X + w[0] + dx, -NECK_Y + w[1] - dy, w[2]])
    X, Y = np.meshgrid(-125 + (np.arange(N) + 0.5) * SIZE / N, 95 - (np.arange(N) + 0.5) * SIZE / N)
    pos = np.stack([X, Y, np.full_like(X, 520.0)], -1)
    local = lambda q: (q - org) @ B.T + PIVOT
    world = lambda l: B.T @ (np.asarray(l, float) - PIVOT) + org
    right, left = world((120, 30, 52)), world((-146, 20, 75))
    root, top = world((0, 140, -195)), world((0, 172, -300))

    def parts(q):
        l = local(q)
        hair = blend(ellipsoid(l, (0, 20, -62), (150, 188, 152)), ellipsoid(l, (0, 62, 8), (174, 143, 166)), 30)
        box = np.abs(l - np.array([0, -190, 205])) - np.array([112, 205, 185])
        window = np.linalg.norm(np.maximum(box, 0), axis=-1) + np.minimum(box.max(-1), 0) - 12
        hair = np.maximum(np.maximum(hair, -window), -(l[..., 1] + 150 + 0.55 * (l[..., 2] + 60)))
        head = blend(blend(ellipsoid(l, (0, 10, -30), (140, 170, 148)), ellipsoid(l, (0, -60, 4), (124, 112, 106)), 26), ellipsoid(l, (0, -122, 14), (84, 96, 80)), 36)
        head = blend(head, cone(l, (0, -62, 108), (0, -104, 150), 5, 10), 14)
        ear = np.minimum(ellipsoid(l, (148, -62, -6), (16, 47, 30)), ellipsoid(l, (-148, -62, -6), (16, 47, 30)))
        locks = np.minimum(cone(q, right, right + [-38, -300, 0], 30, 4), cone(q, left, left + [58, -290, 0], 30, 5))
        tail = np.minimum(cone(q, root, top, 30, 44), cone(q, top, top + [92, -520, -40], 50, 46))
        return np.stack([head, ear, locks, tail, hair], -1)

    for _ in range(46):
        d = parts(pos).min(-1)
        pos[..., 2] -= np.where(d > 0.6, np.minimum(d * 0.95, 90), 0)
    d = parts(pos)
    solid, part, l = (d.min(-1) < 2) & (pos[..., 2] > -600), d.argmin(-1), local(pos)
    n = np.stack([parts(pos + e).min(-1) - parts(pos - e).min(-1) for e in np.eye(3) * 1.5], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
    s, u = l[..., 0], l[..., 1]
    col = np.broadcast_to(HAIR, X.shape + (3,)).copy()
    zigzag = np.abs((((s + 112) / 56) % 1) - 0.5) * 2
    face = (part == 0) & ~((u > -52 + 58 * zigzag - 20 * (s > 30)) & (u > -30))
    col[face | (part == 1)] = SKIN
    for x in (66, -66):
        e = (s - x) / 38
        col[face & (e**2 + ((u + 48) / 21) ** 2 < 1)] = WHITE
        col[face & (((s - x + 2) / 17) ** 2 + ((u + 48) / 21) ** 2 < 1)] = IRIS
        col[face & (e**2 + ((u + 40) / 22) ** 2 < 1.25) & (u > -34) & (u < -20) & (np.abs(e) < 1.1)] = LASH
        col[face & (np.abs(e) < 1) & (np.abs(u - 4 - 0.12 * np.sign(x) * (s - x)) < 4)] = LASH
    col[face & (np.abs(u + 154) < 2.5) & (np.abs(s) < 30)] = LASH
    col[face & (np.abs(u + 168) < 3) & (np.abs(s) < 14)] = LIP
    col[face & (np.linalg.norm(l - np.array([0, -104, 152]), axis=-1) < 14)] = SKIN * 0.8
    light = np.clip(0.8 + 0.24 * (n @ np.array([-0.3, 0.75, 0.6])), 0.62, 1.05)[..., None]
    rim = np.clip((n[..., 2] - 0.06) / 0.16, 0, 1)[..., None]
    return col * light * (0.25 + 0.75 * rim), solid


if __name__ == "__main__":
    torso, out, *v = sys.argv[1:]
    col, solid = render(*map(float, v))
    size = (2048, 2048)
    m = np.clip(cv2.GaussianBlur(cv2.resize(solid.astype(np.float32), size, interpolation=cv2.INTER_CUBIC), (0, 0), 2), 0, 1)[..., None]
    col[~solid] = np.array([218, 229, 233]) * 0.4
    head = cv2.resize(np.clip(col, 0, 255).astype(np.uint8), size, interpolation=cv2.INTER_CUBIC)
    im = (cv2.resize(cv2.imread(torso), size, interpolation=cv2.INTER_CUBIC) * (1 - m) + head * m).astype(np.uint8)
    im = cv2.GaussianBlur(im, (0, 0), 9)
    cv2.imwrite(out, cv2.addWeighted(im, 0.75, cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR), 0.25, 0))
