"""Reads line art as centrelines, so every contour is one unbroken stroke."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

Z = 4


def up(im):
    return cv2.bilateralFilter(cv2.resize(im, None, fx=Z, fy=Z, interpolation=cv2.INTER_CUBIC), 7, 18, 5)


def ridge(im):
    g = cv2.cvtColor(up(im), cv2.COLOR_BGR2GRAY).astype(np.float32)
    best = np.zeros_like(g)
    for s in (2.2, 3.4, 5.0):
        xx, yy, xy = (ndi.gaussian_filter(g, s, order=o) * s * s for o in ((0, 2), (2, 0), (1, 1)))
        best = np.maximum(best, (xx + yy) / 2 + np.sqrt(((xx - yy) / 2) ** 2 + xy**2))
    return best, g


def smooth(p, sigma):
    p = np.asarray(p, float)
    if len(p) < 5:
        return p
    s = min(sigma, len(p) / 5)
    q = np.pad(p, ((1, 1), (0, 0)), mode="edge")
    n = int(4 * s) + 1
    head, tail = 2 * p[0] - p[1 : n + 1][::-1], 2 * p[-1] - p[-n - 1 : -1][::-1]
    q = np.concatenate([head, p, tail])
    q = ndi.gaussian_filter1d(q, s, axis=0, mode="nearest")[len(head) : len(head) + len(p)]
    q[0], q[-1] = p[0], p[-1]
    return q


def resample(p, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    n = max(2, int(round(d[-1] / step)) + 1)
    u = np.linspace(0, d[-1], n)
    return np.stack([np.interp(u, d, p[:, i]) for i in (0, 1)], 1)


def spline(p, step=1.0):
    """Centripetal Catmull-Rom through the waypoints."""
    p = np.asarray(p, float)
    if len(p) == 2:
        return resample(p, step)
    q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    out = []
    for a, b, c, d in zip(q, q[1:], q[2:], q[3:]):
        k = np.sqrt([max(1e-3, np.hypot(*(v - u))) for u, v in ((a, b), (b, c), (c, d))])
        t0, t1, t2, t3 = 0, k[0], k[0] + k[1], k.sum()
        t = np.linspace(t1, t2, max(3, int(np.hypot(*(c - b)) * 3)))[:-1, None]
        A1, A2, A3 = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b, (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c, (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        B1, B2 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2, (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    return resample(np.concatenate(out + [p[-1:]]), step)


def closed(s, step=3.0):
    """A closed outline from "x,y" points; "!" marks a corner."""
    q = [(*(float(v) for v in w.rstrip("!").split(",")), w.endswith("!")) for w in s.split()]
    out = []
    for i, a in enumerate(q):
        b = q[(i + 1) % len(q)]
        o, c = a if a[2] else q[i - 1], b if b[2] else q[(i + 2) % len(q)]
        run = np.array([o[:2], a[:2], b[:2], c[:2]], float)
        t = np.linspace(0, 1, max(2, int(np.hypot(*(run[2] - run[1])) / step) + 1))[:-1, None]
        out.append(0.5 * (2 * run[1] + (run[2] - run[0]) * t + (2 * run[0] - 5 * run[1] + 4 * run[2] - run[3]) * t**2 + (3 * run[1] - run[0] - 3 * run[2] + run[3]) * t**3))
    return np.concatenate(out)


def fit(r, pts, reach=2.6, calm=9.0):
    """Slides a smooth curve sideways onto the nearest line centre; hidden parts stay where they were drawn."""
    runs, cur = [], [pts[0]]
    for q in pts[1:]:
        cur.append(q)
        if "!" in "".join(q[2:]):
            runs.append(cur)
            cur = [q]
    if len(cur) > 1:
        runs.append(cur)
    off = np.arange(-reach, reach + 0.01, 0.2)
    out = []
    for run in runs:
        p = spline([q[:2] for q in run])
        free = np.array([[*q[:2], "~" not in "".join(q[2:])] for q in run], float)
        ok = free[np.argmin(np.hypot(p[:, None, 0] - free[None, :, 0], p[:, None, 1] - free[None, :, 1]), 1), 2] > 0
        for _ in range(3):
            t = np.gradient(p, axis=0)
            n = np.stack([-t[:, 1], t[:, 0]], 1) / (np.hypot(*t.T)[:, None] + 1e-6)
            q = (p[:, None] + n[:, None] * off[None, :, None]) * Z
            v = ndi.map_coordinates(r, [q[..., 1], q[..., 0]], order=1, mode="nearest") * np.exp(-((off / reach) ** 2) * 0.9)
            v = ndi.gaussian_filter1d(v, 2.5, axis=0, mode="nearest")
            c = np.clip(v.max(1) / 30, 0, 1) ** 2 * ok + 1e-3
            s = min(calm, len(p) / 4)
            d = ndi.gaussian_filter1d(c * off[v.argmax(1)] * ok, s, mode="nearest") / ndi.gaussian_filter1d(c, s, mode="nearest")
            p = p + n * d[:, None]
        out.append(resample(smooth(p, 3.0), 3.0))
    return out


def auto(im, hi=26, lo=9, min_len=9):
    """Every line of the drawing as polylines, for the overlay and for minor folds and strands."""
    r, g = ridge(im)
    lab, n = ndi.label(r > lo, np.ones((3, 3)))
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[r > hi])] = True
    keep[0] = False
    sk = skeletonize(keep[lab])
    nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode="constant") - 1
    joint = sk & (nb > 2)
    seg, m = ndi.label(sk & ~cv2.dilate(joint.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool), np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndi.find_objects(seg), 1):
        ys, xs = np.where(seg[sl] == i)
        if len(ys) < 6:
            continue
        P = np.stack([xs + sl[1].start, ys + sl[0].start], 1)
        S = {tuple(p) for p in P}
        deg = [sum((x + a, y + b) in S for a in (-1, 0, 1) for b in (-1, 0, 1)) - 1 for x, y in P]
        cur = tuple(P[int(np.argmin(deg))])
        path = [cur]
        S.discard(cur)
        while True:
            nxt = [(cur[0] + a, cur[1] + b) for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)) if (cur[0] + a, cur[1] + b) in S]
            if not nxt:
                break
            cur = nxt[0]
            path.append(cur)
            S.discard(cur)
        out.append(np.array(path, float))
    out = link(out, r)
    return [resample(smooth(p, 7), 3.2 * Z) / Z for p in out if len(p) > min_len * Z]


def link(segs, r, gap=9.0):
    """Joins stroke ends that continue each other; the best aligned pair goes first."""
    segs = [s for s in segs]
    while True:
        ends = []
        for i, s in enumerate(segs):
            k = min(len(s) - 1, 18)
            ends.append((i, 0, s[0], (s[0] - s[k]) / (np.hypot(*(s[0] - s[k])) + 1e-6)))
            ends.append((i, 1, s[-1], (s[-1] - s[-1 - k]) / (np.hypot(*(s[-1] - s[-1 - k])) + 1e-6)))
        P, D = np.array([e[2] for e in ends]), np.array([e[3] for e in ends])
        V = P[None] - P[:, None]
        L = np.hypot(V[..., 0], V[..., 1])
        A = -(D @ D.T)
        U = np.einsum("ijk,ik->ij", V, D) / (L + 1e-6)
        ok = (L < gap * Z) & (A > 0.55) & ((U > 0.45) | (L < 4)) & ((U.T > 0.45) | (L < 4))
        idx = np.arange(len(ends)) // 2
        ok &= idx[None] != idx[:, None]
        sc = np.where(ok, L / (gap * Z) + 1.5 * (1 - A), 99)
        i, j = np.unravel_index(np.argmin(sc), sc.shape)
        if sc[i, j] >= 99:
            return segs
        a, b = segs[ends[i][0]], segs[ends[j][0]]
        a = a if ends[i][1] else a[::-1]
        b = b[::-1] if ends[j][1] else b
        n = int(np.hypot(*(b[0] - a[-1])))
        mid = np.linspace(a[-1], b[0], n + 1)[1:-1] if n > 1 else np.zeros((0, 2))
        new = np.concatenate([a, mid, b])
        drop = {ends[i][0], ends[j][0]}
        segs = [s for k, s in enumerate(segs) if k not in drop] + [new]
