"""Key poses of the head: the same named lines, moved to where the reference drawings have them.

Landmarks bend the card's lines into the pose, then every line slides onto the drawn line. All poses keep the same number of points, so the renderer can blend between them."""
import pathlib

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import PchipInterpolator, RBFInterpolator

import head_def as H
import lines as L
import pose_def as P
import rig

DIR = pathlib.Path(__file__).resolve().parents[3] / "assets/characters/sera_head_keys"
BOX = (-60, -70, 700, 730)
K = 2048 / 900


def picture(name):
    m = np.float64([[K, 0, (BOX[0] + 125) * K], [0, K, (BOX[1] + 95) * K]])
    im = cv2.GaussianBlur(cv2.imread(str(DIR / f"{P.REF[name]}.jpg")), (0, 0), 0.8)
    return cv2.warpAffine(im, m, BOX[2:], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def pairs(s):
    a = np.array([[[float(v) for v in e.split(",")] for e in q.split(">")] for q in s.split()])
    return a[:, 0], a[:, 1]


def field(src, dst, smooth=0.0):
    src, i = np.unique(np.round(src, 2), axis=0, return_index=True)
    f = RBFInterpolator(src, dst[i] - src, kernel="thin_plate_spline", smoothing=smooth)
    return lambda p: np.asarray(p, float) + f(np.asarray(p, float))


def traced(s, c):
    """A line given in the pose, with as many points as the card's line c."""
    q = [[[float(v) for v in e.split(",")] for e in w.split(">")] for w in s.split()]
    way = np.array([w[-1] for w in q])
    fine = L.spline(way, 0.25)
    pos = np.r_[0, np.cumsum(np.hypot(*np.diff(fine, axis=0).T))]
    along = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    pins = [(0, 0)] + [(along[np.hypot(*(c - w[0]).T).argmin()], pos[np.hypot(*(fine - w[1]).T).argmin()]) for w in q if len(w) == 2] + [(along[-1], pos[-1])]
    pins = [p for i, p in enumerate(pins) if i in (0, len(pins) - 1) or (p[0] > pins[i - 1][0] + 1 and p[1] > pins[i - 1][1] + 0.5 and p[0] < along[-1] - 1 and p[1] < pos[-1] - 0.5)]
    u = PchipInterpolator(*np.array(pins).T)(along) if len(pins) > 2 else along * pos[-1] / along[-1]
    return np.stack([np.interp(u, pos, fine[:, i]) for i in (0, 1)], 1)


def shown(s, c):
    """1 where the card's line is drawn, 0 where it was marked as hidden."""
    q = rig.pts(s)
    w = np.array([p[:2] for p in q])
    vis = np.array(["~" not in "".join(p[2:]) for p in q], float)
    return vis[np.hypot(c[:, None, 0] - w[None, :, 0], c[:, None, 1] - w[None, :, 1]).argmin(1)]


def slide(r, p, reach, soft, ok=1.0):
    """Moves a curve sideways onto the drawn line without changing its number of points."""
    p = p.copy()
    off = np.arange(-reach, reach + 0.01, 0.25)
    for k in range(4):
        R = reach * (1 - 0.18 * k)
        t = np.gradient(ndi.gaussian_filter1d(p, 1.0, axis=0, mode="nearest"), axis=0)
        n = np.stack([-t[:, 1], t[:, 0]], 1) / (np.hypot(*t.T)[:, None] + 1e-6)
        q = (p[:, None] + n[:, None] * off[None, :, None] - np.array(BOX[:2])) * L.Z
        v = ndi.map_coordinates(r, [q[..., 1], q[..., 0]], order=1, mode="nearest") * np.exp(-((off / R) ** 2) * 1.2)
        v = ndi.gaussian_filter1d(v, 1.2, axis=0, mode="nearest")
        c = np.clip(v.max(1) / 30, 0, 1) ** 2 * ok + 2e-3
        s = min(soft, len(p) / 5)
        d = ndi.gaussian_filter1d(c * ok * off[v.argmax(1)], s, mode="nearest") / ndi.gaussian_filter1d(c, s, mode="nearest")
        p = p + n * d[:, None]
    return L.smooth(p, 1.6)


def build(name, C, data):
    """C: the card's curves by name. data: the card's rig layers. Returns the same layers as point offsets, plus the curves for a check."""
    r, _ = L.ridge(picture(name))
    free, out, D = set(P.FREE[name].split()), {}, {}
    warp = {}
    for lay, d in H.LAYERS.items():
        a, b = pairs(P.PAIRS[name][lay])
        line = np.concatenate([C[k] for k in d["lines"]])
        on = np.array([np.hypot(*(line - p).T).min() < 7 for p in a])
        warp[lay] = field(a[on], b[on], smooth=0.5)
    for lay, d in H.LAYERS.items():
        for k in d["lines"]:
            t = P.TRACED.get(name, {}).get(k)
            q = traced(t, C[k]) if t else warp[lay](C[k])
            ok = shown(H.LINES[k], C[k]) * (np.clip((P.TAIL_END[name] - q[:, 1]) / 12, 0, 1) if lay == "tail" else 1)
            D[k] = q if k in free else slide(r, q, 2.5 if t else 4.5, 3.5, ok)
    rig.weld(D, {k: H.LINES[k] for k in D})
    for lay, d in H.LAYERS.items():
        ks = [k for k in d["lines"] if len(C[k]) > 1]
        a, b = np.concatenate([C[k][::2] for k in ks]), np.concatenate([D[k][::2] for k in ks])
        if lay == "neck":
            a, b = np.concatenate([a, C["jaw"][::3]]), np.concatenate([b, D["jaw"][::3]])
        ja, jb = pairs(P.PAIRS[name][lay])
        hidden = [i for i, p in enumerate(ja) if np.hypot(*(a - p).T).min() > 7]
        near = field(np.concatenate([a, ja[hidden]]), np.concatenate([b, jb[hidden]]), smooth=1.0)
        tone = P.TONES.get(name, {}).get(lay)
        tone = field(*pairs(tone), smooth=1.0) if tone else field(ja, jb, smooth=20.0) if lay == "tail" else near
        src = data[lay]
        sh = [rig.shape(s, D, near) for s in d["shapes"]]
        diff = lambda p, q: [int(round(v * 10)) for v in (np.asarray(q, float) - np.reshape(p, (-1, 2))).ravel()]
        out[lay] = dict(
            shape=[diff(p, q) for p, q in zip(src["shape"], sh)],
            fills=[[diff(p, tone(np.reshape(p, (-1, 2)))) for p in polys] for _, polys in src["fills"]],
            lines=[diff(l[4], D[l[0]]) for l in src["lines"]],
        )
    return out, D


def between(name, C, D, base, keys):
    """A correction for half-way between poses: how far the lines traced there are from the plain blend of the key poses."""
    lay, mix = P.BETWEEN[name]
    d, src = H.LAYERS[lay], base[lay]
    blend = {k: C[k] + sum(v * (D[p][k] - C[k]) for p, v in mix.items()) for k in d["lines"]}
    move = {k: traced(P.TRACED[name][k], C[k]) if k in P.TRACED[name] else None for k in blend}
    fixed = [k for k in blend if move[k] is not None]
    ends = np.float64([[float(v) for v in q.split(",")] for q in P.STILL[name].split()])
    f = RBFInterpolator(np.concatenate([blend[k][::2] for k in fixed if k not in P.NEW_ONLY] + [ends]), np.concatenate([(move[k] - blend[k])[::2] for k in fixed if k not in P.NEW_ONLY] + [ends * 0]), kernel="thin_plate_spline", smoothing=20.0)
    move = {k: blend[k] + ndi.gaussian_filter1d(f(blend[k]), 6, axis=0, mode="nearest") if q is None else q for k, q in move.items()}
    pt = lambda p: np.reshape(p, (-1, 2)).astype(float)
    mid = lambda p, get: pt(p) + sum(v * pt(get(keys[n][lay])) / 10 for n, v in mix.items())
    out = lambda q: [int(round(v * 10)) for v in q.ravel()]
    shapes = [mid(p, lambda K: K["shape"][i]) for i, p in enumerate(src["shape"])]
    outline = [rig.shape(s, move, lambda p: np.full_like(p, np.nan)) for s in d["shapes"]]
    return {lay: dict(
        shape=[out(np.where(np.isnan(o), f(m), o - m)) for o, m in zip(outline, shapes)],
        fills=[[out(f(mid(p, lambda K: K["fills"][i][j]))) for j, p in enumerate(polys)] for i, (_, polys) in enumerate(src["fills"])],
        lines=[out(move[l[0]] - blend[l[0]]) for l in src["lines"]],
    )}


def sheet(name, D, f, z=3):
    im = picture(name)
    c = (cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) * 0.5 + 125).astype(np.uint8)
    for k, p in D.items():
        cv2.polylines(c, [np.int32((p - BOX[:2]) * z * 8)], False, (200, 80, 0) if k in P.FREE[name].split() else (0, 0, 230), 1, cv2.LINE_AA, 3)
    cv2.imwrite(f, c)
