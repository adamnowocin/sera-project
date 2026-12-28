"""Builds rig layers from line definitions: smooth fills without ink, plus one continuous stroke per line."""
import hashlib
import json
import pathlib
import tempfile

import cv2
import numpy as np
from scipy import ndimage as ndi

import lines as L
import segment as S

Z = L.Z


def pts(s):
    out = []
    for q in s.split():
        f = "".join(c for c in q if c in "!~=")
        x, y = q.rstrip("!~=").split(",")
        out.append((float(x), float(y), f) if f else (float(x), float(y)))
    return out


def shape(parts, C, at=lambda p: p):
    """Joins named lines head to tail: "-name" runs backwards, "name@a:b" is a part, "x,y" a hidden join, moved by at()."""
    out = []
    for p in parts:
        if p[0] == "=" or p[0].isdigit():
            out.append(at(np.array([pts(p.lstrip("="))[0][:2]])))
            continue
        name, _, cut = p.lstrip("-").partition("@")
        c = C[name]
        if cut:
            u, v = (float(q) for q in cut.split(":"))
            c = c[int(u * len(c)) : max(int(u * len(c)) + 2, int(np.ceil(v * len(c))))]
        out.append(c[::-1] if p[0] == "-" else c)
    return np.concatenate(out)


def tones(b, mask, names, ink, extra=None, sigma=1.1):
    """Flat colour areas of a layer; ink and foreign colours are replaced by the nearest valid tone."""
    ys, xs = np.where(mask)
    c = np.s_[max(0, ys.min() - 8) : ys.max() + 9, max(0, xs.min() - 8) : xs.max() + 9]
    full, b, mask, ink = np.full(mask.shape, -9, np.int16), b[c], mask[c], ink[c]
    lab = S.classify(b, names, extra=[h for n in S.NAMES if n not in names for h in S.PAL[n]])
    if extra is not None:
        lab = extra(lab, b)
    known = cv2.erode(((lab >= 0) & mask & ~ink).astype(np.uint8), S.disk(2)).astype(bool)
    lab = S.nearest(lab, known)[0]
    ids = [S.ID[n] for n in names]
    votes = np.stack([cv2.GaussianBlur((lab == i).astype(np.float32), (0, 0), sigma * Z) for i in ids])
    lab = np.array(ids)[votes.argmax(0)]
    full[c] = S.despeckle(np.where(mask, lab, -9), 14)
    return full


AREA = {"hairD": 45, "hairH": 15, "coatS": 110, "shirtS": 40, "skinS": 14}
SOFT = {"coat": 2.6, "shirt": 2.0}


def fills(lab, mask, names, base, off=(0, 0)):
    out = []
    for n in names:
        if n == base:
            continue
        m = (lab == S.ID[n]) & mask
        q = S.paths(m, area=AREA.get(n, 12), sigma=4, eps=0.5, off=off)
        if q:
            out.append([n, q])
    return out


def raster(shp, polys):
    m = np.zeros(shp, np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(p * Z * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return m.astype(bool)


def strokes_mask(shp, curves, r):
    m = np.zeros(shp, np.uint8)
    for c in curves:
        cv2.polylines(m, [np.round(c * Z * 16).astype(np.int32)], False, 1, max(1, int(round(2 * r * Z))), cv2.LINE_8, 4)
    return m.astype(bool)


def flat(p, nd=2):
    return [round(float(v), nd) for v in np.asarray(p).ravel()]


def prep(im):
    f = pathlib.Path(tempfile.gettempdir()) / f"rig_{hashlib.sha1(im.tobytes()).hexdigest()[:12]}.png"
    if not f.exists():
        cv2.imwrite(str(f), S.prep(im, 3, 2))
    return cv2.imread(str(f))


def build(im, defs, widths, layers, fix=None, fine=None, origin=(0, 0), reach=2.6):
    o = np.array(origin, float)
    r, _ = L.ridge(im)
    b = prep(im)
    C = {}
    for k, s in defs.items():
        runs = L.fit(r, [(q[0] - o[0], q[1] - o[1], *q[2:]) for q in pts(s)], reach)
        C[k] = np.concatenate([runs[0]] + [q[1:] for q in runs[1:]])
        if k in (fine or {}):
            C[k] = L.resample(C[k], fine[k])
    weld(C, defs)
    shp = r.shape
    ink = strokes_mask(shp, C.values(), 1.5) | (r > 24)
    out = {}
    for name, d in layers.items():
        polys = [shape(s, {k: c + o for k, c in C.items()}) for s in d["shapes"]]
        if len(d["tones"]) == 1:
            out[name] = dict(base=d["tones"][0], shape=[flat(p) for p in polys], fills=[], lines=[[k, *widths[k], flat(C[k] + o)] for k in d["lines"]])
            continue
        mask = raster(shp, [p - o for p in polys])
        lab = tones(b, mask, d["tones"], ink, (fix or {}).get(name), SOFT.get(d["tones"][0], 1.1))
        base = d["tones"][0]
        out[name] = dict(base=base, shape=[flat(p) for p in polys], fills=[[n, [flat(np.reshape(p, (-1, 2)) + o) for p in q]] for n, q in fills(lab, mask, d["tones"], base)], lines=[[k, *widths[k], flat(C[k] + o)] for k in d["lines"]])
    return out, {k: c + o for k, c in C.items()}


def weld(C, defs):
    """Lines that share a waypoint end in exactly the same point."""
    ends = {}
    for k, s in defs.items():
        q = s.split()
        for i, w in ((0, q[0]), (-1, q[-1])):
            ends.setdefault(w.rstrip("!~="), []).append((k, i))
    for w, group in ends.items():
        if len(group) > 1 and max(np.hypot(*(C[k][i] - C[group[0][0]][group[0][1]])) for k, i in group) < 7:
            m = np.mean([C[k][i] for k, i in group], 0)
            for k, i in group:
                n = min(6, len(C[k]) - 1)
                d = m - C[k][i]
                for j in range(n):
                    a = j if i == 0 else -1 - j
                    C[k][a] += d * (1 - j / n)


def write(path, name, data):
    open(path, "w").write(f"const {name} = " + json.dumps(data, separators=(",", ":")) + ";\n")
