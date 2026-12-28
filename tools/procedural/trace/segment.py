import cv2
import numpy as np

K = 4
PAL = {
    "ink": ["#17131a", "#2c2018"], "hairD": ["#222a38"], "hair": ["#3a4152", "#4c5165"], "hairH": ["#7b8094"],
    "skinS": ["#cf9c88"], "skin": ["#fbdfc8"], "gold": ["#c8a576", "#b08a4e"], "coatS": ["#c3b6aa"], "coat": ["#f2ebdd"],
    "shirtS": ["#c4c3cd"], "shirt": ["#f6f7f7"], "brass": ["#8f7338"],
}
NAMES = list(PAL)
ID = {n: i for i, n in enumerate(NAMES)}


def kuwahara(im, r):
    f, g = im.astype(np.float32), cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = lambda a: cv2.blur(a, (r + 1, r + 1), anchor=(0, 0), borderType=cv2.BORDER_REPLICATE)
    m, s = blur(f), blur(g * g) - blur(g) ** 2
    out = best = None
    for dx, dy in [(0, 0), (-r, 0), (0, -r), (-r, -r)]:
        T = np.float32([[1, 0, -dx], [0, 1, -dy]])
        mm, ss = (cv2.warpAffine(a, T, (im.shape[1], im.shape[0]), borderMode=cv2.BORDER_REPLICATE) for a in (m, s))
        if out is None:
            out, best = mm, ss
        else:
            w = ss < best
            out[w] = mm[w]
            best = np.minimum(best, ss)
    return out.clip(0, 255).astype(np.uint8)


def prep(im, r=4, n=2):
    b = cv2.bilateralFilter(cv2.resize(im, None, fx=K, fy=K, interpolation=cv2.INTER_CUBIC), 9, 22, 7)
    for _ in range(n):
        b = kuwahara(b, r)
    return b


def lab(h):
    return cv2.cvtColor(np.uint8([[[int(h[i : i + 2], 16) for i in (5, 3, 1)]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def classify(b, names, extra=()):
    L = cv2.cvtColor(b, cv2.COLOR_BGR2LAB).astype(np.float32)
    best, out = np.full(b.shape[:2], 1e12, np.float32), np.zeros(b.shape[:2], np.int16)
    for i, cols in [(ID[n], PAL[n]) for n in names] + [(-1, list(extra))]:
        for h in cols:
            d = (((L - lab(h)) * (0.9, 1.5, 1.5)) ** 2).sum(2)
            w = d < best
            best[w], out[w] = d[w], i
    return out


def reclass(lbl, b, zone, names):
    ys, xs = np.where(zone)
    if len(ys) == 0:
        return
    c = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    lbl[c][zone[c]] = classify(b[c], names)[zone[c]]


def poly(shape, pts, s=1.0):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(np.float32(pts) * s).astype(np.int32)], 1)
    return m.astype(bool)


def disk(r):
    r = int(round(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def dilate(m, r):
    return cv2.dilate(m.astype(np.uint8), disk(r * K)).astype(bool)


def erode(m, r):
    return cv2.erode(m.astype(np.uint8), disk(r * K)).astype(bool)


def nearest(lbl, known):
    d, idx = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(idx.max() + 1, lbl.dtype)
    lut[idx[known]] = lbl[known]
    return lut[idx], d


def despeckle(lbl, area, skip=()):
    keep = np.zeros(lbl.shape, bool)
    for v in np.unique(lbl):
        n, cc, st, _ = cv2.connectedComponentsWithStats((lbl == v).astype(np.uint8), connectivity=4)
        a = area * K * K * (0.25 if v in skip else 1)
        keep |= (st[:, 4] >= a)[cc] & (lbl == v)
    return nearest(lbl, keep)[0]


def smooth(c, sigma):
    p = c.reshape(-1, 2).astype(np.float32)
    n = len(p)
    if n < 12:
        return p
    r = int(3 * sigma)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    q = np.stack([np.convolve(np.pad(p[:, i], r, mode="wrap"), k, "valid") for i in (0, 1)], 1)
    w = np.clip((np.hypot(*(q - p).T) - 1.6) / 2.4, 0, 1)[:, None]
    return (q * (1 - w) + p * w).astype(np.float32)


def paths(mask, area=3.0, sigma=3.0, eps=0.45, off=(0, 0)):
    cs, _ = cv2.findContours(cv2.resize(mask.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < area * K * K * 4:
            continue
        q = cv2.approxPolyDP(smooth(c, sigma * 1.6).reshape(-1, 1, 2), eps * 1.4, True).reshape(-1, 2)
        if len(q) >= 3:
            out.append([round(float(v), 2) for v in ((q + 0.5) / (2 * K) + off).ravel()])
    return out


def preview(lbl, mask=None):
    lut = np.array([[int(PAL[n][0][i : i + 2], 16) for i in (5, 3, 1)] for n in NAMES] + [[90, 160, 90]], np.uint8)
    im = lut[lbl]
    if mask is not None:
        im[~mask] = (90, 160, 90)
    return im
