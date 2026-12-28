"""Rebuilds ../rig_data.js from the character card and the approved EP03 keyframes. Pass a directory to also save overlays."""
import json
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

import body_def as B
import head_def as H
import lines as L
import pose
import pose_def
import rig

A = pathlib.Path(__file__).resolve().parents[3] / "assets"
CARD = A / "characters/Sera_Sheet_no_thermos.png"
KEY = A / "episodes/ep03/keyframes/final"
VIEW = {
    "card": (CARD, [[1, 0, 1540], [0, 1, 150]]),
    "open": (KEY / "kf15.jpg", [[0.5887, 0.0047, 1230.4413], [-0.0047, 0.5887, 239.1386]]),
    "pen": (KEY / "kf12.jpg", [[0.4687, 0, 945.9], [0, 0.4687, 210.6]]),
}
BGR = lambda h: tuple(int(h[i : i + 2], 16) for i in (5, 3, 1))


def view(k, x0, y0, w, h):
    f, m = VIEW[k]
    m = np.float64(m)
    t = m.copy()
    t[:, 2] += m[:, 0] * x0 + m[:, 1] * y0
    return cv2.warpAffine(cv2.imread(str(f)), t, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def below_card(im):
    """The card fades out at the waist; the hidden part below continues with the shading of keyframe 15."""
    P = lambda s: [np.int32([[float(v) for v in q.split(",")] for q in s.split()]) - (0, 380)]
    cv2.fillPoly(im, P("0,812 45,832 80,850 130,862 180,869 250,872 340,868 430,855 480,843 540,838 650,800 650,1100 0,1100"), BGR("#f2ebdd"))
    cv2.fillPoly(im, P("45,828 85,846 180,866 340,865 470,840 478,900 479,930 468,945 455,1100 385,1100 400,960 392,935 403,897 370,911 330,920 275,922 240,905 205,893 190,900 150,897 120,893 133,912 100,897 85,880 60,868"), BGR("#c3b6aa"))
    cv2.fillPoly(im, P("596,790 619,790 621,1100 580,1100 592,940 596,870 588,830"), BGR("#c3b6aa"))
    cv2.fillPoly(im, P("474,925 500,888 520,845 541,797 548,797 535,850 512,890 480,935"), BGR("#c3b6aa"))
    return im


def behind_shoulder(im):
    """The end of the ponytail is hidden on the card; it shows when the hair swings."""
    cv2.fillPoly(im, [np.int32([[395, 443], [412, 458], [432, 485], [470, 507], [530, 532], [572, 552], [650, 580], [650, 640], [395, 640]])], BGR("#222a38"))
    cv2.fillPoly(im, [np.int32([[400, 325], [406, 329], [394, 342], [384, 352], [376, 359], [372, 361], [373, 347], [385, 340]])], BGR("#222a38"))
    return im


def without_lamp(im):
    """Keyframe 12 has a lamp in front of the sleeve."""
    P = lambda s: [np.int32([[float(v) for v in q.split(",")] for q in s.split()]) - (30, 520)]
    cv2.fillPoly(im, P("506,700 560,560 640,560 640,850 604,846 556,812 540,782 512,756"), BGR("#f2ebdd"))
    cv2.fillPoly(im, P("484,690 530,680 522,770 478,770"), BGR("#f2ebdd"))
    cv2.fillPoly(im, P("596,600 640,600 640,850 590,850 598,760"), BGR("#c3b6aa"))
    return im


JOBS = {
    "HEAD": (("card", 0, 0, 650, 640), H.LINES, H.W, H.LAYERS, 2.6),
    "TORSO": (("card", 0, 380, 650, 720), B.TORSO, B.TW, B.TORSO_L, 2.2),
    "ARM_OPEN": (("open", -420, 520, 560, 480), B.OPEN, B.OW, B.OPEN_L, 2.6),
    "ARM_PEN": (("pen", -320, 520, 480, 600), B.PENL, B.PW, B.PENL_L, 2.8),
    "ARM_REST": (("pen", 30, 520, 620, 640), B.PENR, B.RW, B.PENR_L, 2.8),
}


def job(a):
    name, dbg = a
    v, defs, widths, layers, reach = JOBS[name]
    im = view(*v)
    if name == "TORSO":
        im = below_card(im)
    if name == "HEAD":
        im = behind_shoulder(im)
    if name == "ARM_REST":
        im = without_lamp(im)
    out, C = rig.build(im, defs, widths, layers, fine=H.FINE if name == "HEAD" else None, origin=v[1:3], reach=reach)
    if name == "HEAD":
        for k, parts in H.SHADE.items():
            out[k]["fills"] += [[tone, [rig.flat(L.closed(p)) for p in polys]] for tone, polys in parts]
        out = {"base": out, "keys": {}, "features": {k: {"at": c, "keys": v} for k, (c, v) in pose_def.FEATURES.items()}}
        D = {}
        for k in pose_def.REF:
            out["keys"][k], D[k] = pose.build(k, C, out["base"])
            if dbg:
                pose.sheet(k, D[k], f"{dbg}/key_{k}.png")
        for k in pose_def.BETWEEN:
            out["keys"][k] = pose.between(k, C, D, out["base"], out["keys"])
    if dbg:
        z = 3
        c = (cv2.resize(im, None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC) * 0.5 + 125).astype(np.uint8)
        for p in C.values():
            cv2.polylines(c, [np.int32((p - v[1:3]) * z * 8)], False, (0, 0, 230), 1, cv2.LINE_AA, 3)
        cv2.imwrite(f"{dbg}/over_{name}.png", c)
    return name, out


if __name__ == "__main__":
    dbg = sys.argv[1] if len(sys.argv) > 1 else ""
    with ProcessPoolExecutor(3) as ex:
        res = dict(ex.map(job, [(k, dbg) for k in JOBS]))
    f = pathlib.Path(__file__).resolve().parents[1] / "rig_data.js"
    f.write_text("".join(f"const {k} = {json.dumps(v, separators=(',', ':'))};\n" for k, v in res.items()))
    print(f.stat().st_size // 1024, "KB")
