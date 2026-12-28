"""Checks the shot drawn by code against the clip, drawing by drawing.
Usage: python3 scene_check.py WORK_DIR CODE_FRAMES_DIR SHEET.jpg [DRAWING...]   (after scene.py and scene_render.cjs)
Prints the mean difference (0-255), the worst 40-pixel patch and how much the still set flickers; the sheet shows clip and code side by side."""
import json, os, sys
from multiprocessing import get_context
import cv2, numpy as np

W, F, O = sys.argv[1:4]
clip = lambda j: cv2.imread(os.path.join(W, 'drawings', f'{j:03d}.png'))
code = lambda f: cv2.imread(os.path.join(F, f'f_{f:04d}.png'))

def one(a):
    j, f = a; cv2.setNumThreads(1); e = np.abs(code(f).astype(np.float32)-clip(j)).mean(2); b = cv2.blur(e, (40, 40)); y, x = np.unravel_index(b.argmax(), b.shape); return j, float(e.mean()), float(b.max()), int(x), int(y)

if __name__ == '__main__':
    st = json.load(open(os.path.join(W, 'holds.json')))['start']
    with get_context('spawn').Pool(4) as p: R = p.map(one, list(enumerate(st)))
    print(f'{len(R)} drawings, difference median {np.median([r[1] for r in R]):.2f}, max {max(r[1] for r in R):.2f}'); print('worst patches (drawing, value, x, y):', [(r[0], round(r[2]), r[3], r[4]) for r in sorted(R, key=lambda r: -r[2])[:10]])
    pick = [int(j) for j in sys.argv[4:]] or list(np.linspace(0, len(st)-1, 8).astype(int))
    cv2.imwrite(O, np.vstack([np.hstack([cv2.resize(a, None, fx=.6, fy=.6, interpolation=cv2.INTER_AREA) for a in (clip(j), code(st[j]))]) for j in pick]), [cv2.IMWRITE_JPEG_QUALITY, 92])
