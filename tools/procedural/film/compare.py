"""Checks the version drawn by code against the clip.
Usage: python3 compare.py WORK_DIR CODE_FRAMES_DIR   (after build.py and render.cjs)
Prints, for each kind of drawing, the mean difference from the clip (0-255), and the drawings that differ most."""
import json, os, sys
from multiprocessing import get_context
import cv2, numpy as np
from plan import COMPUTED

W, F = sys.argv[1:3]

def one(a):
    j, f = a; cv2.setNumThreads(1)
    r = cv2.imread(os.path.join(F, f'f_{f:04d}.png')).astype(np.int16); im = cv2.imread(os.path.join(W, 'drawings', f'{j:03d}.png')).astype(np.int16)
    e = np.abs(r-im).mean(2).astype(np.float32); return j, float(e.mean()), float(cv2.blur(e, (48, 48)).max())

if __name__ == '__main__':
    st = json.load(open(os.path.join(W, 'holds.json')))['start']
    with get_context('spawn').Pool(4) as p: R = p.map(one, list(enumerate(st)))
    for name, sel in (('read', [r for r in R if r[0] not in COMPUTED]), ('computed', [r for r in R if r[0] in COMPUTED])):
        print(f'{name}: {len(sel)} drawings, difference median {np.median([r[1] for r in sel]):.2f}, max {max(r[1] for r in sel):.2f}, worst patch {max(r[2] for r in sel):.0f}')
    print('most different:', [(j, round(e, 2), round(w)) for j, e, w in sorted(R, key=lambda r: -r[1])[:10]])
