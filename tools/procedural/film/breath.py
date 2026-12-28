# Sera breathes while she sleeps: lifts chest and belly in finished frames. Same rhythm and shape as asleep() in web/sera/poses.js.
import json, sys, numpy as np, cv2
from pathlib import Path

def ease(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)

def sleep(t):
    a = t % 4.3; return ease(0, 1.7, a) if a < 1.7 else 1-ease(1.7, 3.8, a)

def lift(w, h, t, weight):
    k = 1920/w; y, x = np.mgrid[:h, :w].astype(np.float32)*k
    chest = np.exp(-((x-630)/130)**2-((y-470)/95)**2)*sleep(t-.3); belly = np.exp(-((x-800)/110)**2-((y-510)/85)**2)*sleep(t)
    return (10*weight*(chest+belly)/k).astype(np.float32)

# The room behind her stays: only pixels that differ from the empty room move.
def breathe(im, room, t, weight):
    h, w = im.shape[:2]; y, x = np.mgrid[:h, :w].astype(np.float32); y += lift(w, h, t, weight)
    moved = cv2.remap(im, x, y, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if room is None: return moved
    own = (np.abs(im.astype(int)-room).max(2) > 10).astype(np.uint8)
    own = cv2.morphologyEx(cv2.morphologyEx(own, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    parts, _ = cv2.findContours(own, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); own = cv2.drawContours(np.zeros_like(own), [c for c in parts if cv2.contourArea(c) > 2000], -1, 1, -1).astype(np.float32)
    a = cv2.remap(cv2.GaussianBlur(own, (0, 0), .8), x, y, cv2.INTER_LINEAR)[..., None]; still = np.abs(y-np.mgrid[:h, :w][0]).max(initial=0) < .05
    return im if still else (moved*a+room*(1-a)).clip(0, 255).astype(np.uint8)

if __name__ == '__main__':
    pattern, holds, room, out = sys.argv[1:5]; start = json.load(open(holds))['start']; first = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    room = None if room == '-' else cv2.imread(room); Path(out).mkdir(parents=True, exist_ok=True)
    frames = sorted(Path(pattern).glob('f_*.png'))
    for n, f in enumerate(frames):
        d = max(i for i, s in enumerate(start) if s <= n); w = float(ease(73, 79, d)); q = Path(out)/f'f_{n:04d}.png'
        im = cv2.imread(str(f)); beat = (n-start[73])//2/12
        cv2.imwrite(str(q), im if w == 0 else breathe(im, room, beat+.3, w))
