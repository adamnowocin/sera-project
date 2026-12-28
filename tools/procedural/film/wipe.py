"""Paints out a small mark that a clip draws over the picture (the "invisible" point she follows came out as a short dash travelling around the frame).
Usage: python3 wipe.py DIR MARK.json   (DIR made by build.py CLIP DIR split; MARK.json: drawing -> x1, y1, x2, y2 of the dash). Keeps the drawings as they came in DIR/raw."""
import json, os, shutil, sys
import cv2, numpy as np
from scipy import ndimage as ni

HALF,EDGE = 40,6

def wipe(im, x1, y1, x2, y2):
    """The dash is turned level, and its strip is filled from the rows above and below along whatever line crosses it."""
    long = np.hypot(x2-x1,y2-y1); u,v = (x2-x1)/long,(y2-y1)/long; w = int(long)+70; T = np.float32([[u,-v,x1-35*u+HALF*v],[v,u,y1-35*v-HALF*u]])
    P = cv2.warpAffine(im,T,(w,2*HALF),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); L = cv2.cvtColor(P.astype(np.uint8),cv2.COLOR_BGR2LAB)[...,0]
    thin = cv2.morphologyEx(L,cv2.MORPH_CLOSE,np.ones((11,1),np.uint8)).astype(int)-L>5; ys,xs = np.where(thin[HALF-12:HALF+13,15:-15]); xs += 15; ys += HALF-12
    if len(xs)<30: return im
    keep = np.ones(len(xs),bool)
    for reach in (9,6,4,3): c = np.polyfit(xs[keep],ys[keep],2); keep = np.abs(np.polyval(c,xs)-ys)<reach
    a,b = np.percentile(xs[keep],[1,99]); X = np.arange(w); mid = np.polyval(c,X); out = P.copy(); row = lambda y,x: np.stack([ni.map_coordinates(P[...,k],[y,x],order=1,mode='nearest') for k in range(3)],-1); best = np.full((2*EDGE+1,w),1e9)
    for s in np.arange(-12,13):
        for r in range(2*EDGE+1):
            f = r/(2*EDGE); up,low = row(mid-EDGE,X-s*f),row(mid+EDGE,X+s*(1-f)); cost = ni.uniform_filter1d(np.abs(up-low).sum(-1),13)+.5*abs(s); y = np.round(mid-EDGE+r).astype(int); n = cost<best[r]; best[r][n] = cost[n]; out[y[n],X[n]] = ((1-f)*up+f*low)[n]
    m = np.zeros((2*HALF,w),np.float32)
    for x in range(max(int(a)-9,0),min(int(b)+10,w)): m[int(round(mid[x]))-EDGE+1:int(round(mid[x]))+EDGE,x] = 1
    M = cv2.warpAffine(m,T,im.shape[1::-1],flags=cv2.INTER_LINEAR)[...,None]; Q = cv2.warpAffine(out,T,im.shape[1::-1],flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return (im*(1-M)+Q*M).round().clip(0,255).astype(np.uint8)

if __name__=='__main__':
    d,marks = sys.argv[1],json.load(open(sys.argv[2])); os.path.isdir(f'{d}/raw') or shutil.copytree(f'{d}/drawings',f'{d}/raw')
    for n,m in marks.items(): cv2.imwrite(f'{d}/drawings/{int(n):03d}.png',wipe(cv2.imread(f'{d}/raw/{int(n):03d}.png'),*m))
    print(len(marks),'drawings wiped')
